"""Production CLI entrypoint for Hermes-driven periodic polling and daily digests.

Subcommands:
- `log-ai run --config <yaml> [--no-pull]` — Pull new deltas, score with configured backend
  (`onnx` or `tfidf`), update SQLite state & daily digest, emit strict-schema JSON.
- `log-ai digest --config <yaml> [--date YYYY-MM-DD|today|yesterday]` — Finalize daily Markdown
  report atomically and print an aggregate-only executive summary.
- `log-ai score-file --config <yaml> --file <path> [--limit N]` — Stateless local file scoring.
- `log-ai trends [--reports-dir <dir>] [--out <path>] [--format html|json|csv] [--open]` —
  Parse daily Markdown digests and render an offline interactive trends dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import webbrowser
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from log_ai import __version__
from log_ai.classifier import LogClassifier, load_classifier
from log_ai.config import AppConfig, load_app_config
from log_ai.features import RollingWindowTracker, WindowFeatures
from log_ai.feedback import (
    ScoredLineRow,
    dedupe_scored_rows,
    format_scored_lines_text,
    import_corrections_tsv,
    sort_scored_rows_uncertain,
    write_review_tsv,
)
from log_ai.notifier import send_telegram_alerts
from log_ai.parser import ParsedAccessRecord, iter_log_file, parse_access_line
from log_ai.puller import PullError, pull_logs
from log_ai.reporter import (
    ImmediateAlertItem,
    build_immediate_alert,
    build_run_output_json,
    should_escalate_immediate,
    write_daily_digest_atomic,
)
from log_ai.site_profile import SiteProfile, load_site_profile
from log_ai.state import StateStore
from log_ai.trends import (
    build_trends_payload,
    load_reports_dir,
    render_trends_csv,
    render_trends_html,
)


def _day_from_ts(ts: float | None) -> str:
    effective = ts if ts is not None else time.time()
    return datetime.fromtimestamp(effective, tz=UTC).strftime("%Y-%m-%d")


def _resolve_date_arg(raw_date: str) -> str:
    low = raw_date.strip().lower()
    now_utc = datetime.now(tz=UTC)
    if low == "today":
        return now_utc.strftime("%Y-%m-%d")
    if low == "yesterday":
        return (now_utc - timedelta(days=1)).strftime("%Y-%m-%d")
    datetime.strptime(raw_date, "%Y-%m-%d")
    return raw_date


def _process_chunk(
    *,
    records: list[ParsedAccessRecord],
    windows: list[WindowFeatures],
    classifier: LogClassifier,
    cfg: AppConfig,
    profile: SiteProfile,
    store: StateStore,
) -> tuple[list[ImmediateAlertItem], set[str], int]:
    preds = classifier.predict_records(records, windows, batch_size=cfg.model.batch_size)
    immediate_alerts: list[ImmediateAlertItem] = []
    touched_days: set[str] = set()
    digest_events = 0

    day_total: Counter[str] = Counter()
    day_parse_err: Counter[str] = Counter()
    day_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    day_ip_label: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    day_incidents: dict[str, list[dict[str, Any]]] = defaultdict(list)
    day_alert_seq: dict[str, int] = {}

    for rec, win, pred in zip(records, windows, preds, strict=True):
        day = _day_from_ts(rec.timestamp)
        touched_days.add(day)
        day_total[day] += 1
        if rec.parse_error:
            day_parse_err[day] += 1
        day_label_counts[day][pred.label] += 1

        if pred.label != "benign":
            digest_events += 1
            day_ip_label[day][(rec.ip, pred.label)] += 1

        escalate, reason = should_escalate_immediate(rec, pred, cfg.reporting, profile=profile)
        if escalate:
            ev_ts = rec.timestamp if rec.timestamp is not None else time.time()
            if store.should_alert(
                ip=rec.ip,
                label=pred.label,
                now_ts=ev_ts,
                cooldown_seconds=cfg.state.alert_cooldown_seconds,
            ):
                if day not in day_alert_seq:
                    day_alert_seq[day] = store.get_daily_alert_count(day)
                day_alert_seq[day] += 1
                alert = build_immediate_alert(
                    alert_id=f"{day}-{day_alert_seq[day]:04d}",
                    record=rec,
                    window=win,
                    pred=pred,
                    reason=reason,
                    rep_cfg=cfg.reporting,
                )
                immediate_alerts.append(alert)
                store.record_alert_sent(ip=rec.ip, label=pred.label, now_ts=ev_ts)
                day_incidents[day].append(
                    {
                        "timestamp": alert.timestamp,
                        "ip": alert.ip,
                        "label": alert.label,
                        "confidence": alert.confidence,
                        "status": alert.status,
                        "sanitized_path": alert.untrusted_sample_path,
                    }
                )

    for day in sorted(touched_days):
        store.record_daily_batch(
            day=day,
            total_lines=day_total[day],
            parse_errors=day_parse_err[day],
            label_counts=dict(day_label_counts[day]),
            ip_label_counts=dict(day_ip_label[day]),
            immediate_incidents=day_incidents[day],
        )

    return immediate_alerts, touched_days, digest_events


def run_poll(
    cfg: AppConfig,
    *,
    no_pull: bool = False,
    classifier: LogClassifier | None = None,
) -> dict[str, Any]:
    """Execute one bounded poll-and-score cycle and return strict-schema JSON payload."""
    if not no_pull:
        pull_logs(cfg.pull)

    profile = load_site_profile(cfg.site_profile_path)
    clf = classifier if classifier is not None else load_classifier(cfg.model)

    active_name = cfg.pull.files[0]
    rotated_name = cfg.pull.files[1] if len(cfg.pull.files) > 1 else None
    active_path = cfg.pull.local_cache_dir / active_name
    rotated_path = (cfg.pull.local_cache_dir / rotated_name) if rotated_name else None

    total_analyzed = 0
    total_parse_errors = 0
    total_digest_events = 0
    all_alerts: list[ImmediateAlertItem] = []
    touched_days: set[str] = set()
    latest_ts = 0.0

    with StateStore(cfg.state.db_path) as store:
        tracker = RollingWindowTracker(
            window_seconds=cfg.state.window_seconds,
            profile=profile,
        )
        # Restore recent rolling IP events from previous runs
        recent_rows = store.load_window_events(min_timestamp=0.0)
        if recent_rows:
            max_prev_ts = max(r[1] for r in recent_rows)
            latest_ts = max_prev_ts
            tracker.load_recent(
                [r for r in recent_rows if r[1] >= max_prev_ts - cfg.state.window_seconds]
            )

        slices = store.resolve_read_plan(
            file_key=active_name,
            active_path=active_path,
            rotated_path=rotated_path,
        )

        budget_left = cfg.model.max_lines_per_run
        chunk_limit = cfg.model.checkpoint_every

        for sl in slices:
            if budget_left <= 0:
                break
            chunk_records: list[ParsedAccessRecord] = []
            chunk_windows: list[WindowFeatures] = []
            last_end_offset = sl.start_offset

            for bl in iter_log_file(sl.path, start_offset=sl.start_offset, require_newline=True):
                rec = parse_access_line(
                    bl.raw,
                    profile=profile,
                    line_truncated=bl.line_truncated,
                    original_line_bytes=bl.original_byte_len,
                )
                win = tracker.observe(rec)
                chunk_records.append(rec)
                chunk_windows.append(win)
                last_end_offset = bl.end_offset
                total_analyzed += 1
                if rec.parse_error:
                    total_parse_errors += 1
                if rec.timestamp is not None and rec.timestamp > latest_ts:
                    latest_ts = rec.timestamp

                budget_left -= 1
                if len(chunk_records) >= chunk_limit or budget_left <= 0:
                    alerts, days, d_ev = _process_chunk(
                        records=chunk_records,
                        windows=chunk_windows,
                        classifier=clf,
                        cfg=cfg,
                        profile=profile,
                        store=store,
                    )
                    all_alerts.extend(alerts)
                    touched_days.update(days)
                    total_digest_events += d_ev
                    if sl.update_cursor:
                        store.set_cursor(active_name, sl.inode, last_end_offset)
                    chunk_records.clear()
                    chunk_windows.clear()
                    if budget_left <= 0:
                        break

            if chunk_records:
                alerts, days, d_ev = _process_chunk(
                    records=chunk_records,
                    windows=chunk_windows,
                    classifier=clf,
                    cfg=cfg,
                    profile=profile,
                    store=store,
                )
                all_alerts.extend(alerts)
                touched_days.update(days)
                total_digest_events += d_ev
                if sl.update_cursor:
                    store.set_cursor(active_name, sl.inode, last_end_offset)
            elif sl.update_cursor and store.get_cursor(active_name) is None:
                # Initialize cursor even if file exists with 0 complete lines
                store.set_cursor(active_name, sl.inode, last_end_offset)

        # Persist active 60s window events cleanly for the next short-lived CLI run
        prune_before = max(0.0, latest_ts - cfg.state.window_seconds)
        store.save_window_events(tracker.export_recent(prune_before), prune_before=prune_before)

        last_report_path: Path | None = None
        for day in sorted(touched_days):
            summary = store.get_daily_summary(day)
            last_report_path = write_daily_digest_atomic(cfg.reporting.reports_dir, summary)

    return build_run_output_json(
        backend=clf.backend_name,
        new_lines_analyzed=total_analyzed,
        parse_errors=total_parse_errors,
        digest_events_added=total_digest_events,
        immediate_alerts=all_alerts,
        digest_report_path=last_report_path,
    )


def run_digest(cfg: AppConfig, *, date_str: str = "yesterday") -> dict[str, Any]:
    """Finalize daily Markdown report for `date_str` and return an aggregate-only summary."""
    day = _resolve_date_arg(date_str)
    with StateStore(cfg.state.db_path) as store:
        summary = store.get_daily_summary(day)
    report_path = write_daily_digest_atomic(cfg.reporting.reports_dir, summary)
    benign = summary.counts_by_label.get("benign", 0)
    suspicious = max(0, summary.total_lines - benign)
    return {
        "schema_version": 1,
        "status": "ok",
        "day": day,
        "report_path": str(report_path),
        "total_lines": summary.total_lines,
        "benign_lines": benign,
        "suspicious_lines": suspicious,
        "immediate_alerts": summary.immediate_alerts,
        "parse_errors": summary.parse_errors,
        "counts_by_label": summary.counts_by_label,
        "top_attacking_ips": [
            {"ip": ip, "hits": cnt, "top_class": lbl} for ip, cnt, lbl in summary.top_attacking_ips
        ],
    }


def run_score_file(
    cfg: AppConfig,
    *,
    file_path: Path,
    limit: int | None = None,
    tail: int | None = None,
    date_str: str | None = None,
    only_suspicious: bool = False,
    dedupe: bool = False,
    sort_uncertain: bool = False,
    tsv_path: Path | None = None,
    lines_mode: bool = False,
    color: bool = True,
    classifier: LogClassifier | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Statelessly score a single local log file (plain, .gz, or .xz) for dry runs & debugging.

    Returns `(rendered_lines_text, summary_dict)`. When `lines_mode` is True,
    `rendered_lines_text` contains the compact one-line-per-request table.
    """
    profile = load_site_profile(cfg.site_profile_path)
    clf = classifier if classifier is not None else load_classifier(cfg.model)
    tracker = RollingWindowTracker(window_seconds=cfg.state.window_seconds, profile=profile)
    target_day = _resolve_date_arg(date_str) if date_str is not None else None

    records: list[ParsedAccessRecord] = []
    windows: list[WindowFeatures] = []
    raw_lines: list[str] = []

    for bl in iter_log_file(file_path, require_newline=False):
        rec = parse_access_line(
            bl.raw,
            profile=profile,
            line_truncated=bl.line_truncated,
            original_line_bytes=bl.original_byte_len,
        )
        win = tracker.observe(rec)
        if target_day is not None and _day_from_ts(rec.timestamp) != target_day:
            continue
        records.append(rec)
        windows.append(win)
        raw_lines.append(bl.raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        if tail is None and limit is not None and len(records) >= limit:
            break

    if tail is not None and tail > 0 and len(records) > tail:
        records = records[-tail:]
        windows = windows[-tail:]
        raw_lines = raw_lines[-tail:]
    if limit is not None and len(records) > limit:
        records = records[:limit]
        windows = windows[:limit]
        raw_lines = raw_lines[:limit]

    preds = clf.predict_records(records, windows, batch_size=cfg.model.batch_size)
    scored_rows = [
        ScoredLineRow(record=rec, window=win, pred=pred, raw_line=raw)
        for rec, win, pred, raw in zip(records, windows, preds, raw_lines, strict=True)
    ]
    if only_suspicious:
        scored_rows = [r for r in scored_rows if r.pred.label != "benign"]
    if dedupe:
        scored_rows = dedupe_scored_rows(scored_rows)
    if sort_uncertain:
        scored_rows = sort_scored_rows_uncertain(scored_rows)

    if tsv_path is not None:
        write_review_tsv(tsv_path, scored_rows)

    counts = Counter(r.pred.label for r in scored_rows)
    alerts: list[ImmediateAlertItem] = []
    for idx, row in enumerate(scored_rows, start=1):
        esc, reason = should_escalate_immediate(row.record, row.pred, cfg.reporting, profile=profile)
        if esc:
            alerts.append(
                build_immediate_alert(
                    alert_id=f"file-{idx:05d}",
                    record=row.record,
                    window=row.window,
                    pred=row.pred,
                    reason=reason,
                    rep_cfg=cfg.reporting,
                )
            )
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "backend": clf.backend_name,
        "file": str(file_path),
        "lines_scored": len(scored_rows),
        "counts_by_label": dict(counts),
        "immediate_alert_count": len(alerts),
        "sample_immediate_alerts": [
            {
                "ip": a.ip,
                "label": a.label,
                "reason": a.reason,
                "status": a.status,
                "confidence": a.confidence,
                "untrusted_sample_path": a.untrusted_sample_path,
            }
            for a in alerts[:10]
        ],
    }
    if tsv_path is not None:
        summary["tsv_path"] = str(tsv_path)
    rendered = format_scored_lines_text(scored_rows, color=color) if lines_mode else None
    return rendered, summary


def _resolve_reports_dir(
    reports_dir: Path | None,
    config_path: Path | None,
) -> Path:
    if reports_dir is not None:
        return reports_dir.expanduser()
    env_dir = os.environ.get("LOG_AI_REPORTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if config_path is not None:
        return load_app_config(config_path).reporting.reports_dir
    raise ValueError(
        "Provide --reports-dir, set LOG_AI_REPORTS_DIR, or pass --config with reporting.reports_dir."
    )


def run_trends(
    *,
    reports_dir: Path,
    fmt: str = "html",
    out_path: Path | None = None,
    since: str | None = None,
    until: str | None = None,
    days: int | None = None,
    open_browser: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Aggregate daily reports and render HTML, JSON, or CSV trends output.

    Returns `(raw_stdout_text, status_dict)`. When `raw_stdout_text` is not None
    (JSON/CSV without `--out`), the caller prints it directly to stdout.
    """
    reports = load_reports_dir(reports_dir, since=since, until=until, days=days)
    payload = build_trends_payload(reports)

    if fmt == "html":
        target = (out_path or Path("log-ai-trends.html")).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        html = render_trends_html(payload)
        target.write_text(html, encoding="utf-8")
        if open_browser:
            webbrowser.open(target.resolve().as_uri())
        return None, {
            "schema_version": 1,
            "status": "ok",
            "format": "html",
            "output_path": str(target.resolve()),
            "date_range": payload["date_range"],
            "totals": payload["totals"],
        }

    if fmt == "csv":
        csv_text = render_trends_csv(payload)
        if out_path is not None:
            target = out_path.expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(csv_text, encoding="utf-8")
            return None, {
                "schema_version": 1,
                "status": "ok",
                "format": "csv",
                "output_path": str(target.resolve()),
                "date_range": payload["date_range"],
                "totals": payload["totals"],
            }
        return csv_text, payload

    if fmt == "json":
        if out_path is not None:
            target = out_path.expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return None, {
                "schema_version": 1,
                "status": "ok",
                "format": "json",
                "output_path": str(target.resolve()),
                "date_range": payload["date_range"],
                "totals": payload["totals"],
            }
        return json.dumps(payload, indent=2), payload

    raise ValueError(f"Unsupported trends format: {fmt!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="log-ai",
        description="Nginx attack detection CLI powered by an INT8 ONNX encoder SLM.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Pull new log deltas, score batch, emit alert JSON.")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--no-pull", action="store_true", help="Skip SSH/rsync pull (local replay).")
    p_run.add_argument(
        "--notify-telegram",
        action="store_true",
        help="Deliver immediate alerts directly via Telegram Bot API using env credentials.",
    )

    p_dig = sub.add_parser("digest", help="Finalize daily Markdown digest and print summary JSON.")
    p_dig.add_argument("--config", type=Path, required=True)
    p_dig.add_argument("--date", type=str, default="yesterday")

    p_sf = sub.add_parser("score-file", help="Statelessly score a local Nginx log file.")
    p_sf.add_argument("--config", type=Path, required=True)
    p_sf.add_argument("--file", type=Path, required=True)
    p_sf.add_argument("--limit", type=int, default=None)
    p_sf.add_argument("--tail", type=int, default=None, help="Score only the last N matching lines.")
    p_sf.add_argument(
        "--date",
        type=str,
        default=None,
        help="Filter to a single UTC day (YYYY-MM-DD, today, or yesterday).",
    )
    p_sf.add_argument(
        "--only-suspicious",
        action="store_true",
        help="Exclude benign lines from output and TSV export.",
    )
    p_sf.add_argument(
        "--dedupe",
        action="store_true",
        help="Collapse identical (pred, status, method, target) rows with a count column.",
    )
    p_sf.add_argument(
        "--sort-uncertain",
        action="store_true",
        help="Sort suspicious and low-confidence/error benign rows to the top.",
    )
    p_sf.add_argument(
        "--lines",
        action="store_true",
        help="Print a compact one-line-per-request table instead of JSON summary.",
    )
    p_sf.add_argument("--no-color", action="store_true", help="Disable ANSI colors in --lines mode.")
    p_sf.add_argument(
        "--tsv",
        type=Path,
        default=None,
        help="Write scored lines to an editable TSV for skim-and-edit labeling.",
    )

    p_ic = sub.add_parser(
        "import-corrections",
        help="Import mislabeled rows (where label != pred) from an edited review TSV.",
    )
    p_ic.add_argument("--tsv", type=Path, required=True, help="Edited review TSV path.")
    p_ic.add_argument(
        "--out",
        type=Path,
        default=Path("data/human_corrections.jsonl"),
        help="Output JSONL path (default: data/human_corrections.jsonl).",
    )
    p_ic.add_argument("--config", type=Path, default=None, help="Optional config.yaml for site_profile.")

    p_tr = sub.add_parser(
        "trends",
        help="Parse daily Markdown digests and generate an offline trends dashboard.",
    )
    p_tr.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Directory containing YYYY-MM-DD.md digests (or set LOG_AI_REPORTS_DIR).",
    )
    p_tr.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config YAML to resolve reporting.reports_dir.",
    )
    p_tr.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (defaults to ./log-ai-trends.html for HTML; stdout for json/csv).",
    )
    p_tr.add_argument(
        "--format",
        dest="fmt",
        choices=("html", "json", "csv"),
        default="html",
        help="Output format (default: html).",
    )
    p_tr.add_argument("--days", type=int, default=None, help="Limit to the last N calendar days.")
    p_tr.add_argument("--since", type=str, default=None, help="Start date inclusive (YYYY-MM-DD).")
    p_tr.add_argument("--until", type=str, default=None, help="End date inclusive (YYYY-MM-DD).")
    p_tr.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Open generated HTML dashboard in default browser.",
    )

    p_ping = sub.add_parser(
        "ping-telegram",
        help="Send a synthetic test ping through the Telegram delivery chain.",
    )
    p_ping.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config.yaml path to include the configured backend in the ping.",
    )
    p_ping.add_argument(
        "--message",
        type=str,
        default=None,
        help="Optional custom ping text.",
    )

    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        return 0

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "trends":
            reports_dir = _resolve_reports_dir(args.reports_dir, args.config)
            raw_out, status = run_trends(
                reports_dir=reports_dir,
                fmt=args.fmt,
                out_path=args.out,
                since=args.since,
                until=args.until,
                days=args.days,
                open_browser=args.open_browser,
            )
            if raw_out is not None:
                print(raw_out, end="" if raw_out.endswith("\n") else "\n")
            else:
                print(json.dumps(status, indent=2))
            return 0

        if args.command == "ping-telegram":
            now_utc = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
            backend_suffix = ""
            if args.config is not None:
                cfg = load_app_config(args.config)
                backend_suffix = f" | Backend: {cfg.model.backend}"
            text = args.message or (
                f"[log-ai PING] Telegram delivery check OK\n"
                f"Time: {now_utc}{backend_suffix}"
            )
            delivery = send_telegram_alerts([{"alert_id": "ping", "text": text}])
            out = {
                "schema_version": 1,
                "status": "ok" if delivery.failed == 0 else "error",
                "telegram_delivery": delivery.to_dict(),
            }
            print(json.dumps(out, indent=2))
            return 0 if delivery.failed == 0 else 1

        if args.command == "import-corrections":
            profile = load_site_profile(load_app_config(args.config).site_profile_path) if args.config else None
            out = import_corrections_tsv(
                tsv_path=args.tsv,
                out_jsonl_path=args.out,
                profile=profile,
            )
            print(json.dumps(out, indent=2))
            return 0

        cfg = load_app_config(args.config)
        if args.command == "run":
            out = run_poll(cfg, no_pull=args.no_pull)
            if args.notify_telegram:
                delivery = send_telegram_alerts(out.get("telegram_messages", []))
                out["telegram_delivery"] = delivery.to_dict()
                print(json.dumps(out, indent=2))
                return 0 if delivery.failed == 0 else 1
        elif args.command == "digest":
            out = run_digest(cfg, date_str=args.date)
        elif args.command == "score-file":
            use_color = sys.stdout.isatty() and not args.no_color
            rendered_lines, out = run_score_file(
                cfg,
                file_path=args.file,
                limit=args.limit,
                tail=args.tail,
                date_str=args.date,
                only_suspicious=args.only_suspicious,
                dedupe=args.dedupe,
                sort_uncertain=args.sort_uncertain,
                tsv_path=args.tsv,
                lines_mode=args.lines,
                color=use_color,
            )
            if rendered_lines is not None:
                if rendered_lines:
                    print(rendered_lines)
                return 0
        else:
            parser.print_help()
            return 2
        print(json.dumps(out, indent=2))
        return 0
    except PullError as exc:
        print(json.dumps({"schema_version": 1, "status": "pull_error", "error": str(exc)}))
        return 1
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(json.dumps({"schema_version": 1, "status": "error", "error": str(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
