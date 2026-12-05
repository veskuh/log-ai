"""Untrusted-input sanitizer, severity router, and deterministic Telegram/Markdown templates.

Security invariant:
- Nginx paths, queries, User-Agents, and referrers are 100% attacker-controlled.
- All Telegram immediate alerts and daily Markdown digests are rendered with
  strictly deterministic Python templates — never passed into an LLM prompt.
- Every untrusted field passes through credential redaction, control/bidi stripping,
  URL defanging, length capping, and markup escaping before serialization.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from log_ai.config import ReportingConfig
from log_ai.features import WindowFeatures
from log_ai.infer import Prediction
from log_ai.parser import ParsedAccessRecord
from log_ai.site_profile import SiteProfile
from log_ai.state import DailySummary

_SENSITIVE_PARAM_RE = re.compile(
    r"(?i)(\b(?:token|key|api_key|apikey|auth|password|passwd|secret|session|jwt|access_token|sig)=)([^&\s]+)"
)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}")
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_URL_SCHEME_RE = re.compile(r"(?i)\b(https?)://")

_BIDI_CODEPOINTS = frozenset(
    {
        0x061C,
        0x200E,
        0x200F,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
    }
)


@dataclass(frozen=True)
class ImmediateAlertItem:
    alert_id: str
    timestamp: float
    ip: str
    label: str
    reason: str
    confidence: float
    status: int
    method: str
    window_reqs: int
    window_err_rate: float
    window_auth_err: int
    untrusted_sample_path: str
    untrusted_ua: str
    telegram_text: str


def redact_secrets(text: str) -> str:
    """Redact sensitive query parameters and inline Bearer/Basic credential fragments."""
    out = _SENSITIVE_PARAM_RE.sub(r"\1[REDACTED]", text)
    return _AUTH_HEADER_RE.sub(r"\1 [REDACTED]", out)


def strip_control_and_bidi(text: str) -> str:
    """Escape ANSI sequences, ASCII control chars, and Unicode bidi-override characters."""
    cleaned = _ANSI_ESC_RE.sub("", text)
    out: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02X}")
        elif code in _BIDI_CODEPOINTS:
            out.append(f"\\u{code:04X}")
        else:
            out.append(ch)
    return "".join(out)


def defang_urls(text: str) -> str:
    """Defang http:// and https:// URLs so clients never render clickable links or previews."""
    return _URL_SCHEME_RE.sub(
        lambda m: "hxxps://" if m.group(1).lower() == "https" else "hxxp://",
        text,
    )


def sanitize_untrusted_field(text: str, *, max_chars: int = 160) -> str:
    """Apply the full mandatory trust-boundary sanitization pipeline to an untrusted field."""
    if not text:
        return "-"
    step1 = redact_secrets(text)
    step2 = strip_control_and_bidi(step1)
    step3 = defang_urls(step2)
    # Neutralize backticks so untrusted text can never break out of Markdown/Telegram code spans
    step4 = step3.replace("`", "'")
    if len(step4) > max_chars:
        suffix = "...[truncated]"
        keep = max(1, max_chars - len(suffix))
        return step4[:keep] + suffix
    return step4


def escape_markdown_table_cell(text: str) -> str:
    """Escape pipe characters so sanitized strings cannot break Markdown table rows."""
    return text.replace("|", "\\|")


def should_escalate_immediate(
    record: ParsedAccessRecord,
    pred: Prediction,
    rep_cfg: ReportingConfig,
    *,
    profile: SiteProfile | None = None,
) -> tuple[bool, str]:
    """Return (is_immediate, reason) according to configured severity routing rules."""
    if pred.label == "benign":
        return False, ""
    if pred.label in rep_cfg.immediate_classes:
        return True, "high_severity_class"
    if record.status in rep_cfg.escalate_on_statuses:
        if pred.label == "recon_scanner" and record.status == 200:
            is_static = record.path in rep_cfg.static_200_ignore_paths or (
                profile is not None and profile.is_static_benign_path(record.path)
            )
            if is_static:
                return False, ""
        return True, f"escalated_status_{record.status}"
    return False, ""


def render_telegram_alert(item: ImmediateAlertItem) -> str:
    """Deterministically format a single Telegram alert message (no LLM involved)."""
    ts_str = datetime.fromtimestamp(item.timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    return (
        f"[log-ai ALERT] {item.label} ({item.reason})\n"
        f"Time: {ts_str}\n"
        f"Source IP: `{item.ip}`\n"
        f"HTTP: {item.method} -> {item.status} | Confidence: {item.confidence:.2%}\n"
        f"Window (60s): reqs={item.window_reqs}, err_rate={item.window_err_rate:.2f}, "
        f"auth_err={item.window_auth_err}\n"
        f"Sample Target (untrusted): `{item.untrusted_sample_path}`\n"
        f"User-Agent (untrusted): `{item.untrusted_ua}`"
    )


def build_immediate_alert(
    *,
    alert_id: str,
    record: ParsedAccessRecord,
    window: WindowFeatures,
    pred: Prediction,
    reason: str,
    rep_cfg: ReportingConfig,
) -> ImmediateAlertItem:
    """Sanitize untrusted fields and construct a deterministic ImmediateAlertItem."""
    raw_target = record.path + (f"?{record.query}" if record.query else "")
    safe_path = sanitize_untrusted_field(raw_target, max_chars=rep_cfg.max_path_display_chars)
    safe_ua = sanitize_untrusted_field(record.user_agent, max_chars=rep_cfg.max_ua_display_chars)
    ts = record.timestamp if record.timestamp is not None else datetime.now(tz=UTC).timestamp()

    draft = ImmediateAlertItem(
        alert_id=alert_id,
        timestamp=ts,
        ip=record.ip,
        label=pred.label,
        reason=reason,
        confidence=pred.confidence,
        status=record.status,
        method=record.method,
        window_reqs=window.reqs,
        window_err_rate=window.err_rate,
        window_auth_err=window.auth_err,
        untrusted_sample_path=safe_path,
        untrusted_ua=safe_ua,
        telegram_text="",
    )
    msg = render_telegram_alert(draft)
    return ImmediateAlertItem(
        alert_id=draft.alert_id,
        timestamp=draft.timestamp,
        ip=draft.ip,
        label=draft.label,
        reason=draft.reason,
        confidence=draft.confidence,
        status=draft.status,
        method=draft.method,
        window_reqs=draft.window_reqs,
        window_err_rate=draft.window_err_rate,
        window_auth_err=draft.window_auth_err,
        untrusted_sample_path=draft.untrusted_sample_path,
        untrusted_ua=draft.untrusted_ua,
        telegram_text=msg,
    )


def build_run_output_json(
    *,
    backend: str,
    new_lines_analyzed: int,
    parse_errors: int,
    digest_events_added: int,
    immediate_alerts: list[ImmediateAlertItem],
    digest_report_path: Path | None,
) -> dict[str, Any]:
    """Build strict-schema JSON stdout payload for Hermes scheduled runs."""
    return {
        "schema_version": 1,
        "status": "ok",
        "backend": backend,
        "new_lines_analyzed": new_lines_analyzed,
        "parse_errors": parse_errors,
        "digest_events_added": digest_events_added,
        "has_immediate_alerts": len(immediate_alerts) > 0,
        "alert_count": len(immediate_alerts),
        "digest_report_path": str(digest_report_path) if digest_report_path else None,
        "telegram_messages": [
            {
                "alert_id": a.alert_id,
                "disable_web_page_preview": True,
                "text": a.telegram_text,
            }
            for a in immediate_alerts
        ],
        "immediate_alerts": [
            {
                "alert_id": a.alert_id,
                "timestamp": a.timestamp,
                "ip": a.ip,
                "label": a.label,
                "reason": a.reason,
                "confidence": a.confidence,
                "status": a.status,
                "method": a.method,
                "window_reqs": a.window_reqs,
                "window_err_rate": a.window_err_rate,
                "window_auth_err": a.window_auth_err,
                "untrusted_sample_path": a.untrusted_sample_path,
                "untrusted_ua": a.untrusted_ua,
            }
            for a in immediate_alerts
        ],
    }


def render_daily_digest_markdown(summary: DailySummary) -> str:
    """Deterministically render a sanitized daily Markdown digest for Syncthing sync."""
    benign_cnt = summary.counts_by_label.get("benign", 0)
    susp_cnt = max(0, summary.total_lines - benign_cnt)

    lines = [
        f"# Nginx Security Digest — {summary.day}",
        "",
        "## Summary",
        f"- **Total lines analyzed:** {summary.total_lines}",
        f"- **Benign requests:** {benign_cnt}",
        f"- **Suspicious requests:** {susp_cnt}",
        f"- **Immediate alerts triggered:** {summary.immediate_alerts}",
        f"- **Parse errors (`<UNPARSEABLE>`):** {summary.parse_errors}",
        "",
        "## Breakdown by Class",
        "| Class | Count |",
        "| :--- | ---: |",
    ]
    if summary.counts_by_label:
        for lbl, cnt in summary.counts_by_label.items():
            lines.append(f"| `{lbl}` | {cnt} |")
    else:
        lines.append("| *(no traffic recorded)* | 0 |")

    lines.extend(["", "## Top Source IPs (Suspicious Traffic)", "| Source IP | Suspicious Hits | Top Class |", "| :--- | ---: | :--- |"])
    if summary.top_attacking_ips:
        for ip, cnt, top_lbl in summary.top_attacking_ips:
            lines.append(f"| `{ip}` | {cnt} | `{top_lbl}` |")
    else:
        lines.append("| *(none)* | 0 | - |")

    lines.extend(["", "## Immediate Alerts Log"])
    if summary.immediate_incidents:
        lines.extend(
            [
                "| UTC Time | Source IP | Class | Status | Conf | Sanitized Target (Untrusted) |",
                "| :--- | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for inc in summary.immediate_incidents:
            ts_str = datetime.fromtimestamp(float(inc["timestamp"]), tz=UTC).strftime("%H:%M:%S")
            cell_path = escape_markdown_table_cell(str(inc["sanitized_path"]))
            lines.append(
                f"| {ts_str} | `{inc['ip']}` | `{inc['label']}` | {inc['status']} | "
                f"{float(inc['confidence']):.2f} | `{cell_path}` |"
            )
    else:
        lines.append("No immediate high-severity alerts recorded for this date.")

    lines.append("")
    return "\n".join(lines)


def write_daily_digest_atomic(reports_dir: Path, summary: DailySummary) -> Path:
    """Write `YYYY-MM-DD.md` atomically so Syncthing never observes a half-written file."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    target = reports_dir / f"{summary.day}.md"
    tmp = reports_dir / f".{summary.day}.md.tmp"
    content = render_daily_digest_markdown(summary)
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)
    return target
