"""Chronological dataset builder & stratified Real-Traffic Gold audit exporter.

Outputs (all written under a gitignored `data/` directory):
- `train.parquet`: Oldest chronological window (template-capped) + train-family synthetics.
- `val.parquet`: Middle chronological real window (unaltered distribution).
- `real_silver_test.parquet`: Most recent chronological real window (scale/agreement monitor).
- `gold_audit_candidates.jsonl`: Stratified real-traffic sample drawn strictly from
  `real_silver_test` with `gold_label: null` pending 100% manual review.
- `synthetic_robustness_test.parquet`: Strictly held-out attack families, adversarial
  padding boundary cases, and held-out multi-line IP sessions (never pooled into Real Gold).
- `dataset_summary.json`: Exact counts, chronological boundaries, and per-class support.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from log_ai import ATTACK_CLASSES
from log_ai.features import RollingWindowTracker, WindowFeatures, format_model_input
from log_ai.labeling import LabelDecision, normalize_template_key, weak_label_record
from log_ai.parser import ParsedAccessRecord, iter_log_file, parse_access_line
from log_ai.site_profile import SiteProfile, load_site_profile
from log_ai.synthesis import (
    SyntheticExample,
    generate_adversarial_padding_examples,
    generate_synthetic_requests,
    generate_synthetic_sessions,
    generate_train_padded_examples,
)

_SENSITIVE_QUERY_RE = re.compile(
    r"(?i)(\b(?:token|key|api_key|apikey|auth|password|passwd|secret|session|jwt|access_token|sig)=)([^&\s]+)"
)

DATASET_SCHEMA: dict[str, str] = {
    "text": "string",
    "label": "string",
    "family": "string",
    "source": "string",
    "subsuite": "string",
    "session_id": "string",
    "session_label": "string",
    "timestamp": "float64",
    "day": "string",
    "method": "string",
    "path": "string",
    "query": "string",
    "proto": "string",
    "status": "int64",
    "bytes_sent": "int64",
    "referrer_type": "string",
    "user_agent": "string",
    "parse_error": "bool",
    "line_truncated": "bool",
    "win_reqs": "int64",
    "win_err_rate": "float64",
    "win_auth_err": "int64",
    "win_uniq_paths": "int64",
}


def rows_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert dataset rows into a typed DataFrame, preserving schema even when empty."""
    if not rows:
        return pd.DataFrame(
            {col: pd.Series(dtype=dtype) for col, dtype in DATASET_SCHEMA.items()}
        )
    return pd.DataFrame(rows, columns=list(DATASET_SCHEMA.keys()))


def redact_sensitive_query(text: str) -> str:
    """Redact secret query parameters before writing human-review audit files."""
    return _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", text)


@dataclass(frozen=True)
class DatasetBuildConfig:
    log_dir: Path
    output_dir: Path
    site_profile_path: Path | None = None
    train_day_fraction: float = 0.75
    val_day_fraction: float = 0.125
    max_train_per_template: int = 800
    gold_target_size: int = 1200
    syn_train_per_spec: int = 40
    syn_train_sessions_per_type: int = 25
    syn_train_padding_repeats: int = 25
    syn_test_per_spec: int = 15
    syn_test_sessions_per_type: int = 12
    syn_padding_repeats: int = 8
    overwrite_gold_audit: bool = False
    seed: int = 42


def _epoch_to_day(ts: float | None) -> str:
    if ts is None:
        return "0000-00-00"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")


def _record_to_row(
    *,
    record: ParsedAccessRecord,
    window: WindowFeatures,
    label: str,
    family: str,
    source: str,
    subsuite: str = "real",
    session_id: str | None = None,
    session_label: str | None = None,
) -> dict[str, Any]:
    return {
        "text": format_model_input(record, window),
        "label": label,
        "family": family,
        "source": source,
        "subsuite": subsuite,
        "session_id": session_id or "",
        "session_label": session_label or "",
        "timestamp": record.timestamp if record.timestamp is not None else -1.0,
        "day": _epoch_to_day(record.timestamp),
        "method": record.method,
        "path": record.path,
        "query": record.query,
        "proto": record.proto,
        "status": record.status,
        "bytes_sent": record.bytes_sent,
        "referrer_type": record.referrer_type,
        "user_agent": record.user_agent,
        "parse_error": record.parse_error,
        "line_truncated": record.line_truncated,
        "win_reqs": window.reqs,
        "win_err_rate": window.err_rate,
        "win_auth_err": window.auth_err,
        "win_uniq_paths": window.uniq_paths,
    }


def _synthetic_to_row(ex: SyntheticExample, source: str) -> dict[str, Any]:
    return _record_to_row(
        record=ex.record,
        window=ex.window,
        label=ex.label,
        family=ex.family,
        source=source,
        subsuite=ex.subsuite,
        session_id=ex.session_id,
        session_label=ex.session_label,
    )


def _select_stratified_gold_candidates(
    silver_rows: list[dict[str, Any]],
    *,
    target_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select a stratified real-traffic sample strictly from the chronological test window."""
    if not silver_rows or target_size <= 0:
        return []

    rng = random.Random(seed)
    selected_indices: set[int] = set()

    # 1. Include 100% of rare/high-severity classes and parse_error records
    must_include_classes = {"injection_sqli_xss", "auth_bruteforce_abuse"}
    critical_status_pool: list[int] = []
    for idx, row in enumerate(silver_rows):
        if row["label"] in must_include_classes or row["parse_error"]:
            selected_indices.add(idx)
        elif row["status"] in (401, 500):
            critical_status_pool.append(idx)

    # 2. Uniformly sample 401/500 rows across the entire test window (avoiding start-of-window bias)
    remaining_budget = max(0, target_size - len(selected_indices))
    if critical_status_pool and remaining_budget > 0:
        crit_cap = min(len(critical_status_pool), max(1, target_size // 5), remaining_budget)
        selected_indices.update(rng.sample(critical_status_pool, crit_cap))

    # 3. Stratified quotas scaled strictly within remaining budget so total never overshoots target_size
    base_weights: dict[str, int] = {
        "path_traversal_rce": 150,
        "open_proxy_ssrf": 100,
        "protocol_abuse": 120,
        "secret_cms_probe": 160,
        "recon_scanner": 160,
        "benign_hard_neg": 220,
        "benign_general": 220,
    }

    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(silver_rows):
        if idx in selected_indices:
            continue
        lbl = row["label"]
        if lbl == "benign":
            is_hard = (
                row["status"] in (401, 403, 404, 500)
                or row["method"] not in ("GET", "HEAD")
                or row["win_reqs"] >= 8
            )
            buckets["benign_hard_neg" if is_hard else "benign_general"].append(idx)
        elif lbl in base_weights:
            buckets[lbl].append(idx)

    remaining_budget = max(0, target_size - len(selected_indices))
    total_weight = sum(base_weights.values())
    if remaining_budget > 0 and total_weight > 0:
        for bucket_name, weight in base_weights.items():
            if remaining_budget <= 0:
                break
            pool = buckets[bucket_name]
            if not pool:
                continue
            scaled_quota = max(1, int(remaining_budget * (weight / total_weight)))
            # Keep total strictly bounded by target_size
            k = min(scaled_quota, len(pool), max(0, target_size - len(selected_indices)))
            if k > 0:
                selected_indices.update(rng.sample(pool, k))

    # 4. Top up uniformly from remaining pool if still below target_size
    if len(selected_indices) < target_size:
        remaining_pool = [i for i in range(len(silver_rows)) if i not in selected_indices]
        extra = min(target_size - len(selected_indices), len(remaining_pool))
        if extra > 0:
            selected_indices.update(rng.sample(remaining_pool, extra))

    ordered = sorted(selected_indices)
    audit_items: list[dict[str, Any]] = []
    for audit_num, idx in enumerate(ordered, start=1):
        row = silver_rows[idx]
        raw_target = row["path"] + (f"?{row['query']}" if row["query"] else "")
        audit_items.append(
            {
                "audit_id": f"gold_{audit_num:04d}",
                "silver_row_index": idx,
                "silver_label": row["label"],
                "silver_family": row["family"],
                "gold_label": None,
                "review_status": "pending",
                "notes": "",
                "day": row["day"],
                "method": row["method"],
                "status": row["status"],
                "redacted_target": redact_sensitive_query(raw_target)[:240],
                "user_agent": row["user_agent"][:160],
                "win_reqs": row["win_reqs"],
                "win_err_rate": row["win_err_rate"],
                "win_auth_err": row["win_auth_err"],
                "win_uniq_paths": row["win_uniq_paths"],
                "model_text": row["text"],
                # Preserve full row fields needed to materialize real_gold_test.parquet
                "record_fields": row,
            }
        )
    return audit_items


def finalize_gold_dataset(audit_jsonl: Path | str, output_parquet: Path | str) -> int:
    """Convert a 100% manually reviewed gold audit JSONL into `real_gold_test.parquet`.

    Raises ValueError if any record is unreviewed or has an invalid label.
    """
    audit_path = Path(audit_jsonl)
    valid_labels = set(ATTACK_CLASSES)
    rows: list[dict[str, Any]] = []
    pending_ids: list[str] = []

    for line_no, raw in enumerate(audit_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        audit_id = item.get("audit_id", f"line_{line_no}")
        if item.get("review_status") != "reviewed" or item.get("gold_label") is None:
            pending_ids.append(audit_id)
            continue
        gold_label = str(item["gold_label"])
        if gold_label not in valid_labels:
            raise ValueError(f"Invalid gold_label {gold_label!r} for {audit_id}")

        rec = dict(item["record_fields"])
        rec["label"] = gold_label
        rec["source"] = "real_gold"
        rec["subsuite"] = "real_gold"
        rows.append(rec)

    if pending_ids:
        sample = ", ".join(pending_ids[:5])
        raise ValueError(
            f"Cannot finalize Real-Traffic Gold Test Set: {len(pending_ids)} unreviewed "
            f"record(s) remain (e.g., {sample}). All gold records must be manually reviewed."
        )
    if not rows:
        raise ValueError("Gold audit file contains no records.")

    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    return len(rows)


def build_datasets(config: DatasetBuildConfig) -> dict[str, Any]:
    """Build chronologically separated real & synthetic datasets from local Nginx logs."""
    profile: SiteProfile = load_site_profile(config.site_profile_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    log_files = sorted(config.log_dir.glob("access.log*"))
    if not log_files:
        raise FileNotFoundError(f"No access.log* files found in {config.log_dir}")

    # 1. Parse all access log lines defensively and sort chronologically
    parsed_items: list[tuple[float, int, ParsedAccessRecord]] = []
    seq = 0
    for log_file in log_files:
        for bl in iter_log_file(log_file):
            rec = parse_access_line(
                bl.raw,
                profile=profile,
                line_truncated=bl.line_truncated,
                original_line_bytes=bl.original_byte_len,
            )
            sort_ts = rec.timestamp if rec.timestamp is not None else -1.0
            parsed_items.append((sort_ts, seq, rec))
            seq += 1

    parsed_items.sort(key=lambda item: (item[0], item[1]))

    # 2. Compute rolling IP-window features and weak-supervision labels chronologically
    tracker = RollingWindowTracker(window_seconds=60.0, profile=profile)
    enriched: list[tuple[ParsedAccessRecord, WindowFeatures, LabelDecision, str]] = []
    valid_days: list[str] = []
    seen_days: set[str] = set()

    for _, _, rec in parsed_items:
        win = tracker.observe(rec)
        dec = weak_label_record(rec, win, profile=profile)
        day = _epoch_to_day(rec.timestamp)
        if day != "0000-00-00" and day not in seen_days:
            seen_days.add(day)
            valid_days.append(day)
        enriched.append((rec, win, dec, day))

    valid_days.sort()
    if len(valid_days) < 3:
        # Fallback row-based split for tiny synthetic test logs spanning < 3 days
        n = len(enriched)
        train_end = max(1, int(n * config.train_day_fraction))
        val_end = max(train_end + 1, int(n * (config.train_day_fraction + config.val_day_fraction)))
        train_raw = enriched[:train_end]
        val_raw = enriched[train_end:val_end]
        silver_raw = enriched[val_end:]
        day_boundaries = {
            "train_days": valid_days,
            "val_days": valid_days,
            "test_days": valid_days,
        }
    else:
        n_days = len(valid_days)
        train_day_cut = max(1, int(n_days * config.train_day_fraction))
        val_day_cut = max(
            train_day_cut + 1,
            min(n_days - 1, int(n_days * (config.train_day_fraction + config.val_day_fraction))),
        )
        train_day_set = set(valid_days[:train_day_cut])
        val_day_set = set(valid_days[train_day_cut:val_day_cut])
        test_day_set = set(valid_days[val_day_cut:])

        train_raw = [x for x in enriched if x[3] in train_day_set or x[3] == "0000-00-00"]
        val_raw = [x for x in enriched if x[3] in val_day_set]
        silver_raw = [x for x in enriched if x[3] in test_day_set]
        day_boundaries = {
            "train_range": [valid_days[0], valid_days[train_day_cut - 1]],
            "val_range": [valid_days[train_day_cut], valid_days[val_day_cut - 1]],
            "test_range": [valid_days[val_day_cut], valid_days[-1]],
            "counts": {
                "train_days": len(train_day_set),
                "val_days": len(val_day_set),
                "test_days": len(test_day_set),
            },
        }

    # 3. Cap repeated templates on TRAIN split ONLY (preserve rare classes & hard negatives)
    rng = random.Random(config.seed)
    template_buckets: dict[str, list[tuple[ParsedAccessRecord, WindowFeatures, LabelDecision]]] = (
        defaultdict(list)
    )
    for rec, win, dec, _ in train_raw:
        tkey = normalize_template_key(rec, dec)
        template_buckets[tkey].append((rec, win, dec))

    rare_no_cap = {"injection_sqli_xss", "auth_bruteforce_abuse", "open_proxy_ssrf"}
    train_rows: list[dict[str, Any]] = []
    for items in template_buckets.values():
        lbl = items[0][2].label
        if lbl in rare_no_cap or len(items) <= config.max_train_per_template:
            kept = items
        else:
            kept = rng.sample(items, config.max_train_per_template)
        for rec, win, dec in kept:
            train_rows.append(
                _record_to_row(
                    record=rec,
                    window=win,
                    label=dec.label,
                    family=dec.family,
                    source="real_silver",
                    subsuite="real",
                )
            )

    # 4. Append train-family-only synthetic requests, padded examples & sessions to TRAIN split
    syn_train_reqs = generate_synthetic_requests(
        split="train",
        per_spec=config.syn_train_per_spec,
        seed=config.seed,
        profile=profile,
    )
    syn_train_pad = generate_train_padded_examples(
        repeats=config.syn_train_padding_repeats,
        seed=config.seed + 2,
        profile=profile,
    )
    syn_train_sess = generate_synthetic_sessions(
        split="train",
        sessions_per_type=config.syn_train_sessions_per_type,
        seed=config.seed + 1,
        profile=profile,
    )
    for ex in syn_train_reqs + syn_train_pad + syn_train_sess:
        train_rows.append(_synthetic_to_row(ex, source="synthetic_train"))

    # 5. Unaltered real VAL & real SILVER TEST splits
    val_rows = [
        _record_to_row(
            record=rec, window=win, label=dec.label, family=dec.family, source="real_silver"
        )
        for rec, win, dec, _ in val_raw
    ]
    silver_test_rows = [
        _record_to_row(
            record=rec, window=win, label=dec.label, family=dec.family, source="real_silver"
        )
        for rec, win, dec, _ in silver_raw
    ]

    # 6. Strictly separate Synthetic & Unseen-Family Robustness Test Suite
    syn_test_reqs = generate_synthetic_requests(
        split="test",
        per_spec=config.syn_test_per_spec,
        seed=config.seed + 100,
        profile=profile,
    )
    syn_test_pad = generate_adversarial_padding_examples(
        repeats=config.syn_padding_repeats,
        seed=config.seed + 200,
        profile=profile,
    )
    syn_test_sess = generate_synthetic_sessions(
        split="test",
        sessions_per_type=config.syn_test_sessions_per_type,
        seed=config.seed + 300,
        profile=profile,
    )
    syn_test_rows = [
        _synthetic_to_row(ex, source="synthetic_test")
        for ex in syn_test_reqs + syn_test_pad + syn_test_sess
    ]

    # 7. Stratified Real-Traffic Gold Audit Candidates (100% real from held-out test window)
    gold_candidates = _select_stratified_gold_candidates(
        silver_test_rows,
        target_size=config.gold_target_size,
        seed=config.seed + 400,
    )

    # 8. Persist outputs with explicit schema (safe even for empty splits)
    rows_to_dataframe(train_rows).to_parquet(config.output_dir / "train.parquet", index=False)
    rows_to_dataframe(val_rows).to_parquet(config.output_dir / "val.parquet", index=False)
    rows_to_dataframe(silver_test_rows).to_parquet(
        config.output_dir / "real_silver_test.parquet", index=False
    )
    rows_to_dataframe(syn_test_rows).to_parquet(
        config.output_dir / "synthetic_robustness_test.parquet", index=False
    )

    gold_jsonl_path = config.output_dir / "gold_audit_candidates.jsonl"
    if config.overwrite_gold_audit or not gold_jsonl_path.exists():
        with gold_jsonl_path.open("w", encoding="utf-8") as fh:
            for item in gold_candidates:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "total_real_lines_parsed": len(enriched),
        "day_boundaries": day_boundaries,
        "splits": {
            "train": {
                "total": len(train_rows),
                "by_source": dict(Counter(r["source"] for r in train_rows)),
                "by_label": dict(Counter(r["label"] for r in train_rows)),
            },
            "val": {
                "total": len(val_rows),
                "by_label": dict(Counter(r["label"] for r in val_rows)),
            },
            "real_silver_test": {
                "total": len(silver_test_rows),
                "by_label": dict(Counter(r["label"] for r in silver_test_rows)),
            },
            "gold_audit_candidates": {
                "total": len(gold_candidates),
                "review_status": "pending_manual_review",
                "by_silver_label": dict(Counter(c["silver_label"] for c in gold_candidates)),
            },
            "synthetic_robustness_test": {
                "total": len(syn_test_rows),
                "by_subsuite": dict(Counter(r["subsuite"] for r in syn_test_rows)),
                "by_label": dict(Counter(r["label"] for r in syn_test_rows)),
            },
        },
    }
    (config.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build chronologically separated log-ai datasets.")
    parser.add_argument("--log-dir", type=Path, default=Path("nginx"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--site-profile", type=Path, default=None)
    parser.add_argument("--max-train-per-template", type=int, default=800)
    parser.add_argument("--gold-target-size", type=int, default=1200)
    args = parser.parse_args(argv)

    profile_path = args.site_profile
    if profile_path is None and Path("site_profile.yaml").is_file():
        profile_path = Path("site_profile.yaml")

    summary = build_datasets(
        DatasetBuildConfig(
            log_dir=args.log_dir,
            output_dir=args.output_dir,
            site_profile_path=profile_path,
            max_train_per_template=args.max_train_per_template,
            gold_target_size=args.gold_target_size,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
