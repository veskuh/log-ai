"""Lightweight skim-and-edit review TSV export and human corrections import.

Workflow:
1. `log-ai score-file ... --lines --tsv data/review.tsv` writes one row per
   request with `label` initialized to the model's `pred`.
2. The operator skims `data/review.tsv` in any text editor and edits only the
   `label` column on mislabeled rows.
3. `log-ai import-corrections --tsv data/review.tsv --out data/human_corrections.jsonl`
   imports rows where `label != pred`, validates class names, deduplicates by
   line hash, and saves ready-to-train rows (`text`, `label`, window fields).
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from log_ai import ATTACK_CLASSES, IMMEDIATE_ALERT_CLASSES
from log_ai.features import WindowFeatures, format_model_input
from log_ai.infer import Prediction
from log_ai.parser import ParsedAccessRecord, parse_access_line
from log_ai.site_profile import SiteProfile

TSV_COLUMNS: tuple[str, ...] = (
    "label",
    "pred",
    "conf",
    "count",
    "status",
    "method",
    "target",
    "ua",
    "win_reqs",
    "win_err_rate",
    "win_auth_err",
    "win_uniq_paths",
    "raw_line",
)

_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"
_ANSI_YELLOW = "\033[33m"
_ANSI_RED_BOLD = "\033[1;31m"


@dataclass(frozen=True)
class ScoredLineRow:
    record: ParsedAccessRecord
    window: WindowFeatures
    pred: Prediction
    raw_line: str
    count: int = 1


def dedupe_scored_rows(rows: list[ScoredLineRow]) -> list[ScoredLineRow]:
    """Collapse identical (pred, status, method, target) rows, keeping the lowest-confidence sample."""
    grouped: dict[tuple[str, int, str, str], tuple[ScoredLineRow, int]] = {}
    for row in rows:
        key = (row.pred.label, row.record.status, row.record.method, _target_string(row.record))
        if key not in grouped:
            grouped[key] = (row, row.count)
        else:
            rep, total = grouped[key]
            best = row if row.pred.confidence < rep.pred.confidence else rep
            grouped[key] = (best, total + row.count)
    return [
        ScoredLineRow(
            record=rep.record,
            window=rep.window,
            pred=rep.pred,
            raw_line=rep.raw_line,
            count=total,
        )
        for rep, total in grouped.values()
    ]


def sort_scored_rows_uncertain(rows: list[ScoredLineRow]) -> list[ScoredLineRow]:
    """Sort suspicious and uncertain/error-benign rows first, high-confidence benign last."""

    def _sort_key(row: ScoredLineRow) -> tuple[int, float, int]:
        lbl = row.pred.label
        if lbl in IMMEDIATE_ALERT_CLASSES:
            bucket = 0
        elif lbl != "benign":
            bucket = 1
        elif row.record.status >= 400 or row.pred.confidence < 0.90:
            bucket = 2
        else:
            bucket = 3
        return (bucket, row.pred.confidence, -row.count)

    return sorted(rows, key=_sort_key)


def _clean_tsv_cell(text: str) -> str:
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _target_string(rec: ParsedAccessRecord) -> str:
    if rec.query:
        return f"{rec.path}?{rec.query}"
    return rec.path or "-"


def format_scored_lines_text(
    rows: list[ScoredLineRow],
    *,
    color: bool = True,
    max_target_chars: int = 110,
    max_ua_chars: int = 50,
) -> str:
    """Render a compact, scannable one-line-per-request terminal table."""
    show_counts = any(r.count > 1 for r in rows)
    lines: list[str] = []
    for row in rows:
        lbl = row.pred.label
        conf = f"{row.pred.confidence:.2f}"
        cnt_col = f" x{row.count:<3}" if show_counts else ""
        target = _target_string(row.record)
        if len(target) > max_target_chars:
            target = target[: max_target_chars - 3] + "..."
        ua = row.record.user_agent or "-"
        if len(ua) > max_ua_chars:
            ua = ua[: max_ua_chars - 3] + "..."

        lbl_col = f"{lbl:<21}"
        if color:
            if lbl == "benign":
                lbl_col = f"{_ANSI_DIM}{lbl_col}{_ANSI_RESET}"
            elif lbl in IMMEDIATE_ALERT_CLASSES:
                lbl_col = f"{_ANSI_RED_BOLD}{lbl_col}{_ANSI_RESET}"
            else:
                lbl_col = f"{_ANSI_YELLOW}{lbl_col}{_ANSI_RESET}"

        lines.append(
            f"{lbl_col} {conf}{cnt_col} | {row.record.status:>3} | {row.record.method:<4} {target}  [{ua}]"
        )
    return "\n".join(lines)


def write_review_tsv(path: Path, rows: list[ScoredLineRow]) -> Path:
    """Write scored lines to an editor-friendly TSV for fast skim-and-edit labeling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(TSV_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row.pred.label,
                    row.pred.label,
                    f"{row.pred.confidence:.4f}",
                    row.count,
                    row.record.status,
                    _clean_tsv_cell(row.record.method),
                    _clean_tsv_cell(_target_string(row.record)),
                    _clean_tsv_cell(row.record.user_agent or "-"),
                    row.window.reqs,
                    f"{row.window.err_rate:.4f}",
                    row.window.auth_err,
                    row.window.uniq_paths,
                    _clean_tsv_cell(row.raw_line),
                ]
            )
    return path


def _line_hash(raw_line: str) -> str:
    return hashlib.sha256(raw_line.encode("utf-8", errors="replace")).hexdigest()[:16]


def import_corrections_tsv(
    *,
    tsv_path: Path,
    out_jsonl_path: Path,
    profile: SiteProfile | None = None,
) -> dict[str, Any]:
    """Import rows where `label != pred` from an edited review TSV into a deduplicated JSONL."""
    if not tsv_path.is_file():
        raise FileNotFoundError(f"Review TSV not found: {tsv_path}")

    valid_classes = set(ATTACK_CLASSES)
    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl_path.is_file():
        for raw in out_jsonl_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            item = json.loads(raw)
            key = str(item.get("line_hash") or _line_hash(str(item.get("raw_line", ""))))
            existing[key] = item

    imported = 0
    updated = 0
    unchanged_skipped = 0
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "label" not in reader.fieldnames or "pred" not in reader.fieldnames:
            raise ValueError(f"Invalid review TSV header in {tsv_path}; expected 'label' and 'pred' columns.")

        for line_no, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip()
            pred = (row.get("pred") or "").strip()
            if not label:
                continue
            if label not in valid_classes:
                raise ValueError(
                    f"{tsv_path}:{line_no}: unknown class {label!r}; valid classes are {', '.join(ATTACK_CLASSES)}"
                )
            if label == pred:
                unchanged_skipped += 1
                continue

            raw_line = (row.get("raw_line") or "").strip()
            if not raw_line:
                raise ValueError(f"{tsv_path}:{line_no}: missing raw_line for corrected row")

            rec = parse_access_line(raw_line.encode("utf-8", errors="replace"), profile=profile)
            win = WindowFeatures(
                reqs=int(row.get("win_reqs") or 1),
                err_rate=float(row.get("win_err_rate") or (1.0 if rec.status >= 400 else 0.0)),
                auth_err=int(row.get("win_auth_err") or (1 if rec.status in (401, 403) else 0)),
                uniq_paths=int(row.get("win_uniq_paths") or 1),
            )
            model_text = format_model_input(rec, win)
            lhash = _line_hash(raw_line)

            entry = {
                "line_hash": lhash,
                "label": label,
                "previous_pred": pred,
                "corrected_at": now_iso,
                "text": model_text,
                "status": rec.status,
                "method": rec.method,
                "path": rec.path,
                "query": rec.query,
                "user_agent": rec.user_agent,
                "win_reqs": win.reqs,
                "win_err_rate": win.err_rate,
                "win_auth_err": win.auth_err,
                "win_uniq_paths": win.uniq_paths,
                "raw_line": raw_line,
            }
            if lhash in existing:
                updated += 1
            else:
                imported += 1
            existing[lhash] = entry

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_jsonl_path.with_suffix(out_jsonl_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for entry in existing.values():
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    tmp_path.replace(out_jsonl_path)

    return {
        "schema_version": 1,
        "status": "ok",
        "tsv_path": str(tsv_path),
        "out_path": str(out_jsonl_path),
        "imported": imported,
        "updated": updated,
        "unchanged_skipped": unchanged_skipped,
        "total_corrections": len(existing),
    }


def load_corrections_dataframe(path: Path, *, repeat: int = 5) -> pd.DataFrame:
    """Load human corrections JSONL as a DataFrame ready to merge into training data."""
    if not path.is_file():
        raise FileNotFoundError(f"Corrections file not found: {path}")

    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        lbl = str(item.get("label", "")).strip()
        txt = str(item.get("text", "")).strip()
        if lbl not in ATTACK_CLASSES or not txt:
            continue
        entry: dict[str, Any] = {
            "text": txt,
            "label": lbl,
            "source": "human_correction",
            "attack_family": "human_correction",
        }
        for col in (
            "status",
            "method",
            "path",
            "query",
            "user_agent",
            "win_reqs",
            "win_err_rate",
            "win_auth_err",
            "win_uniq_paths",
        ):
            if col in item and item[col] is not None:
                entry[col] = item[col]
        rows.append(entry)

    if not rows:
        return pd.DataFrame(columns=["text", "label", "source", "attack_family"])

    df = pd.DataFrame(rows)
    copies = max(1, int(repeat))
    if copies > 1:
        df = pd.concat([df] * copies, ignore_index=True)
    return df
