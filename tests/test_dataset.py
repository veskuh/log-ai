"""Unit tests for chronological dataset splitting, family separation, and gold audit gating."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from log_ai.dataset import (
    DATASET_SCHEMA,
    DatasetBuildConfig,
    _select_stratified_gold_candidates,
    build_datasets,
    finalize_gold_dataset,
    redact_sensitive_query,
    rows_to_dataframe,
)


def _write_synthetic_real_logs(log_dir: Path) -> None:
    lines: list[str] = []
    # 8 distinct days across RFC 5737 IPs and example.com
    for day in range(1, 9):
        d = f"{day:02d}/Nov/2026"
        lines.extend(
            [
                f'192.0.2.1 - - [{d}:10:00:01 +0000] "GET / HTTP/1.1" 200 1200 "-" "Mozilla/5.0"',
                f'192.0.2.2 - - [{d}:10:01:01 +0000] "GET /blog/post-{day}/ HTTP/1.1" 200 3400 "https://example.com/" "Mozilla/5.0"',
                f'192.0.2.3 - - [{d}:10:02:01 +0000] "PUT /rss/v1/entries HTTP/1.1" 204 0 "-" "okhttp/4.12.0"',
                f'192.0.2.4 - - [{d}:10:03:01 +0000] "GET /.env HTTP/1.1" 404 150 "-" "curl/8.7.1"',
                f'198.51.100.5 - - [{d}:10:04:01 +0000] "GET /cgi-bin/.%2e/bin/sh HTTP/1.1" 400 150 "-" "curl/8.7.1"',
                f'203.0.113.6 - - [{d}:10:05:01 +0000] "POST /rss/accounts/ClientLogin?Email=u&Passwd=secret123 HTTP/1.1" 401 120 "-" "RSSClient/1.0"',
            ]
        )
    (log_dir / "access.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_datasets_enforces_chronological_and_family_separation(tmp_path: Path) -> None:
    log_dir = tmp_path / "nginx"
    out_dir = tmp_path / "data"
    log_dir.mkdir()
    _write_synthetic_real_logs(log_dir)

    summary = build_datasets(
        DatasetBuildConfig(
            log_dir=log_dir,
            output_dir=out_dir,
            gold_target_size=10,
            syn_train_per_spec=2,
            syn_train_sessions_per_type=1,
            syn_test_per_spec=2,
            syn_test_sessions_per_type=1,
            syn_padding_repeats=1,
        )
    )
    assert summary["total_real_lines_parsed"] == 48

    train_df = pd.read_parquet(out_dir / "train.parquet")
    val_df = pd.read_parquet(out_dir / "val.parquet")
    silver_df = pd.read_parquet(out_dir / "real_silver_test.parquet")
    syn_test_df = pd.read_parquet(out_dir / "synthetic_robustness_test.parquet")

    # 1. Strict chronological separation across real train / val / silver_test
    train_real = train_df[train_df["source"] == "real_silver"]
    assert train_real["day"].max() < val_df["day"].min()
    assert val_df["day"].max() < silver_df["day"].min()

    # 2. Zero synthetic rows inside val or real_silver_test
    assert set(val_df["source"]) == {"real_silver"}
    assert set(silver_df["source"]) == {"real_silver"}

    # 3. Zero synthetic family overlap between train synthetics and robustness test
    train_syn_fams = set(train_df[train_df["source"] == "synthetic_train"]["family"])
    test_syn_fams = set(syn_test_df["family"])
    assert train_syn_fams.isdisjoint(test_syn_fams)

    # 4. Synthetic robustness suite includes all three subsuites
    assert set(syn_test_df["subsuite"]) == {"request", "adversarial_padding", "session"}

    # 5. Gold audit candidates have redacted sensitive query values and pending review
    audit_path = out_dir / "gold_audit_candidates.jsonl"
    audit_items = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(audit_items) > 0
    assert all(item["gold_label"] is None and item["review_status"] == "pending" for item in audit_items)
    assert all("secret123" not in item["redacted_target"] for item in audit_items)


def test_finalize_gold_dataset_blocks_unreviewed_and_accepts_reviewed(tmp_path: Path) -> None:
    log_dir = tmp_path / "nginx"
    out_dir = tmp_path / "data"
    log_dir.mkdir()
    _write_synthetic_real_logs(log_dir)

    build_datasets(
        DatasetBuildConfig(
            log_dir=log_dir,
            output_dir=out_dir,
            gold_target_size=6,
            syn_train_per_spec=1,
            syn_train_sessions_per_type=1,
            syn_test_per_spec=1,
            syn_test_sessions_per_type=1,
            syn_padding_repeats=1,
        )
    )
    audit_path = out_dir / "gold_audit_candidates.jsonl"
    gold_parquet = out_dir / "real_gold_test.parquet"

    # Unreviewed candidates must be rejected
    with pytest.raises(ValueError, match="unreviewed"):
        finalize_gold_dataset(audit_path, gold_parquet)

    # Mark 100% reviewed with gold labels -> succeeds
    items = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    for item in items:
        item["gold_label"] = item["silver_label"]
        item["review_status"] = "reviewed"
    audit_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    count = finalize_gold_dataset(audit_path, gold_parquet)
    assert count == len(items)
    gold_df = pd.read_parquet(gold_parquet)
    assert set(gold_df["source"]) == {"real_gold"}


def test_redact_sensitive_query_masks_credentials() -> None:
    redacted = redact_sensitive_query("/login?Email=rss&Passwd=mySecret99&token=abc123&page=2")
    assert "mySecret99" not in redacted
    assert "abc123" not in redacted
    assert "Passwd=[REDACTED]" in redacted
    assert "token=[REDACTED]" in redacted
    assert "page=2" in redacted


def test_gold_selection_respects_target_size_and_samples_401_uniformly() -> None:
    # Build 2000 silver rows: 400 x HTTP 401 spread from idx 0..1999 + mixed other classes
    rows = []
    for i in range(2000):
        is_401 = i % 5 == 0
        lbl = "benign" if i % 3 == 0 else ("secret_cms_probe" if i % 2 == 0 else "recon_scanner")
        rows.append(
            {
                "text": f"row-{i}",
                "label": lbl,
                "family": "test",
                "source": "real_silver",
                "subsuite": "real",
                "session_id": "",
                "session_label": "",
                "timestamp": float(i),
                "day": "2026-11-01",
                "method": "GET",
                "path": f"/p/{i}",
                "query": "",
                "proto": "HTTP/1.1",
                "status": 401 if is_401 else 200,
                "bytes_sent": 100,
                "referrer_type": "none",
                "user_agent": "UA",
                "parse_error": False,
                "line_truncated": False,
                "win_reqs": 1,
                "win_err_rate": 0.0,
                "win_auth_err": 1 if is_401 else 0,
                "win_uniq_paths": 1,
            }
        )

    candidates = _select_stratified_gold_candidates(rows, target_size=200, seed=42)
    assert len(candidates) == 200
    # Verify 401 candidates come from both early and late halves of the test window
    idx_401 = [c["silver_row_index"] for c in candidates if c["status"] == 401]
    assert any(idx < 500 for idx in idx_401)
    assert any(idx > 1500 for idx in idx_401)


def test_empty_dataset_dataframe_preserves_full_parquet_schema(tmp_path: Path) -> None:
    empty_df = rows_to_dataframe([])
    out = tmp_path / "empty.parquet"
    empty_df.to_parquet(out, index=False)

    reloaded = pd.read_parquet(out)
    assert len(reloaded) == 0
    assert list(reloaded.columns) == list(DATASET_SCHEMA.keys())
