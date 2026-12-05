"""Unit tests for the grouped-template Real-Traffic Gold review helper."""

from __future__ import annotations

import json
from pathlib import Path

from log_ai.dataset import finalize_gold_dataset
from log_ai.gold_review import (
    compute_audit_status,
    group_pending_indices,
    interactive_review,
    load_audit_items,
)


def _write_sample_audit(path: Path) -> None:
    items = [
        {
            "audit_id": "gold_0001",
            "silver_label": "secret_cms_probe",
            "gold_label": None,
            "review_status": "pending",
            "day": "2026-11-20",
            "method": "GET",
            "status": 404,
            "redacted_target": "/.env",
            "user_agent": "curl/8.7.1",
            "win_reqs": 2,
            "win_err_rate": 1.0,
            "win_auth_err": 0,
            "record_fields": {"text": "t1", "label": "secret_cms_probe", "source": "real_silver", "subsuite": "real"},
        },
        {
            "audit_id": "gold_0002",
            "silver_label": "secret_cms_probe",
            "gold_label": None,
            "review_status": "pending",
            "day": "2026-11-21",
            "method": "GET",
            "status": 404,
            "redacted_target": "/.env",
            "user_agent": "curl/8.7.1",
            "win_reqs": 3,
            "win_err_rate": 1.0,
            "win_auth_err": 0,
            "record_fields": {"text": "t2", "label": "secret_cms_probe", "source": "real_silver", "subsuite": "real"},
        },
        {
            "audit_id": "gold_0003",
            "silver_label": "recon_scanner",
            "gold_label": None,
            "review_status": "pending",
            "day": "2026-11-22",
            "method": "GET",
            "status": 200,
            "redacted_target": "/blog/",
            "user_agent": "Mozilla/5.0",
            "win_reqs": 1,
            "win_err_rate": 0.0,
            "win_auth_err": 0,
            "record_fields": {"text": "t3", "label": "recon_scanner", "source": "real_silver", "subsuite": "real"},
        },
    ]
    path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")


def test_grouped_review_and_finalize_roundtrip(tmp_path: Path) -> None:
    audit_path = tmp_path / "gold_audit_candidates.jsonl"
    _write_sample_audit(audit_path)

    items = load_audit_items(audit_path)
    groups = group_pending_indices(items)
    # 2 identical /.env rows collapse into 1 group (sorted largest first), 1 /blog/ row is group 2
    assert len(groups) == 2
    assert len(groups[0][1]) == 2
    assert len(groups[1][1]) == 1

    # Press Enter ("") to accept silver for group 1 (/.env), override group 2 (/blog/) to benign ("0")
    answers = iter(["", "0"])
    status = interactive_review(audit_path, input_fn=lambda _p: next(answers), output_fn=lambda _s: None)
    assert status["reviewed"] == 3
    assert status["pending"] == 0
    assert status["gold_silver_agreement"] == round(2 / 3, 4)
    assert status["reviewed_by_gold_label"] == {"secret_cms_probe": 2, "benign": 1}

    out_parquet = tmp_path / "real_gold_test.parquet"
    assert finalize_gold_dataset(audit_path, out_parquet) == 3
    assert compute_audit_status(load_audit_items(audit_path))["pending_groups"] == 0


def test_interactive_review_supports_individual_inspect_and_resume(tmp_path: Path) -> None:
    audit_path = tmp_path / "gold_audit_candidates.jsonl"
    _write_sample_audit(audit_path)

    # Expand group 1 ("i"), label item 1 as secret_cms_probe ("2"), quit ("q") before finishing
    answers1 = iter(["i", "2", "q"])
    st1 = interactive_review(audit_path, input_fn=lambda _p: next(answers1), output_fn=lambda _s: None)
    assert st1["reviewed"] == 1
    assert st1["pending"] == 2

    # Resume and accept remaining 2 groups
    answers2 = iter(["a", "0"])
    st2 = interactive_review(audit_path, input_fn=lambda _p: next(answers2), output_fn=lambda _s: None)
    assert st2["reviewed"] == 3
    assert st2["pending"] == 0
