"""Tests for score-file --lines/--tsv, import-corrections, and corrections loading."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from log_ai.cli import main, run_score_file
from log_ai.config import AppConfig, ModelConfig, PullConfig, ReportingConfig, StateConfig
from log_ai.features import WindowFeatures
from log_ai.feedback import import_corrections_tsv, load_corrections_dataframe
from log_ai.infer import Prediction
from log_ai.parser import ParsedAccessRecord


class _StubClassifier:
    backend_name = "stub"

    def predict_records(
        self,
        records: list[ParsedAccessRecord],
        windows: list[WindowFeatures],
        *,
        batch_size: int = 16,
    ) -> list[Prediction]:
        out: list[Prediction] = []
        for rec in records:
            if "cgi-bin" in rec.path:
                out.append(Prediction("path_traversal_rce", 0.97, "path_traversal_rce", 0.97, ""))
            elif ".env" in rec.path:
                out.append(Prediction("secret_cms_probe", 0.91, "secret_cms_probe", 0.91, ""))
            else:
                out.append(Prediction("benign", 0.99, "benign", 0.99, ""))
        return out


def _make_cfg(tmp_path: Path) -> AppConfig:
    return AppConfig(
        pull=PullConfig(local_cache_dir=tmp_path / "cache"),
        model=ModelConfig(backend="tfidf", max_lines_per_run=50, checkpoint_every=25),
        state=StateConfig(db_path=tmp_path / "state.db"),
        reporting=ReportingConfig(reports_dir=tmp_path / "reports"),
    )


def test_score_file_lines_date_tail_and_tsv_roundtrip(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    sample = tmp_path / "access.log"
    sample.write_text(
        '192.0.2.1 - - [05/Dec/2026:10:00:00 +0000] "GET /blog/old HTTP/1.1" 200 100 "-" "Mozilla/5.0"\n'
        '192.0.2.2 - - [06/Dec/2026:10:00:00 +0000] "GET /blog/new HTTP/1.1" 200 100 "-" "Mozilla/5.0"\n'
        '198.51.100.5 - - [06/Dec/2026:10:01:00 +0000] "GET /.env HTTP/1.1" 404 150 "-" "curl/8.0"\n'
        '203.0.113.9 - - [06/Dec/2026:10:02:00 +0000] "POST /cgi-bin/webapi HTTP/1.1" 404 150 "-" "-"\n',
        encoding="utf-8",
    )

    tsv_path = tmp_path / "review.tsv"
    rendered, summary = run_score_file(
        cfg,
        file_path=sample,
        date_str="2026-12-06",
        tsv_path=tsv_path,
        lines_mode=True,
        color=False,
        classifier=_StubClassifier(),
    )
    assert rendered is not None
    assert summary["lines_scored"] == 3
    assert summary["tsv_path"] == str(tsv_path)
    assert "/blog/old" not in rendered
    assert "path_traversal_rce" in rendered
    assert "secret_cms_probe" in rendered

    # Edit review.tsv: flip row 2 (/.env) from secret_cms_probe -> recon_scanner
    rows = list(csv.DictReader(tsv_path.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 3
    rows[1]["label"] = "recon_scanner"
    with tsv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    corr_jsonl = tmp_path / "human_corrections.jsonl"
    res = import_corrections_tsv(tsv_path=tsv_path, out_jsonl_path=corr_jsonl)
    assert res["imported"] == 1
    assert res["updated"] == 0
    assert res["unchanged_skipped"] == 2
    assert res["total_corrections"] == 1

    # Re-importing the same file updates in place without duplicating
    res2 = import_corrections_tsv(tsv_path=tsv_path, out_jsonl_path=corr_jsonl)
    assert res2["imported"] == 0
    assert res2["updated"] == 1
    assert res2["total_corrections"] == 1

    # Load corrections into training DataFrame with repeat=5
    df = load_corrections_dataframe(corr_jsonl, repeat=5)
    assert len(df) == 5
    assert set(df["label"]) == {"recon_scanner"}
    assert all("/.env" in t for t in df["text"])


def test_import_corrections_rejects_typo_class(tmp_path: Path) -> None:
    tsv_path = tmp_path / "bad.tsv"
    tsv_path.write_text(
        "label\tpred\traw_line\nbening\trecon_scanner\t192.0.2.1 - - [06/Dec/2026:10:00:00 +0000] \"GET / HTTP/1.1\" 200 10 \"-\" \"-\"\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown class"):
        import_corrections_tsv(tsv_path=tsv_path, out_jsonl_path=tmp_path / "out.jsonl")


def test_cli_import_corrections_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tsv_path = tmp_path / "review.tsv"
    tsv_path.write_text(
        "label\tpred\traw_line\nbenign\trecon_scanner\t192.0.2.1 - - [06/Dec/2026:10:00:00 +0000] \"GET /custom HTTP/1.1\" 200 10 \"-\" \"Mozilla\"\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "human_corrections.jsonl"
    rc = main(["import-corrections", "--tsv", str(tsv_path), "--out", str(out_jsonl)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["imported"] == 1
    assert payload["total_corrections"] == 1


def test_score_file_dedupe_and_sort_uncertain(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    sample = tmp_path / "access.log"
    sample.write_text(
        '192.0.2.1 - - [06/Dec/2026:10:00:00 +0000] "GET /blog/post HTTP/1.1" 200 100 "-" "Mozilla/5.0"\n'
        '192.0.2.2 - - [06/Dec/2026:10:00:01 +0000] "GET /blog/post HTTP/1.1" 200 100 "-" "Mozilla/5.0"\n'
        '192.0.2.3 - - [06/Dec/2026:10:00:02 +0000] "GET /missing HTTP/1.1" 404 100 "-" "Mozilla/5.0"\n'
        '198.51.100.5 - - [06/Dec/2026:10:01:00 +0000] "GET /.env HTTP/1.1" 404 150 "-" "curl/8.0"\n'
        '203.0.113.9 - - [06/Dec/2026:10:02:00 +0000] "POST /cgi-bin/webapi HTTP/1.1" 404 150 "-" "-"\n',
        encoding="utf-8",
    )

    tsv_path = tmp_path / "review.tsv"
    rendered, summary = run_score_file(
        cfg,
        file_path=sample,
        dedupe=True,
        sort_uncertain=True,
        tsv_path=tsv_path,
        lines_mode=True,
        color=False,
        classifier=_StubClassifier(),
    )
    assert rendered is not None
    assert summary["lines_scored"] == 4
    rows = list(csv.DictReader(tsv_path.open(encoding="utf-8"), delimiter="\t"))
    # Order: immediate alert -> digest suspicious -> 404 benign -> 200 high-conf benign (count=2)
    assert [r["pred"] for r in rows] == [
        "path_traversal_rce",
        "secret_cms_probe",
        "benign",
        "benign",
    ]
    assert rows[2]["target"] == "/missing"
    assert rows[3]["target"] == "/blog/post"
    assert rows[3]["count"] == "2"
    assert "x2" in rendered
