"""Tests for daily Markdown report parsing, trend aggregation, HTML/CSV rendering, and CLI."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from log_ai.cli import main
from log_ai.reporter import render_daily_digest_markdown, write_daily_digest_atomic
from log_ai.state import DailySummary
from log_ai.trends import (
    build_trends_payload,
    load_reports_dir,
    parse_daily_report_markdown,
    render_trends_csv,
    render_trends_html,
)


def _ts(day: str, h: int, m: int, s: int) -> float:
    return datetime.fromisoformat(f"{day}T{h:02d}:{m:02d}:{s:02d}+00:00").astimezone(UTC).timestamp()


def _sample_summary(day: str, *, include_incidents: bool = True) -> DailySummary:
    incidents = (
        [
            {
                "timestamp": _ts(day, 10, 15, 30),
                "ip": "198.51.100.42",
                "label": "path_traversal_rce",
                "status": 400,
                "confidence": 0.98,
                "sanitized_path": "/cgi-bin/.%2e/bin/sh?q=a|b",
            },
            {
                "timestamp": _ts(day, 14, 5, 0),
                "ip": "203.0.113.7",
                "label": "injection_sqli_xss",
                "status": 200,
                "confidence": 0.94,
                "sanitized_path": "/search?q=</script><img src=x onerror=alert(1)>",
            },
        ]
        if include_incidents
        else []
    )
    return DailySummary(
        day=day,
        total_lines=100,
        parse_errors=2,
        immediate_alerts=len(incidents),
        counts_by_label={
            "benign": 70,
            "secret_cms_probe": 18,
            "recon_scanner": 8,
            "path_traversal_rce": 2,
            "injection_sqli_xss": 2,
        },
        top_attacking_ips=[
            ("198.51.100.42", 14, "secret_cms_probe"),
            ("203.0.113.7", 9, "recon_scanner"),
        ],
        immediate_incidents=incidents,
    )


def test_roundtrip_parse_rendered_daily_digest_including_pipes_and_xss_strings() -> None:
    summary = _sample_summary("2026-11-20")
    md = render_daily_digest_markdown(summary)
    parsed = parse_daily_report_markdown(md)

    assert parsed.day == "2026-11-20"
    assert parsed.total_lines == 100
    assert parsed.benign_lines == 70
    assert parsed.suspicious_lines == 30
    assert parsed.immediate_alerts == 2
    assert parsed.parse_errors == 2
    assert parsed.counts_by_label == summary.counts_by_label
    assert [(t.ip, t.hits, t.top_class) for t in parsed.top_attacking_ips] == [
        ("198.51.100.42", 14, "secret_cms_probe"),
        ("203.0.113.7", 9, "recon_scanner"),
    ]
    assert len(parsed.immediate_incidents) == 2
    assert parsed.immediate_incidents[0].utc_time == "10:15:30"
    assert parsed.immediate_incidents[0].sanitized_path == "/cgi-bin/.%2e/bin/sh?q=a|b"
    assert parsed.immediate_incidents[1].status == 200
    assert "</script>" in parsed.immediate_incidents[1].sanitized_path


def test_parse_empty_day_digest() -> None:
    empty = DailySummary(
        day="2026-11-21",
        total_lines=0,
        parse_errors=0,
        immediate_alerts=0,
        counts_by_label={},
        top_attacking_ips=[],
        immediate_incidents=[],
    )
    parsed = parse_daily_report_markdown(render_daily_digest_markdown(empty))
    assert parsed.day == "2026-11-21"
    assert parsed.total_lines == 0
    assert parsed.counts_by_label == {}
    assert parsed.top_attacking_ips == []
    assert parsed.immediate_incidents == []


def test_load_reports_dir_filtering_missing_days_and_repeat_ips(tmp_path: Path) -> None:
    # Write 3 days with a 1-day gap (2026-11-22 missing) plus unrelated/temp files
    write_daily_digest_atomic(tmp_path, _sample_summary("2026-11-20"))
    write_daily_digest_atomic(tmp_path, _sample_summary("2026-11-21", include_incidents=False))
    write_daily_digest_atomic(tmp_path, _sample_summary("2026-11-23"))
    (tmp_path / "README.md").write_text("# ignored\n", encoding="utf-8")
    (tmp_path / ".2026-11-24.md.tmp").write_text("partial", encoding="utf-8")

    reports = load_reports_dir(tmp_path)
    assert [r.day for r in reports] == ["2026-11-20", "2026-11-21", "2026-11-23"]

    payload = build_trends_payload(reports)
    assert payload["date_range"]["start"] == "2026-11-20"
    assert payload["date_range"]["end"] == "2026-11-23"
    assert payload["date_range"]["report_days"] == 3
    assert payload["date_range"]["calendar_days"] == 4
    assert payload["date_range"]["missing_days"] == ["2026-11-22"]
    assert payload["totals"]["total_lines"] == 300
    assert payload["totals"]["suspicious_lines"] == 90
    assert payload["totals"]["immediate_alerts"] == 4

    # Repeat IPs aggregated across all 3 reported days
    top_ip = payload["repeat_ips"][0]
    assert top_ip["ip"] == "198.51.100.42"
    assert top_ip["total_hits"] == 42
    assert top_ip["days_seen"] == 3
    assert top_ip["first_seen"] == "2026-11-20"
    assert top_ip["last_seen"] == "2026-11-23"

    # --days / --since / --until filters
    last_two = load_reports_dir(tmp_path, days=2)
    assert [r.day for r in last_two] == ["2026-11-23"]
    bounded = load_reports_dir(tmp_path, since="2026-11-21", until="2026-11-23")
    assert [r.day for r in bounded] == ["2026-11-21", "2026-11-23"]


def test_render_trends_html_is_offline_and_escapes_script_breakout(tmp_path: Path) -> None:
    write_daily_digest_atomic(tmp_path, _sample_summary("2026-11-20"))
    payload = build_trends_payload(load_reports_dir(tmp_path))
    html = render_trends_html(payload)

    assert "default-src 'none'" in html
    assert '<script id="trends-data" type="application/json">' in html
    # Extract the embedded JSON block and verify </script> cannot break out
    marker = '<script id="trends-data" type="application/json">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    embedded = html[start:end]
    assert "</script>" not in embedded
    assert "\\u003c/script\\u003e" in embedded
    parsed_back = json.loads(embedded)
    assert parsed_back["totals"]["total_lines"] == 100

    # Ensure inline JS preserves escaped \n literals (never raw newlines breaking JS strings)
    js_start = html.index("<script>", end) + len("<script>")
    js_end = html.index("</script>", js_start)
    js_src = html[js_start:js_end]
    assert 'entry.day + "\\nMissing report file"' in js_src
    assert 'lines.join("\\n")' in js_src


def test_render_trends_csv(tmp_path: Path) -> None:
    write_daily_digest_atomic(tmp_path, _sample_summary("2026-11-20"))
    payload = build_trends_payload(load_reports_dir(tmp_path))
    csv_text = render_trends_csv(payload)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["day"] == "2026-11-20"
    assert rows[0]["total_lines"] == "100"
    assert rows[0]["secret_cms_probe"] == "18"


def test_cli_trends_html_json_csv_and_env_var(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports_dir = tmp_path / "reports"
    write_daily_digest_atomic(reports_dir, _sample_summary("2026-11-20"))
    write_daily_digest_atomic(reports_dir, _sample_summary("2026-11-21"))

    out_html = tmp_path / "out" / "dashboard.html"
    rc = main(["trends", "--reports-dir", str(reports_dir), "--out", str(out_html)])
    assert rc == 0
    assert out_html.is_file()
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "ok"
    assert status["format"] == "html"
    assert status["date_range"]["report_days"] == 2

    # JSON to stdout via LOG_AI_REPORTS_DIR env var
    monkeypatch.setenv("LOG_AI_REPORTS_DIR", str(reports_dir))
    rc_json = main(["trends", "--format", "json"])
    assert rc_json == 0
    j_out = json.loads(capsys.readouterr().out)
    assert j_out["totals"]["total_lines"] == 200

    # CSV to stdout
    rc_csv = main(["trends", "--format", "csv"])
    assert rc_csv == 0
    csv_out = capsys.readouterr().out
    assert csv_out.startswith("day,total_lines,")
    assert "2026-11-20,100," in csv_out
