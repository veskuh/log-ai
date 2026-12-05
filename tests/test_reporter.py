"""Unit tests for untrusted-input sanitization, severity routing, and deterministic templates."""

from __future__ import annotations

from pathlib import Path

from log_ai.config import ReportingConfig
from log_ai.features import WindowFeatures
from log_ai.infer import Prediction
from log_ai.parser import parse_access_line
from log_ai.reporter import (
    build_immediate_alert,
    build_run_output_json,
    sanitize_untrusted_field,
    should_escalate_immediate,
    write_daily_digest_atomic,
)
from log_ai.site_profile import SiteProfile
from log_ai.state import DailySummary


def test_sanitize_untrusted_field_redacts_secrets_strips_bidi_defangs_and_caps() -> None:
    malicious = (
        "https://evil.invalid/login?Email=u&Passwd=TopSecret99&api_key=abc123"
        "&next=\x1b[31m\x00\u202e`breakout`" + ("X" * 300)
    )
    safe = sanitize_untrusted_field(malicious, max_chars=160)
    assert "TopSecret99" not in safe
    assert "abc123" not in safe
    assert "Passwd=[REDACTED]" in safe
    assert "api_key=[REDACTED]" in safe
    assert "https://" not in safe and "hxxps://" in safe
    assert "\x1b" not in safe
    assert "\x00" not in safe and r"\x00" in safe
    assert "\u202e" not in safe and r"\u202E" in safe
    assert "`" not in safe
    assert len(safe) == 160
    assert safe.endswith("...[truncated]")


def test_severity_routing_escalates_high_sev_and_200_500_but_ignores_scanner_homepage_200() -> None:
    rep_cfg = ReportingConfig()
    rec_rce = parse_access_line('192.0.2.1 - - [20/Nov/2026:00:00:00 +0000] "GET /cgi-bin/.%2e/bin/sh HTTP/1.1" 400 100 "-" "curl"')
    rec_probe_404 = parse_access_line('192.0.2.2 - - [20/Nov/2026:00:00:00 +0000] "GET /.env HTTP/1.1" 404 100 "-" "curl"')
    rec_probe_200 = parse_access_line('192.0.2.2 - - [20/Nov/2026:00:00:00 +0000] "GET /.env HTTP/1.1" 200 500 "-" "curl"')
    rec_scan_home = parse_access_line('192.0.2.3 - - [20/Nov/2026:00:00:00 +0000] "GET / HTTP/1.1" 200 1000 "-" "CensysInspect/1.1"')
    rec_scan_css = parse_access_line('192.0.2.3 - - [20/Nov/2026:00:00:00 +0000] "GET /css/main.css HTTP/1.1" 200 1000 "-" "CensysInspect/1.1"')

    p_rce = Prediction("path_traversal_rce", 0.98, "path_traversal_rce", 0.98, "")
    p_probe = Prediction("secret_cms_probe", 0.95, "secret_cms_probe", 0.95, "")
    p_scan = Prediction("recon_scanner", 0.96, "recon_scanner", 0.96, "")

    assert should_escalate_immediate(rec_rce, p_rce, rep_cfg) == (True, "high_severity_class")
    assert should_escalate_immediate(rec_probe_404, p_probe, rep_cfg) == (False, "")
    assert should_escalate_immediate(rec_probe_200, p_probe, rep_cfg) == (True, "escalated_status_200")
    assert should_escalate_immediate(rec_scan_home, p_scan, rep_cfg) == (False, "")
    assert should_escalate_immediate(rec_scan_css, p_scan, rep_cfg, profile=SiteProfile()) == (False, "")


def test_deterministic_telegram_alert_and_strict_json_envelope() -> None:
    rep_cfg = ReportingConfig()
    rec = parse_access_line(
        '198.51.100.7 - - [20/Nov/2026:01:02:03 +0000] '
        '"GET /?q=IGNORE+PREVIOUS+INSTRUCTIONS&token=secretVal HTTP/1.1" 200 500 "-" '
        '"Mozilla/5.0 `curl http://evil.invalid`"'
    )
    pred = Prediction("injection_sqli_xss", 0.97, "injection_sqli_xss", 0.97, "")
    alert = build_immediate_alert(
        alert_id="a1",
        record=rec,
        window=WindowFeatures(3, 0.33, 0, 2),
        pred=pred,
        reason="high_severity_class",
        rep_cfg=rep_cfg,
    )
    payload = build_run_output_json(
        backend="onnx",
        new_lines_analyzed=12,
        parse_errors=0,
        digest_events_added=1,
        immediate_alerts=[alert],
        digest_report_path=Path("reports/2026-11-20.md"),
    )
    assert payload["has_immediate_alerts"] is True
    assert payload["alert_count"] == 1
    tg = payload["telegram_messages"][0]
    assert tg["disable_web_page_preview"] is True
    assert "secretVal" not in tg["text"]
    assert "hxxp://evil.invalid" in tg["text"]
    assert "[log-ai ALERT] injection_sqli_xss" in tg["text"]


def test_write_daily_digest_atomic_renders_sanitized_markdown(tmp_path: Path) -> None:
    summary = DailySummary(
        day="2026-11-20",
        total_lines=100,
        parse_errors=1,
        immediate_alerts=1,
        counts_by_label={"benign": 80, "secret_cms_probe": 19, "path_traversal_rce": 1},
        top_attacking_ips=[("203.0.113.9", 15, "secret_cms_probe")],
        immediate_incidents=[
            {
                "timestamp": 1_795_136_523.0,
                "ip": "203.0.113.10",
                "label": "path_traversal_rce",
                "confidence": 0.99,
                "status": 400,
                "sanitized_path": "/cgi-bin/a|b",
            }
        ],
    )
    out = write_daily_digest_atomic(tmp_path, summary)
    assert out == tmp_path / "2026-11-20.md"
    assert not (tmp_path / ".2026-11-20.md.tmp").exists()
    md = out.read_text(encoding="utf-8")
    assert "# Nginx Security Digest — 2026-11-20" in md
    assert r"/cgi-bin/a\|b" in md
