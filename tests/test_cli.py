"""End-to-end tests for production CLI (`run`, `digest`, `score-file`), logrotate, and cooldowns."""

from __future__ import annotations

import json
from pathlib import Path

from log_ai.cli import main, run_digest, run_poll, run_score_file
from log_ai.config import AppConfig, ModelConfig, PullConfig, ReportingConfig, StateConfig
from log_ai.features import WindowFeatures
from log_ai.infer import Prediction
from log_ai.parser import ParsedAccessRecord


class _StubClassifier:
    """Deterministic stub classifier implementing `LogClassifier` for fast E2E CLI tests."""

    @property
    def backend_name(self) -> str:
        return "stub-onnx"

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
                out.append(Prediction("path_traversal_rce", 0.99, "path_traversal_rce", 0.99, ""))
            elif ".env" in rec.path:
                out.append(Prediction("secret_cms_probe", 0.95, "secret_cms_probe", 0.95, ""))
            else:
                out.append(Prediction("benign", 0.98, "benign", 0.98, ""))
        return out


def _make_cfg(tmp_path: Path, *, max_lines: int = 5000, checkpoint: int = 500) -> AppConfig:
    return AppConfig(
        pull=PullConfig(local_cache_dir=tmp_path / "cache", files=("access.log", "access.log.1")),
        model=ModelConfig(
            backend="onnx",
            batch_size=4,
            max_lines_per_run=max_lines,
            checkpoint_every=checkpoint,
        ),
        state=StateConfig(
            db_path=tmp_path / "state.db",
            window_seconds=60.0,
            alert_cooldown_seconds=1800.0,
        ),
        reporting=ReportingConfig(reports_dir=tmp_path / "reports"),
    )


def test_run_poll_end_to_end_cooldown_partial_eof_and_logrotate(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cache = cfg.pull.local_cache_dir
    cache.mkdir(parents=True)
    active = cache / "access.log"
    rotated = cache / "access.log.1"

    # Initial lines: 1 benign, 2 RCE from same IP (2nd suppressed by cooldown), 1 probe, 1 partial EOF line
    active.write_bytes(
        b'192.0.2.1 - - [20/Nov/2026:10:00:00 +0000] "GET /blog/ HTTP/1.1" 200 1000 "-" "Mozilla"\n'
        b'198.51.100.5 - - [20/Nov/2026:10:00:05 +0000] "GET /cgi-bin/.%2e/bin/sh?token=s1 HTTP/1.1" 400 150 "-" "curl"\n'
        b'198.51.100.5 - - [20/Nov/2026:10:00:10 +0000] "GET /cgi-bin/.%2e/etc/passwd HTTP/1.1" 400 150 "-" "curl"\n'
        b'203.0.113.8 - - [20/Nov/2026:10:00:15 +0000] "GET /.env HTTP/1.1" 404 150 "-" "curl"\n'
        b'192.0.2.9 - - [20/Nov/2026:10:00:20 +0000] "GET /partial'  # no trailing newline!
    )

    clf = _StubClassifier()
    res1 = run_poll(cfg, no_pull=True, classifier=clf)
    assert res1["status"] == "ok"
    assert res1["backend"] == "stub-onnx"
    assert res1["new_lines_analyzed"] == 4  # partial EOF line NOT consumed
    assert res1["has_immediate_alerts"] is True
    assert res1["alert_count"] == 1  # 2nd RCE from same IP suppressed by 30-min cooldown
    assert "s1" not in res1["telegram_messages"][0]["text"]
    assert res1["telegram_messages"][0]["disable_web_page_preview"] is True

    # Finish the partial line, rotate access.log -> access.log.1, and create new access.log with a 200 probe
    with active.open("ab") as fh:
        fh.write(b' HTTP/1.1" 200 500 "-" "Mozilla"\n')
    active.rename(rotated)
    active.write_bytes(
        b'203.0.113.9 - - [20/Nov/2026:10:05:00 +0000] "GET /.env HTTP/1.1" 200 300 "-" "curl"\n'
    )

    res2 = run_poll(cfg, no_pull=True, classifier=clf)
    # 1 drained line from rotated access.log.1 + 1 new line from active access.log
    assert res2["new_lines_analyzed"] == 2
    assert res2["alert_count"] == 1  # /.env returning HTTP 200 escalated!
    assert res2["immediate_alerts"][0]["reason"] == "escalated_status_200"
    # alert_id increments across separate runs on the same day (not reset to 0001)
    assert res1["immediate_alerts"][0]["alert_id"] == "2026-11-20-0001"
    assert res2["immediate_alerts"][0]["alert_id"] == "2026-11-20-0002"

    # Digest subcommand renders atomic report for 2026-11-20
    dig = run_digest(cfg, date_str="2026-11-20")
    assert dig["total_lines"] == 6
    assert dig["immediate_alerts"] == 2
    assert (tmp_path / "reports" / "2026-11-20.md").is_file()


def test_run_poll_enforces_spike_cap_and_resumes_cleanly(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, max_lines=3, checkpoint=2)
    cache = cfg.pull.local_cache_dir
    cache.mkdir(parents=True)
    lines = [
        f'192.0.2.{i} - - [20/Nov/2026:10:00:0{i} +0000] "GET /blog/{i} HTTP/1.1" 200 100 "-" "Mozilla"\n'
        for i in range(1, 6)
    ]
    (cache / "access.log").write_text("".join(lines), encoding="utf-8")

    clf = _StubClassifier()
    r1 = run_poll(cfg, no_pull=True, classifier=clf)
    r2 = run_poll(cfg, no_pull=True, classifier=clf)
    assert r1["new_lines_analyzed"] == 3
    assert r2["new_lines_analyzed"] == 2


def test_rotated_file_exceeding_max_lines_per_run_resumes_without_rereading(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, max_lines=2, checkpoint=2)
    cache = cfg.pull.local_cache_dir
    cache.mkdir(parents=True)
    active = cache / "access.log"
    rotated = cache / "access.log.1"

    # Write 1 line and checkpoint, then append 4 more lines, rotate -> .1, and write 1 active line
    active.write_text(
        '192.0.2.1 - - [20/Nov/2026:10:00:00 +0000] "GET /blog/0 HTTP/1.1" 200 100 "-" "Mozilla"\n',
        encoding="utf-8",
    )
    clf = _StubClassifier()
    assert run_poll(cfg, no_pull=True, classifier=clf)["new_lines_analyzed"] == 1

    with active.open("a", encoding="utf-8") as fh:
        for i in range(1, 5):
            fh.write(
                f'192.0.2.1 - - [20/Nov/2026:10:00:0{i} +0000] "GET /blog/{i} HTTP/1.1" 200 100 "-" "Mozilla"\n'
            )
    active.rename(rotated)
    active.write_text(
        '192.0.2.1 - - [20/Nov/2026:10:01:00 +0000] "GET /blog/new HTTP/1.1" 200 100 "-" "Mozilla"\n',
        encoding="utf-8",
    )

    # 4 unread lines in .1 + 1 in active = 5 lines drained across 3 runs (2 + 2 + 1), zero duplicates
    assert run_poll(cfg, no_pull=True, classifier=clf)["new_lines_analyzed"] == 2
    assert run_poll(cfg, no_pull=True, classifier=clf)["new_lines_analyzed"] == 2
    assert run_poll(cfg, no_pull=True, classifier=clf)["new_lines_analyzed"] == 1
    assert run_poll(cfg, no_pull=True, classifier=clf)["new_lines_analyzed"] == 0


def test_score_file_and_cli_version(tmp_path: Path, capsys) -> None:
    cfg = _make_cfg(tmp_path)
    sample = tmp_path / "sample.log"
    sample.write_text(
        '192.0.2.1 - - [20/Nov/2026:10:00:00 +0000] "GET /cgi-bin/.%2e/bin/sh HTTP/1.1" 400 150 "-" "curl"\n',
        encoding="utf-8",
    )
    rendered, out = run_score_file(cfg, file_path=sample, classifier=_StubClassifier())
    assert rendered is None
    assert out["lines_scored"] == 1
    assert out["immediate_alert_count"] == 1

    assert main(["--version"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip()
    assert json.loads(json.dumps(out))["status"] == "ok"


def test_cli_run_notify_telegram_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    """Exercise main(['run', ..., '--notify-telegram']) through real run_poll and send_telegram_alerts."""
    cfg = _make_cfg(tmp_path)
    cfg.pull.local_cache_dir.mkdir(parents=True)
    (cfg.pull.local_cache_dir / "access.log").write_text(
        '198.51.100.77 - - [20/Nov/2026:10:00:00 +0000] "GET /cgi-bin/.%2e/bin/sh HTTP/1.1" 400 150 "-" "curl/8.0"\n',
        encoding="utf-8",
    )

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("site_profile_path: site_profile.yaml\n", encoding="utf-8")

    monkeypatch.setattr("log_ai.cli.load_app_config", lambda p: cfg)
    monkeypatch.setattr("log_ai.cli.load_classifier", lambda m: _StubClassifier())
    monkeypatch.setenv("LOG_AI_TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
    monkeypatch.setenv("LOG_AI_TELEGRAM_CHAT_ID", "424242")

    posted: list[dict[str, object]] = []

    def fake_post(url: str, payload: dict[str, object], timeout: float) -> tuple[int, str]:
        posted.append(payload)
        return 200, '{"ok": true}'

    monkeypatch.setattr("log_ai.notifier._default_post_json", fake_post)
    monkeypatch.setattr(
        "log_ai.cli.send_telegram_alerts",
        lambda alerts: __import__("log_ai.notifier", fromlist=["send_telegram_alerts"]).send_telegram_alerts(
            alerts, post_fn=fake_post
        ),
    )

    rc = main(["run", "--config", str(cfg_path), "--no-pull", "--notify-telegram"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["alert_count"] == 1
    assert out["telegram_delivery"] == {"sent": 1, "failed": 0, "errors": []}
    assert len(posted) == 1
    assert posted[0]["disable_web_page_preview"] is True
    assert "198.51.100.77" in str(posted[0]["text"])
    assert "path_traversal_rce" in str(posted[0]["text"])
