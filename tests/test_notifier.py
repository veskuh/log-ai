"""Tests for the stdlib Telegram Bot API notifier and CLI `--notify-telegram` flag."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from log_ai.cli import main
from log_ai.notifier import (
    MAX_TELEGRAM_TEXT_CHARS,
    TelegramConfig,
    load_telegram_config_from_env,
    send_telegram_alerts,
)


def test_send_telegram_alerts_noop_when_empty() -> None:
    called = False

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
        nonlocal called
        called = True
        return 200, '{"ok": true}'

    res = send_telegram_alerts([], post_fn=fake_post)
    assert res.sent == 0
    assert res.failed == 0
    assert res.errors == ()
    assert not called


def test_load_telegram_config_env_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LOG_AI_TELEGRAM_BOT_TOKEN",
        "TELEGRAM_BOT_TOKEN",
        "LOG_AI_TELEGRAM_CHAT_ID",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_HOME_CHANNEL",
    ):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValueError, match="bot token"):
        load_telegram_config_from_env()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:FAKE_TOKEN_EXAMPLE")
    with pytest.raises(ValueError, match="chat ID"):
        load_telegram_config_from_env()

    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "999999")
    cfg = load_telegram_config_from_env()
    assert cfg.bot_token == "123456:FAKE_TOKEN_EXAMPLE"
    assert cfg.chat_id == "999999"

    monkeypatch.setenv("LOG_AI_TELEGRAM_BOT_TOKEN", "654321:PRIMARY_TOKEN")
    monkeypatch.setenv("LOG_AI_TELEGRAM_CHAT_ID", "111111")
    cfg2 = load_telegram_config_from_env()
    assert cfg2.bot_token == "654321:PRIMARY_TOKEN"
    assert cfg2.chat_id == "111111"


def test_send_telegram_alerts_payload_and_truncation() -> None:
    captured: list[tuple[str, dict[str, Any], float]] = []

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
        captured.append((url, payload, timeout))
        return 200, '{"ok": true}'

    cfg = TelegramConfig(
        bot_token="123456:SECRET_TEST_TOKEN",
        chat_id="424242",
        api_base="https://api.telegram.example.com",
        timeout_seconds=10.0,
    )
    alerts = [
        {"alert_id": "2026-06-01-0001", "text": "Alert from 198.51.100.10"},
        {"alert_id": "2026-06-01-0002", "telegram_text": "A" * (MAX_TELEGRAM_TEXT_CHARS + 500)},
    ]

    res = send_telegram_alerts(alerts, config=cfg, post_fn=fake_post)
    assert res.sent == 2
    assert res.failed == 0
    assert res.errors == ()
    assert len(captured) == 2

    url, payload, timeout = captured[0]
    assert url == "https://api.telegram.example.com/bot123456:SECRET_TEST_TOKEN/sendMessage"
    assert timeout == 10.0
    assert payload["chat_id"] == "424242"
    assert payload["text"] == "Alert from 198.51.100.10"
    assert payload["disable_web_page_preview"] is True
    assert "parse_mode" not in payload

    assert len(captured[1][1]["text"]) <= MAX_TELEGRAM_TEXT_CHARS
    assert captured[1][1]["text"].endswith("...[truncated]")


def test_send_telegram_alerts_redacts_token_on_failure() -> None:
    secret = "123456:DO_NOT_LEAK_TOKEN"
    cfg = TelegramConfig(bot_token=secret, chat_id="424242")

    def failing_post(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
        raise urllib.error.URLError(f"failed calling {url}")

    res = send_telegram_alerts(
        [{"alert_id": "2026-06-01-0001", "telegram_text": "alert body"}],
        config=cfg,
        post_fn=failing_post,
    )
    assert res.sent == 0
    assert res.failed == 1
    assert len(res.errors) == 1
    assert secret not in res.errors[0]
    assert "[REDACTED_TOKEN]" in res.errors[0]


def test_cli_run_notify_telegram_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("site_profile_path: site_profile.yaml\n", encoding="utf-8")

    monkeypatch.setattr("log_ai.cli.load_app_config", lambda p: object())
    monkeypatch.setattr(
        "log_ai.cli.run_poll",
        lambda cfg, no_pull=False: {
            "schema_version": 1,
            "status": "ok",
            "immediate_alerts": [
                {"alert_id": "2026-06-01-0001", "label": "path_traversal_rce"}
            ],
            "telegram_messages": [
                {
                    "alert_id": "2026-06-01-0001",
                    "disable_web_page_preview": True,
                    "text": "High severity alert",
                }
            ],
        },
    )

    sent_batches: list[list[dict[str, Any]]] = []

    def fake_send(alerts: list[dict[str, Any]]) -> Any:
        sent_batches.append(list(alerts))
        from log_ai.notifier import TelegramDispatchResult

        return TelegramDispatchResult(sent=len(alerts), failed=0, errors=())

    monkeypatch.setattr("log_ai.cli.send_telegram_alerts", fake_send)

    rc = main(["run", "--config", str(cfg_path), "--no-pull", "--notify-telegram"])
    assert rc == 0
    assert len(sent_batches) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["telegram_delivery"] == {"sent": 1, "failed": 0, "errors": []}


def test_cli_ping_telegram(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent_batches: list[list[dict[str, Any]]] = []

    def fake_send(alerts: list[dict[str, Any]]) -> Any:
        sent_batches.append(list(alerts))
        from log_ai.notifier import TelegramDispatchResult

        return TelegramDispatchResult(sent=len(alerts), failed=0, errors=())

    monkeypatch.setattr("log_ai.cli.send_telegram_alerts", fake_send)

    rc = main(["ping-telegram"])
    assert rc == 0
    assert len(sent_batches) == 1
    assert sent_batches[0][0]["alert_id"] == "ping"
    assert "[log-ai PING]" in sent_batches[0][0]["text"]
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["telegram_delivery"] == {"sent": 1, "failed": 0, "errors": []}
