"""Deterministic Telegram Bot API notifier for immediate alerts.

Uses only Python's standard library (`urllib.request`) so the production
runtime stays minimal. All alert strings are assumed to have already passed
through `log_ai.reporter` sanitization; link previews are always disabled and
no `parse_mode` is set so untrusted log fragments can never trigger markup
injection or Telegram parse errors.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_API_BASE = "https://api.telegram.org"
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_TELEGRAM_TEXT_CHARS = 4000


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str
    chat_id: str
    api_base: str = DEFAULT_API_BASE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class TelegramDispatchResult:
    sent: int
    failed: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sent": self.sent,
            "failed": self.failed,
            "errors": list(self.errors),
        }


def load_telegram_config_from_env() -> TelegramConfig:
    """Load Telegram credentials from environment variables.

    Supports `LOG_AI_TELEGRAM_BOT_TOKEN` (fallback `TELEGRAM_BOT_TOKEN`) and
    `LOG_AI_TELEGRAM_CHAT_ID` (fallbacks `TELEGRAM_CHAT_ID`, `TELEGRAM_HOME_CHANNEL`).
    """
    token = (
        os.environ.get("LOG_AI_TELEGRAM_BOT_TOKEN")
        or os.environ.get("TELEGRAM_BOT_TOKEN")
        or ""
    ).strip()
    chat_id = (
        os.environ.get("LOG_AI_TELEGRAM_CHAT_ID")
        or os.environ.get("TELEGRAM_CHAT_ID")
        or os.environ.get("TELEGRAM_HOME_CHANNEL")
        or ""
    ).strip()
    if not token:
        raise ValueError(
            "Missing Telegram bot token: set LOG_AI_TELEGRAM_BOT_TOKEN (or TELEGRAM_BOT_TOKEN)."
        )
    if not chat_id:
        raise ValueError(
            "Missing Telegram chat ID: set LOG_AI_TELEGRAM_CHAT_ID (or TELEGRAM_CHAT_ID)."
        )
    api_base = os.environ.get("LOG_AI_TELEGRAM_API_BASE", DEFAULT_API_BASE).strip().rstrip("/")
    return TelegramConfig(bot_token=token, chat_id=chat_id, api_base=api_base or DEFAULT_API_BASE)


def _redact_token(message: str, token: str) -> str:
    if not token:
        return message
    return message.replace(token, "[REDACTED_TOKEN]")


def _truncate_telegram_text(text: str) -> str:
    if len(text) <= MAX_TELEGRAM_TEXT_CHARS:
        return text
    suffix = "\n...[truncated]"
    return text[: MAX_TELEGRAM_TEXT_CHARS - len(suffix)] + suffix


def _default_post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", resp.getcode()))
            return status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        return int(exc.code), err_body


def send_telegram_alerts(
    alerts: Sequence[dict[str, Any]],
    *,
    config: TelegramConfig | None = None,
    post_fn: Callable[[str, dict[str, Any], float], tuple[int, str]] = _default_post_json,
) -> TelegramDispatchResult:
    """Deliver pre-rendered immediate alerts to Telegram with link previews disabled."""
    if not alerts:
        return TelegramDispatchResult(sent=0, failed=0, errors=())

    cfg = config if config is not None else load_telegram_config_from_env()
    url = f"{cfg.api_base}/bot{cfg.bot_token}/sendMessage"

    sent = 0
    failed = 0
    errors: list[str] = []

    for item in alerts:
        text = str(item.get("telegram_text") or item.get("text") or "").strip()
        alert_id = str(item.get("alert_id", "unknown"))
        if not text:
            failed += 1
            errors.append(f"{alert_id}: empty telegram_text")
            continue

        payload = {
            "chat_id": cfg.chat_id,
            "text": _truncate_telegram_text(text),
            "disable_web_page_preview": True,
        }
        try:
            status, resp_body = post_fn(url, payload, cfg.timeout_seconds)
            if 200 <= status < 300:
                parsed = json.loads(resp_body) if resp_body else {"ok": True}
                if parsed.get("ok", True):
                    sent += 1
                else:
                    failed += 1
                    desc = str(parsed.get("description", "unknown error"))
                    errors.append(f"{alert_id}: Telegram API error: {_redact_token(desc, cfg.bot_token)}")
            else:
                failed += 1
                errors.append(
                    f"{alert_id}: HTTP {status}: {_redact_token(resp_body[:200], cfg.bot_token)}"
                )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            failed += 1
            errors.append(f"{alert_id}: {_redact_token(str(exc), cfg.bot_token)}")

    return TelegramDispatchResult(sent=sent, failed=failed, errors=tuple(errors))
