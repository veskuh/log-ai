"""Rolling IP-window feature builder & field-aware anti-padding model input formatter.

Design invariants:
- Never rely on global tail truncation for model inputs.
- Always place compact fixed headers ([WIN ...], [META ...], METHOD, PROTO, STATUS,
  BYTES, REF) first so they cannot be starved by attacker-controlled fields.
- Split PATH and QUERY and enforce independent per-field budgets (PATH, QUERY, UA)
  with head+tail preservation (`<head>...<TRUNC>...<tail>`), original lengths,
  truncation flag (`trunc`), and an omitted-middle anomaly signal (`mid_sig`).
"""

from __future__ import annotations

import re
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Protocol

from log_ai.parser import ParsedAccessRecord
from log_ai.site_profile import SiteProfile

TRUNC_MARKER = "...<TRUNC>..."

# High-signal indicators checked inside any omitted middle span during head+tail slicing
_MIDDLE_ANOMALY_RE = re.compile(
    r"(?i)"
    r"(?:\.\./|%2e%2e|\.%2e|\\x[0-9a-f]{2}|\$\{|"
    r"\{\{|<script|</script|onload\s*=|onerror\s*=|javascript:|"
    r"union[\s+%]+select|select[\s+%]+.+from|sleep\s*\(|benchmark\s*\(|"
    r"waitfor[\s+%]+delay|information_schema|extractvalue\s*\(|"
    r"/etc/passwd|/etc/shadow|/bin/sh|/bin/bash|\(\)\s*\{|"
    r"eval\s*\(|base64_decode|jndi:|169\.254\.169\.254|"
    r"['\"][\s+%]+or[\s+%]+['\"]?\d|wget[\s+%]+http|curl[\s+%]+http|"
    r"&&|\|\||;[\s+]*(?:sh|bash|wget|curl|cat|id)\b)"
)


class _EncodingLike(Protocol):
    @property
    def ids(self) -> list[int]: ...

    @property
    def offsets(self) -> list[tuple[int, int]]: ...


class TokenizerLike(Protocol):
    def encode(self, sequence: str, add_special_tokens: bool = ...) -> _EncodingLike: ...


@dataclass(frozen=True)
class WindowFeatures:
    reqs: int
    err_rate: float
    auth_err: int
    uniq_paths: int


@dataclass(frozen=True)
class FieldBudget:
    path_chars: int = 160
    query_chars: int = 180
    ua_chars: int = 120
    path_tokens: int = 68
    query_tokens: int = 72
    ua_tokens: int = 56


@dataclass(frozen=True)
class _WindowEvent:
    timestamp: float
    status: int
    is_auth_err: bool
    path: str


class RollingWindowTracker:
    """Memory-bounded per-IP rolling time window tracker (shared across train & inference)."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        profile: SiteProfile | None = None,
        max_tracked_ips: int = 10_000,
        max_events_per_ip: int = 512,
    ) -> None:
        self.window_seconds = window_seconds
        self.profile = profile or SiteProfile()
        self.max_tracked_ips = max_tracked_ips
        self.max_events_per_ip = max_events_per_ip
        self._events: OrderedDict[str, deque[_WindowEvent]] = OrderedDict()

    def is_auth_error(self, record: ParsedAccessRecord) -> bool:
        if record.status == 401:
            return True
        if record.status == 403:
            if record.path in self.profile.benign_403_exact_paths:
                return False
            return self.profile.is_auth_path(record.path)
        return False

    def observe(self, record: ParsedAccessRecord) -> WindowFeatures:
        """Record an event and return the IP's rolling window features including this event."""
        auth_err_flag = self.is_auth_error(record)
        if record.timestamp is None or not record.ip or record.ip == "-":
            return WindowFeatures(
                reqs=1,
                err_rate=1.0 if record.status >= 400 else 0.0,
                auth_err=1 if auth_err_flag else 0,
                uniq_paths=1,
            )

        ip = record.ip
        ts = record.timestamp
        cutoff = ts - self.window_seconds

        dq = self._events.get(ip)
        if dq is None:
            dq = deque()
            self._events[ip] = dq
            if len(self._events) > self.max_tracked_ips:
                self._events.popitem(last=False)
        else:
            self._events.move_to_end(ip)

        while dq and dq[0].timestamp < cutoff:
            dq.popleft()

        dq.append(
            _WindowEvent(
                timestamp=ts,
                status=record.status,
                is_auth_err=auth_err_flag,
                path=record.path[:128],
            )
        )
        while len(dq) > self.max_events_per_ip:
            dq.popleft()

        reqs = len(dq)
        err_count = sum(1 for ev in dq if ev.status >= 400)
        auth_errs = sum(1 for ev in dq if ev.is_auth_err)
        uniq_paths = len({ev.path for ev in dq})

        return WindowFeatures(
            reqs=reqs,
            err_rate=round(err_count / reqs, 2),
            auth_err=auth_errs,
            uniq_paths=uniq_paths,
        )

    def export_recent(self, min_timestamp: float) -> list[tuple[str, float, int, int, str]]:
        """Export active window events for persistence across short-lived CLI runs."""
        rows: list[tuple[str, float, int, int, str]] = []
        for ip, dq in self._events.items():
            for ev in dq:
                if ev.timestamp >= min_timestamp:
                    rows.append((ip, ev.timestamp, ev.status, int(ev.is_auth_err), ev.path))
        return rows

    def load_recent(self, rows: list[tuple[str, float, int, int, str]]) -> None:
        """Restore persisted window events sorted by timestamp."""
        for ip, ts, status, is_auth_err, path in sorted(rows, key=lambda r: r[1]):
            dq = self._events.get(ip)
            if dq is None:
                dq = deque()
                self._events[ip] = dq
                if len(self._events) > self.max_tracked_ips:
                    self._events.popitem(last=False)
            else:
                self._events.move_to_end(ip)
            dq.append(_WindowEvent(ts, status, bool(is_auth_err), path[:128]))
            while len(dq) > self.max_events_per_ip:
                dq.popleft()


def detect_middle_anomaly(omitted_middle: str) -> bool:
    """Return True if an omitted middle span contains high-signal attack indicators."""
    if not omitted_middle:
        return False
    return _MIDDLE_ANOMALY_RE.search(omitted_middle) is not None


def _slice_field_chars(text: str, max_chars: int) -> tuple[str, bool, str]:
    """Slice text preserving head and tail within `max_chars`; return (sliced, truncated, middle)."""
    if len(text) <= max_chars:
        return text, False, ""
    keep = max(2, max_chars - len(TRUNC_MARKER))
    head = keep // 2
    tail = keep - head
    middle = text[head : len(text) - tail]
    return f"{text[:head]}{TRUNC_MARKER}{text[-tail:]}", True, middle


def _slice_field_tokens(
    text: str,
    max_tokens: int,
    tokenizer: TokenizerLike,
) -> tuple[str, bool, str]:
    """Slice text preserving head and tail within `max_tokens`; return (sliced, trunc, middle)."""
    enc = tokenizer.encode(text, add_special_tokens=False)
    n_toks = len(enc.ids)
    if n_toks <= max_tokens:
        return text, False, ""

    marker_len = len(tokenizer.encode(TRUNC_MARKER, add_special_tokens=False).ids)
    keep_toks = max(2, max_tokens - max(1, marker_len))
    head_toks = keep_toks // 2
    tail_toks = keep_toks - head_toks

    offsets = enc.offsets
    if offsets and len(offsets) == n_toks:
        head_end = offsets[head_toks - 1][1]
        tail_start = offsets[n_toks - tail_toks][0]
        if 0 < head_end < tail_start < len(text):
            middle = text[head_end:tail_start]
            return f"{text[:head_end]}{TRUNC_MARKER}{text[tail_start:]}", True, middle

    # Fallback proportional char split if offsets are unavailable or degenerate
    approx_chars = max(len(TRUNC_MARKER) + 4, int(len(text) * (keep_toks / n_toks)))
    return _slice_field_chars(text, approx_chars)


def _bound_field(
    text: str,
    *,
    max_chars: int,
    max_tokens: int,
    tokenizer: TokenizerLike | None = None,
) -> tuple[str, bool, bool]:
    """Bound a single variable field with head+tail preservation and middle-anomaly check."""
    if not text:
        return "-", False, False

    truncated = False
    mid_sig = False
    current = text

    if tokenizer is not None:
        current, tok_trunc, middle = _slice_field_tokens(current, max_tokens, tokenizer)
        if tok_trunc:
            truncated = True
            mid_sig = mid_sig or detect_middle_anomaly(middle)

    if len(current) > max_chars:
        current, char_trunc, middle = _slice_field_chars(current, max_chars)
        if char_trunc:
            truncated = True
            mid_sig = mid_sig or detect_middle_anomaly(middle)

    return current, truncated, mid_sig


def format_model_input(
    record: ParsedAccessRecord,
    window: WindowFeatures,
    *,
    budget: FieldBudget | None = None,
    tokenizer: TokenizerLike | None = None,
) -> str:
    """Build a field-aware, anti-padding model input string.

    Guarantees dedicated, independent slots for PATH, QUERY, and UA after the compact
    fixed metadata/window prefix.
    """
    b = budget or FieldBudget()

    path_val, path_trunc, path_mid = _bound_field(
        record.path,
        max_chars=b.path_chars,
        max_tokens=b.path_tokens,
        tokenizer=tokenizer,
    )
    query_val, query_trunc, query_mid = _bound_field(
        record.query,
        max_chars=b.query_chars,
        max_tokens=b.query_tokens,
        tokenizer=tokenizer,
    )
    ua_val, ua_trunc, ua_mid = _bound_field(
        record.user_agent if record.user_agent != "-" else "",
        max_chars=b.ua_chars,
        max_tokens=b.ua_tokens,
        tokenizer=tokenizer,
    )

    any_trunc = int(record.line_truncated or path_trunc or query_trunc or ua_trunc)
    any_mid_sig = int(path_mid or query_mid or ua_mid)
    proto = record.proto or "-"

    return (
        f"[WIN reqs={window.reqs}/60s err_rate={window.err_rate:.2f} "
        f"auth_err={window.auth_err} uniq_paths={window.uniq_paths}] "
        f"[META path_len={len(record.path)} query_len={len(record.query)} "
        f"ua_len={0 if record.user_agent == '-' else len(record.user_agent)} "
        f"trunc={any_trunc} mid_sig={any_mid_sig}] "
        f"METHOD={record.method} PROTO={proto} STATUS={record.status} "
        f"BYTES={record.bytes_sent} REF={record.referrer_type} "
        f"PATH={path_val} QUERY={query_val} UA={ua_val}"
    )
