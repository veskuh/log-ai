"""Defensive, linear-time Nginx access & error log parser.

Key safety properties:
- Binary streaming with a hard 16 KiB per-line byte cap (never unbounded readline).
- Lossless byte decoding escaping invalid UTF-8 and ASCII control bytes as `\\xNN`.
- Linear-time, non-backtracking parsing with an explicit `<UNPARSEABLE>` fallback.
- Partial-line EOF safety for incremental log tailing and logrotate handling.
"""

from __future__ import annotations

import gzip
import lzma
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

from log_ai.site_profile import SiteProfile

MAX_LINE_BYTES = 16 * 1024  # 16 KiB hard cap per log line
READ_CHUNK_BYTES = 64 * 1024
UNPARSEABLE_PREVIEW_CHARS = 240

# Linear-time regexes: every group excludes its immediately following delimiter.
_ACCESS_LINE_RE = re.compile(
    r'^(\S+) (\S+) (\S+) \[([^\]]+)\] "([^"]*)" (\d{3}) (\S+) "([^"]*)" "([^"]*)"'
)
_HTTP_METHOD_RE = re.compile(r"^[A-Z]{2,15}$")
_ERROR_LINE_RE = re.compile(
    r"^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) \[([a-z]+)\] (\d+#\d+): (?:\*(\d+) )?(.*)$"
)
_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


@dataclass(frozen=True)
class BoundedLine:
    raw: bytes
    start_offset: int
    end_offset: int
    line_truncated: bool
    original_byte_len: int


@dataclass(frozen=True)
class ParsedAccessRecord:
    ip: str
    remote_user: str
    timestamp: float | None
    raw_timestamp: str
    method: str
    raw_target: str
    path: str
    query: str
    proto: str
    status: int
    bytes_sent: int
    referrer: str
    referrer_type: str  # "none" | "self" | "external"
    user_agent: str
    raw_request: str
    parse_error: bool = False
    is_malformed_request: bool = False
    line_truncated: bool = False
    original_line_bytes: int = 0


@dataclass(frozen=True)
class ParsedErrorRecord:
    timestamp: float | None
    raw_timestamp: str
    level: str
    message: str
    client_ip: str
    server: str
    request: str
    parse_error: bool = False
    line_truncated: bool = False


def iter_bounded_lines(
    stream: BinaryIO,
    *,
    max_line_bytes: int = MAX_LINE_BYTES,
    start_offset: int = 0,
    require_newline: bool = False,
    chunk_size: int = READ_CHUNK_BYTES,
) -> Iterator[BoundedLine]:
    """Yield lines from a binary stream without ever buffering more than `max_line_bytes`.

    If `require_newline=True`, an incomplete trailing line without `\\n` at EOF is not
    yielded (so callers can safely preserve byte offsets across live appends).
    """
    if start_offset > 0:
        stream.seek(start_offset)

    offset = start_offset
    line_start = start_offset
    buf = bytearray()
    orig_len = 0
    truncated = False

    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break

        pos = 0
        chunk_len = len(chunk)
        while pos < chunk_len:
            nl_idx = chunk.find(b"\n", pos)
            if nl_idx == -1:
                piece = chunk[pos:]
                piece_len = len(piece)
                orig_len += piece_len
                remaining = max_line_bytes - len(buf)
                if remaining > 0:
                    buf.extend(piece[:remaining])
                if piece_len > remaining:
                    truncated = True
                offset += piece_len
                break

            piece = chunk[pos:nl_idx]
            piece_len = len(piece)
            orig_len += piece_len
            remaining = max_line_bytes - len(buf)
            if remaining > 0:
                buf.extend(piece[:remaining])
            if piece_len > remaining:
                truncated = True

            # Strip trailing CR if CRLF
            if buf.endswith(b"\r"):
                del buf[-1]

            end_offset = offset + piece_len + 1  # include '\n'
            yield BoundedLine(
                raw=bytes(buf),
                start_offset=line_start,
                end_offset=end_offset,
                line_truncated=truncated,
                original_byte_len=orig_len,
            )

            offset = end_offset
            line_start = end_offset
            buf.clear()
            orig_len = 0
            truncated = False
            pos = nl_idx + 1

    if orig_len > 0 and not require_newline:
        if buf.endswith(b"\r"):
            del buf[-1]
        yield BoundedLine(
            raw=bytes(buf),
            start_offset=line_start,
            end_offset=offset,
            line_truncated=truncated,
            original_byte_len=orig_len,
        )


def iter_log_file(
    path: Path | str,
    *,
    max_line_bytes: int = MAX_LINE_BYTES,
    start_offset: int = 0,
    require_newline: bool = False,
) -> Iterator[BoundedLine]:
    """Read a plain, `.gz`, or `.xz` compressed log file with bounded per-line memory."""
    file_path = Path(path)
    if file_path.suffix == ".xz":
        with lzma.open(file_path, "rb") as fh:
            yield from iter_bounded_lines(
                fh,
                max_line_bytes=max_line_bytes,
                start_offset=start_offset,
                require_newline=require_newline,
            )
    elif file_path.suffix == ".gz":
        with gzip.open(file_path, "rb") as fh:
            yield from iter_bounded_lines(
                fh,
                max_line_bytes=max_line_bytes,
                start_offset=start_offset,
                require_newline=require_newline,
            )
    else:
        with file_path.open("rb") as fh:
            yield from iter_bounded_lines(
                fh,
                max_line_bytes=max_line_bytes,
                start_offset=start_offset,
                require_newline=require_newline,
            )


def decode_safe_bytes(data: bytes) -> str:
    """Losslessly decode bytes, escaping invalid UTF-8 and ASCII control bytes as `\\xNN`."""
    decoded = data.decode("utf-8", errors="surrogateescape")
    out: list[str] = []
    for ch in decoded:
        code = ord(ch)
        if 0xDC80 <= code <= 0xDCFF:
            out.append(f"\\x{code - 0xDC00:02X}")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02X}")
        else:
            out.append(ch)
    return "".join(out)


def parse_nginx_timestamp(raw_ts: str) -> float | None:
    """Fast parser for Nginx access timestamp: `20/Nov/2026:00:44:05 +0100`."""
    # Expected fixed length: 26 chars
    if len(raw_ts) != 26 or raw_ts[2] != "/" or raw_ts[6] != "/" or raw_ts[11] != ":":
        return None
    month = _MONTHS.get(raw_ts[3:6])
    if month is None:
        return None
    try:
        day = int(raw_ts[0:2])
        year = int(raw_ts[7:11])
        hour = int(raw_ts[12:14])
        minute = int(raw_ts[15:17])
        second = int(raw_ts[18:20])
        tz_sign = 1 if raw_ts[21] == "+" else (-1 if raw_ts[21] == "-" else 0)
        if tz_sign == 0:
            return None
        tz_hour = int(raw_ts[22:24])
        tz_min = int(raw_ts[24:26])
        tz = timezone(timedelta(hours=tz_sign * tz_hour, minutes=tz_sign * tz_min))
        return datetime(year, month, day, hour, minute, second, tzinfo=tz).timestamp()
    except ValueError:
        return None


def _classify_referrer(referrer: str, profile: SiteProfile) -> str:
    if not referrer or referrer == "-":
        return "none"
    try:
        parsed = urlsplit(referrer)
    except ValueError:
        return "external"
    if not parsed.netloc:
        return "external"
    return "self" if profile.is_self_domain(parsed.netloc) else "external"


def _head_tail_preview(text: str, max_chars: int = UNPARSEABLE_PREVIEW_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    marker = "...<TRUNC>..."
    keep = max_chars - len(marker)
    head = keep // 2
    tail = keep - head
    return f"{text[:head]}{marker}{text[-tail:]}"


def _split_request_line(raw_request: str) -> tuple[str, str, str, str, str, bool]:
    """Parse HTTP request string into (method, raw_target, path, query, proto, is_malformed)."""
    if not raw_request:
        return "<MALFORMED>", "", "", "", "", True

    parts = raw_request.split(" ")
    if len(parts) == 3:
        method, target, proto = parts
        if _HTTP_METHOD_RE.match(method) and proto.startswith("HTTP/"):
            path, _, query = target.partition("?")
            return method, target, path, query, proto, False

    if len(parts) == 2:
        method, target = parts
        if _HTTP_METHOD_RE.match(method) and target:
            path, _, query = target.partition("?")
            return method, target, path, query, "", False

    return "<MALFORMED>", raw_request, raw_request, "", "", True


def parse_access_line(
    raw_line: bytes | str,
    *,
    profile: SiteProfile | None = None,
    line_truncated: bool = False,
    original_line_bytes: int | None = None,
) -> ParsedAccessRecord:
    """Parse a single Nginx combined access log line safely with an `<UNPARSEABLE>` fallback."""
    site = profile or SiteProfile()
    if isinstance(raw_line, bytes):
        orig_bytes = original_line_bytes if original_line_bytes is not None else len(raw_line)
        line = decode_safe_bytes(raw_line)
    else:
        orig_bytes = (
            original_line_bytes
            if original_line_bytes is not None
            else len(raw_line.encode("utf-8", errors="replace"))
        )
        line = decode_safe_bytes(raw_line.encode("utf-8", errors="surrogateescape"))

    match = _ACCESS_LINE_RE.match(line)
    if not match:
        preview = _head_tail_preview(line)
        return ParsedAccessRecord(
            ip="-",
            remote_user="-",
            timestamp=None,
            raw_timestamp="",
            method="<UNPARSEABLE>",
            raw_target=preview,
            path=preview,
            query="",
            proto="",
            status=0,
            bytes_sent=0,
            referrer="-",
            referrer_type="none",
            user_agent="-",
            raw_request=preview,
            parse_error=True,
            is_malformed_request=True,
            line_truncated=line_truncated,
            original_line_bytes=orig_bytes,
        )

    ip, _ident, remote_user, raw_ts, raw_req, status_s, bytes_s, ref, ua = match.groups()
    method, raw_target, path, query, proto, is_malformed = _split_request_line(raw_req)
    bytes_sent = int(bytes_s) if bytes_s.isdigit() else 0

    return ParsedAccessRecord(
        ip=ip,
        remote_user=remote_user,
        timestamp=parse_nginx_timestamp(raw_ts),
        raw_timestamp=raw_ts,
        method=method,
        raw_target=raw_target,
        path=path,
        query=query,
        proto=proto,
        status=int(status_s),
        bytes_sent=bytes_sent,
        referrer=ref,
        referrer_type=_classify_referrer(ref, site),
        user_agent=ua,
        raw_request=raw_req,
        parse_error=False,
        is_malformed_request=is_malformed,
        line_truncated=line_truncated,
        original_line_bytes=orig_bytes,
    )


def _extract_kv(tail: str, key: str) -> str:
    needle = f", {key}: "
    idx = tail.find(needle)
    if idx == -1:
        return ""
    start = idx + len(needle)
    if start < len(tail) and tail[start] == '"':
        end = tail.find('"', start + 1)
        return tail[start + 1 : end] if end != -1 else tail[start + 1 :]
    end = tail.find(", ", start)
    return tail[start:end] if end != -1 else tail[start:]


def parse_error_line(
    raw_line: bytes | str,
    *,
    line_truncated: bool = False,
) -> ParsedErrorRecord:
    """Parse a single Nginx error log line safely with an `<UNPARSEABLE>` fallback."""
    if isinstance(raw_line, bytes):
        line = decode_safe_bytes(raw_line)
    else:
        line = decode_safe_bytes(raw_line.encode("utf-8", errors="surrogateescape"))

    match = _ERROR_LINE_RE.match(line)
    if not match:
        return ParsedErrorRecord(
            timestamp=None,
            raw_timestamp="",
            level="unknown",
            message=_head_tail_preview(line),
            client_ip="-",
            server="",
            request="",
            parse_error=True,
            line_truncated=line_truncated,
        )

    raw_ts, level, _pid, _conn, rest = match.groups()
    try:
        ts = datetime.strptime(raw_ts, "%Y/%m/%d %H:%M:%S").replace(tzinfo=UTC).timestamp()
    except ValueError:
        ts = None

    msg_end = rest.find(", client: ")
    message = rest[:msg_end] if msg_end != -1 else rest

    return ParsedErrorRecord(
        timestamp=ts,
        raw_timestamp=raw_ts,
        level=level,
        message=message,
        client_ip=_extract_kv(rest, "client") or "-",
        server=_extract_kv(rest, "server"),
        request=_extract_kv(rest, "request"),
        parse_error=False,
        line_truncated=line_truncated,
    )
