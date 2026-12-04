"""Unit tests for the defensive Nginx access & error log parser."""

from __future__ import annotations

import gzip
import io
import lzma
from pathlib import Path

from log_ai.parser import (
    MAX_LINE_BYTES,
    decode_safe_bytes,
    iter_bounded_lines,
    iter_log_file,
    parse_access_line,
    parse_error_line,
    parse_nginx_timestamp,
)
from log_ai.site_profile import SiteProfile


def test_parse_standard_access_line_splits_path_query_and_referrer() -> None:
    line = (
        '192.0.2.10 - - [20/Nov/2026:00:44:05 +0100] '
        '"GET /blog/post?page=2&sort=asc HTTP/1.1" 200 3069 '
        '"https://example.com/blog/" "Mozilla/5.0 (Test)"'
    )
    rec = parse_access_line(line, profile=SiteProfile())
    assert not rec.parse_error
    assert not rec.is_malformed_request
    assert rec.ip == "192.0.2.10"
    assert rec.method == "GET"
    assert rec.path == "/blog/post"
    assert rec.query == "page=2&sort=asc"
    assert rec.proto == "HTTP/1.1"
    assert rec.status == 200
    assert rec.bytes_sent == 3069
    assert rec.referrer_type == "self"
    assert rec.user_agent == "Mozilla/5.0 (Test)"
    assert rec.timestamp == parse_nginx_timestamp("20/Nov/2026:00:44:05 +0100")


def test_parse_external_and_none_referrers() -> None:
    ext = (
        '198.51.100.5 - - [20/Nov/2026:00:44:05 +0100] '
        '"GET / HTTP/1.1" 200 100 "https://other.invalid/ref" "curl/8.5"'
    )
    none_ref = (
        '198.51.100.5 - - [20/Nov/2026:00:44:05 +0100] '
        '"GET / HTTP/1.1" 200 100 "-" "curl/8.5"'
    )
    assert parse_access_line(ext).referrer_type == "external"
    assert parse_access_line(none_ref).referrer_type == "none"


def test_parse_malformed_binary_and_http2_preface_requests() -> None:
    ghost = (
        b'203.0.113.7 - - [20/Nov/2026:01:00:00 +0100] '
        b'"Gh0st\xad\x00\x00\x00\xe0" 400 150 "-" "-"'
    )
    rec = parse_access_line(ghost)
    assert not rec.parse_error
    assert rec.is_malformed_request
    assert rec.method == "<MALFORMED>"
    assert r"\xAD\x00\x00\x00\xE0" in rec.path
    assert rec.status == 400

    h2 = (
        '203.0.113.8 - - [20/Nov/2026:01:00:00 +0100] '
        '"PRI * HTTP/2.0" 400 150 "-" "-"'
    )
    rec_h2 = parse_access_line(h2)
    assert not rec_h2.parse_error
    assert rec_h2.method == "PRI"
    assert rec_h2.path == "*"
    assert rec_h2.proto == "HTTP/2.0"


def test_parse_completely_unparseable_line_uses_fallback() -> None:
    garbage = b"not an nginx log line \xff\xfe\x00 " + b"A" * 500
    rec = parse_access_line(garbage, line_truncated=True, original_line_bytes=20000)
    assert rec.parse_error
    assert rec.is_malformed_request
    assert rec.method == "<UNPARSEABLE>"
    assert rec.line_truncated
    assert rec.original_line_bytes == 20000
    assert "...<TRUNC>..." in rec.path
    assert r"\xFF\xFE\x00" in rec.path


def test_decode_safe_bytes_lossless_and_no_unicode_errors() -> None:
    raw = b"ok-\xc3\xa9-ctrl-\x00\x1b\x7f-bad-\x80\xff"
    decoded = decode_safe_bytes(raw)
    assert decoded == r"ok-é-ctrl-\x00\x1B\x7F-bad-\x80\xFF"


def test_iter_bounded_lines_enforces_16kib_cap_and_partial_eof() -> None:
    oversized = b"A" * (MAX_LINE_BYTES + 4096)
    stream = io.BytesIO(b"short1\n" + oversized + b"\npartial_no_nl")

    # require_newline=True skips trailing incomplete line
    lines_live = list(iter_bounded_lines(stream, require_newline=True, chunk_size=1024))
    assert len(lines_live) == 2
    assert lines_live[0].raw == b"short1"
    assert not lines_live[0].line_truncated
    assert lines_live[0].end_offset == len(b"short1\n")

    assert len(lines_live[1].raw) == MAX_LINE_BYTES
    assert lines_live[1].line_truncated
    assert lines_live[1].original_byte_len == MAX_LINE_BYTES + 4096
    assert lines_live[1].end_offset == len(b"short1\n") + MAX_LINE_BYTES + 4096 + 1

    # require_newline=False includes trailing line
    stream.seek(0)
    lines_all = list(iter_bounded_lines(stream, require_newline=False, chunk_size=1024))
    assert len(lines_all) == 3
    assert lines_all[2].raw == b"partial_no_nl"


def test_iter_log_file_reads_plain_gz_and_xz(tmp_path: Path) -> None:
    content = (
        b'192.0.2.1 - - [20/Nov/2026:00:44:05 +0100] "GET / HTTP/1.1" 200 10 "-" "UA"\n'
        b'192.0.2.2 - - [20/Nov/2026:00:44:06 +0100] "GET /a HTTP/1.1" 404 10 "-" "UA"\n'
    )
    plain = tmp_path / "access.log"
    plain.write_bytes(content)
    gz_file = tmp_path / "access.log.1.gz"
    gz_file.write_bytes(gzip.compress(content))
    xz_file = tmp_path / "access.log.xz"
    xz_file.write_bytes(lzma.compress(content))

    assert len(list(iter_log_file(plain))) == 2
    assert len(list(iter_log_file(gz_file))) == 2
    assert len(list(iter_log_file(xz_file))) == 2


def test_parse_error_line_standard_and_fallback() -> None:
    err_line = (
        '2026/11/13 06:44:08 [error] 1401#1401: *5234 open() "/srv/www/htdocs/.env" '
        'failed (2: No such file or directory), client: 198.51.100.20, '
        'server: example.com, request: "GET /.env HTTP/1.1", host: "example.com"'
    )
    rec = parse_error_line(err_line)
    assert not rec.parse_error
    assert rec.level == "error"
    assert rec.client_ip == "198.51.100.20"
    assert rec.server == "example.com"
    assert rec.request == "GET /.env HTTP/1.1"
    assert rec.timestamp is not None

    bad = parse_error_line(b"corrupted error line \x00\xff")
    assert bad.parse_error
    assert bad.level == "unknown"
