"""Tests for public-GitHub privacy and anonymization guardrails."""

from pathlib import Path

from log_ai.privacy import is_allowed_ipv4, scan_repository, scan_text


def _ip(*octets: int) -> str:
    return ".".join(str(o) for o in octets)


def test_allowed_and_disallowed_ipv4() -> None:
    assert is_allowed_ipv4("192.0.2.10")
    assert is_allowed_ipv4("198.51.100.42")
    assert is_allowed_ipv4("203.0.113.99")
    assert is_allowed_ipv4("127.0.0.1")
    assert is_allowed_ipv4("0.0.0.0")
    assert is_allowed_ipv4("169.254.169.254")

    assert not is_allowed_ipv4(_ip(192, 168, 1, 10))
    assert not is_allowed_ipv4(_ip(10, 0, 0, 5))
    assert not is_allowed_ipv4(_ip(8, 8, 8, 8))


def test_scan_text_detects_leaks_and_ignores_safe_placeholders() -> None:
    user = "alice"
    fake_home = f"/Users/{user}/project"
    fake_rfc1918 = _ip(192, 168, 1, 42)
    sample = "\n".join(
        [
            "safe: example.com 192.0.2.55 Chrome/145.0.0.0 public/home/js",
            f"bad_path: {fake_home}",
            f"bad_ip: {fake_rfc1918}",
            "bad_term: secret-host.internal",
        ]
    )
    findings = scan_text(sample, Path("dummy.txt"), denylist_terms=["secret-host"])
    rules = {(f.line_number, f.rule) for f in findings}
    assert rules == {
        (2, "home_path"),
        (3, "disallowed_ipv4"),
        (4, "denylist_term"),
    }


def test_repository_passes_privacy_scan() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    findings = scan_repository(repo_root)
    assert findings == [], f"Privacy findings detected: {findings}"
