"""Privacy & anonymization checker for public-GitHub readiness.

Scans repository files (excluding gitignored/private directories) for:
1. Absolute local home-directory paths (macOS, Linux, or Windows user home prefixes).
2. IPv4 addresses outside RFC 5737 documentation ranges, loopback, wildcard, and
   standard SSRF metadata examples (169.254.169.254).
3. Case-insensitive terms listed in a local, gitignored `.privacy-denylist` file.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HOME_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.-])(?:/Users/|/home/)[A-Za-z0-9][A-Za-z0-9._-]*|"
    r"C:\\Users\\[A-Za-z0-9][A-Za-z0-9._-]*)"
)
# Match standalone IPv4 candidates not preceded by version prefixes like Chrome/ or v
IPV4_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![A-Za-z0-9_.-])"
)

ALLOWED_IPV4_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),     # RFC 5737 TEST-NET-1
    ipaddress.ip_network("198.51.100.0/24"),  # RFC 5737 TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),   # RFC 5737 TEST-NET-3
    ipaddress.ip_network("127.0.0.1/32"),     # Loopback
    ipaddress.ip_network("0.0.0.0/32"),       # Unspecified / bind wildcard
    ipaddress.ip_network("169.254.169.254/32"),  # Standard cloud metadata SSRF example
)

SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "nginx",
        "data",
        "models",
        "logs_cache",
        "reports",
        "dist",
        "build",
    }
)

SKIP_FILES = frozenset(
    {
        ".privacy-denylist",
        ".env",
        "config.yaml",
        "site_profile.yaml",
        ".DS_Store",
    }
)

SKIP_SUFFIXES = frozenset(
    {
        ".log",
        ".xz",
        ".gz",
        ".parquet",
        ".jsonl",
        ".csv",
        ".onnx",
        ".pt",
        ".pth",
        ".bin",
        ".safetensors",
        ".db",
        ".pem",
        ".key",
        ".pyc",
    }
)


@dataclass(frozen=True)
class PrivacyFinding:
    path: Path
    line_number: int
    rule: str
    detail: str


def is_allowed_ipv4(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True  # Not a valid IPv4 address (e.g., 999.0.0.1)
    return any(addr in net for net in ALLOWED_IPV4_NETWORKS)


def load_denylist(repo_root: Path) -> list[str]:
    denylist_path = repo_root / ".privacy-denylist"
    if not denylist_path.is_file():
        return []
    terms: list[str] = []
    for raw_line in denylist_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        terms.append(line.lower())
    return terms


def _iter_candidate_files(repo_root: Path) -> list[Path]:
    git_dir = repo_root / ".git"
    if git_dir.exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=repo_root,
                check=True,
                capture_output=True,
            )
            paths = []
            for raw in proc.stdout.split(b"\x00"):
                if not raw:
                    continue
                p = repo_root / raw.decode("utf-8", errors="surrogateescape")
                if p.is_file() and p.name not in SKIP_FILES:
                    paths.append(p)
            return sorted(paths)
        except (OSError, subprocess.CalledProcessError):
            pass

    results: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts[:-1]):
            continue
        if path.name in SKIP_FILES or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        results.append(path)
    return sorted(results)


def scan_text(
    text: str,
    path: Path,
    denylist_terms: list[str] | None = None,
) -> list[PrivacyFinding]:
    findings: list[PrivacyFinding] = []
    terms = denylist_terms or []

    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in HOME_PATH_RE.finditer(line):
            findings.append(
                PrivacyFinding(
                    path=path,
                    line_number=lineno,
                    rule="home_path",
                    detail=match.group(0),
                )
            )
        for match in IPV4_RE.finditer(line):
            ip_str = match.group(1)
            if not is_allowed_ipv4(ip_str):
                findings.append(
                    PrivacyFinding(
                        path=path,
                        line_number=lineno,
                        rule="disallowed_ipv4",
                        detail=ip_str,
                    )
                )
        lowered = line.lower()
        for term in terms:
            if term in lowered:
                findings.append(
                    PrivacyFinding(
                        path=path,
                        line_number=lineno,
                        rule="denylist_term",
                        detail=f"matched denylist entry (len={len(term)})",
                    )
                )
    return findings


def scan_repository(repo_root: Path) -> list[PrivacyFinding]:
    denylist_terms = load_denylist(repo_root)
    all_findings: list[PrivacyFinding] = []
    for file_path in _iter_candidate_files(repo_root):
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue  # Skip binary files
        text = raw.decode("utf-8", errors="replace")
        all_findings.extend(scan_text(text, file_path.relative_to(repo_root), denylist_terms))
    return all_findings


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path.cwd().resolve()
    findings = scan_repository(root)
    if not findings:
        print("Privacy check PASSED: 0 findings.")
        return 0
    print(f"Privacy check FAILED: {len(findings)} finding(s):", file=sys.stderr)
    for item in findings:
        print(
            f"  {item.path}:{item.line_number} [{item.rule}] {item.detail}",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
