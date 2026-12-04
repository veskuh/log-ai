"""Site-specific configuration loader (benign routes, domains, and auth prefixes).

Real hostnames and site-specific paths live in a gitignored `site_profile.yaml`.
Sanitized defaults are provided for tests and example runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SiteProfile:
    site_domains: tuple[str, ...] = ("example.com", "www.example.com")
    static_prefixes: tuple[str, ...] = (
        "/",
        "/blog/",
        "/tags/",
        "/about/",
        "/css/",
        "/images/",
        "/photos/",
        "/videos/",
        "/assets/",
        "/index.xml",
        "/sitemap.xml",
        "/robots.txt",
        "/favicon.ico",
        "/.well-known/acme-challenge/",
    )
    rss_prefixes: tuple[str, ...] = ("/rss/",)
    webdav_prefixes: tuple[str, ...] = ("/webdav/",)
    allowed_methods_by_prefix: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "/rss/": ("GET", "HEAD", "POST", "PUT", "DELETE"),
            "/webdav/": (
                "GET",
                "HEAD",
                "OPTIONS",
                "PROPFIND",
                "PUT",
                "DELETE",
                "MKCOL",
                "MOVE",
                "COPY",
                "LOCK",
                "UNLOCK",
            ),
        }
    )
    auth_prefixes: tuple[str, ...] = ("/rss/", "/webdav/", "/login")
    benign_403_exact_paths: tuple[str, ...] = ("/images/",)

    @property
    def all_benign_prefixes(self) -> tuple[str, ...]:
        return self.static_prefixes + self.rss_prefixes + self.webdav_prefixes

    def is_self_domain(self, host: str) -> bool:
        h = host.lower().strip()
        if ":" in h:
            h = h.split(":", 1)[0]
        return h in {d.lower() for d in self.site_domains}

    def is_rss_path(self, path: str) -> bool:
        return any(path == p.rstrip("/") or path.startswith(p) for p in self.rss_prefixes)

    def is_webdav_path(self, path: str) -> bool:
        return any(path == p.rstrip("/") or path.startswith(p) for p in self.webdav_prefixes)

    def is_auth_path(self, path: str) -> bool:
        return any(path == p.rstrip("/") or path.startswith(p) for p in self.auth_prefixes)

    def is_static_benign_path(self, path: str) -> bool:
        if path == "/":
            return True
        for prefix in self.static_prefixes:
            if prefix == "/":
                continue
            if prefix.endswith("/"):
                if path == prefix.rstrip("/") or path.startswith(prefix):
                    return True
            elif path == prefix:
                return True
        return False

    def is_method_allowed(self, method: str, path: str) -> bool:
        if method in ("GET", "HEAD"):
            return True
        for prefix, methods in self.allowed_methods_by_prefix.items():
            if path == prefix.rstrip("/") or path.startswith(prefix):
                return method in methods
        return False


def load_site_profile(path: Path | str | None = None) -> SiteProfile:
    """Load a SiteProfile from YAML, falling back to sanitized defaults if omitted."""
    if path is None:
        return SiteProfile()
    profile_path = Path(path)
    if not profile_path.is_file():
        raise FileNotFoundError(f"Site profile not found: {profile_path}")

    raw: dict[str, Any] = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    benign = raw.get("benign_prefixes") or {}
    allowed_raw = raw.get("allowed_methods_by_prefix") or {}
    allowed_map = {str(k): tuple(str(m).upper() for m in v) for k, v in allowed_raw.items()}

    return SiteProfile(
        site_domains=tuple(str(d).lower() for d in raw.get("site_domains", ("example.com",))),
        static_prefixes=tuple(str(p) for p in benign.get("static_site", ())),
        rss_prefixes=tuple(str(p) for p in benign.get("rss_api", ())),
        webdav_prefixes=tuple(str(p) for p in benign.get("webdav", ())),
        allowed_methods_by_prefix=allowed_map,
        auth_prefixes=tuple(str(p) for p in raw.get("auth_prefixes", ())),
        benign_403_exact_paths=tuple(
            str(p) for p in raw.get("benign_403_exact_paths", ("/images/",))
        ),
    )
