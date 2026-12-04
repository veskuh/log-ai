"""Unit tests for site profile loading and route/method helpers."""

from pathlib import Path

import pytest

from log_ai.site_profile import SiteProfile, load_site_profile


def test_default_site_profile_uses_example_domain() -> None:
    profile = load_site_profile(None)
    assert isinstance(profile, SiteProfile)
    assert profile.is_self_domain("example.com")
    assert profile.is_self_domain("WWW.EXAMPLE.COM:443")
    assert not profile.is_self_domain("attacker.invalid")


def test_load_example_site_profile_yaml() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    example_path = repo_root / "deploy" / "site_profile.example.yaml"
    profile = load_site_profile(example_path)

    assert profile.is_self_domain("example.com")
    assert profile.is_static_benign_path("/")
    assert profile.is_static_benign_path("/blog/post-1/")
    assert profile.is_static_benign_path("/robots.txt")
    assert not profile.is_static_benign_path("/.env")

    assert profile.is_rss_path("/rss/v1/entries")
    assert profile.is_webdav_path("/webdav/notes.md")
    assert profile.is_auth_path("/webdav/notes.md")
    assert profile.is_auth_path("/login")

    assert profile.is_method_allowed("GET", "/blog/")
    assert not profile.is_method_allowed("POST", "/")
    assert profile.is_method_allowed("PUT", "/rss/v1/entries")
    assert profile.is_method_allowed("PROPFIND", "/webdav/")
    assert not profile.is_method_allowed("PROPFIND", "/")


def test_load_missing_site_profile_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_site_profile(tmp_path / "does_not_exist.yaml")
