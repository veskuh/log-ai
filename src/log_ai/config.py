"""Runtime configuration schema and YAML loader for `log-ai`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from log_ai import IMMEDIATE_ALERT_CLASSES


@dataclass(frozen=True)
class PullConfig:
    ssh_host: str = "web-host.example.com"
    ssh_user: str = "logread"
    ssh_port: int = 22
    ssh_key_path: Path = Path("/opt/hermes/data/log-ai/ssh/web_logread")
    remote_log_dir: str = "/var/log/nginx/"
    local_cache_dir: Path = Path("/opt/hermes/data/log-ai/logs_cache")
    files: tuple[str, ...] = ("access.log", "access.log.1")
    timeout_seconds: int = 60
    strict_host_key_checking: str = "accept-new"
    known_hosts_path: Path | None = None


@dataclass(frozen=True)
class ModelConfig:
    backend: str = "onnx"  # "onnx" | "tfidf"
    bundle_dir: Path = Path("models/current")
    baseline_path: Path = Path("models/baseline/baseline.joblib")
    onnx_threads: int = 2
    batch_size: int = 16
    max_lines_per_run: int = 5000
    checkpoint_every: int = 500


@dataclass(frozen=True)
class StateConfig:
    db_path: Path = Path("state.db")
    window_seconds: float = 60.0
    alert_cooldown_seconds: float = 1800.0


@dataclass(frozen=True)
class ReportingConfig:
    reports_dir: Path = Path("reports")
    immediate_classes: frozenset[str] = field(default_factory=lambda: IMMEDIATE_ALERT_CLASSES)
    escalate_on_statuses: frozenset[int] = field(default_factory=lambda: frozenset({200, 500}))
    static_200_ignore_paths: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"/", "/robots.txt", "/sitemap.xml", "/favicon.ico", "/index.xml"}
        )
    )
    max_path_display_chars: int = 160
    max_ua_display_chars: int = 120
    max_ref_display_chars: int = 120


@dataclass(frozen=True)
class AppConfig:
    pull: PullConfig = field(default_factory=PullConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    state: StateConfig = field(default_factory=StateConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    site_profile_path: Path | None = None


def load_app_config(path: Path | str) -> AppConfig:
    """Load and validate an `AppConfig` from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    pull_raw = raw.get("pull") or {}
    model_raw = raw.get("model") or {}
    state_raw = raw.get("state") or {}
    rep_raw = raw.get("reporting") or {}

    backend = str(model_raw.get("backend", "onnx")).lower().strip()
    if backend not in ("onnx", "tfidf"):
        raise ValueError(f"Unsupported model.backend {backend!r}; expected 'onnx' or 'tfidf'")

    known_hosts = pull_raw.get("known_hosts_path")
    pull_cfg = PullConfig(
        ssh_host=str(pull_raw.get("ssh_host", "web-host.example.com")),
        ssh_user=str(pull_raw.get("ssh_user", "logread")),
        ssh_port=int(pull_raw.get("ssh_port", 22)),
        ssh_key_path=Path(str(pull_raw.get("ssh_key_path", "/opt/hermes/data/log-ai/ssh/web_logread"))),
        remote_log_dir=str(pull_raw.get("remote_log_dir", "/var/log/nginx/")),
        local_cache_dir=Path(str(pull_raw.get("local_cache_dir", "logs_cache"))),
        files=tuple(str(f) for f in pull_raw.get("files", ("access.log", "access.log.1"))),
        timeout_seconds=int(pull_raw.get("timeout_seconds", 60)),
        strict_host_key_checking=str(pull_raw.get("strict_host_key_checking", "accept-new")),
        known_hosts_path=Path(str(known_hosts)) if known_hosts else None,
    )

    model_cfg = ModelConfig(
        backend=backend,
        bundle_dir=Path(str(model_raw.get("bundle_dir", "models/current"))),
        baseline_path=Path(str(model_raw.get("baseline_path", "models/baseline/baseline.joblib"))),
        onnx_threads=max(1, int(model_raw.get("onnx_threads", 2))),
        batch_size=max(1, int(model_raw.get("batch_size", 16))),
        max_lines_per_run=max(1, int(model_raw.get("max_lines_per_run", 5000))),
        checkpoint_every=max(1, int(model_raw.get("checkpoint_every", 500))),
    )

    state_cfg = StateConfig(
        db_path=Path(str(state_raw.get("db_path", "state.db"))),
        window_seconds=float(state_raw.get("window_seconds", 60.0)),
        alert_cooldown_seconds=float(state_raw.get("alert_cooldown_seconds", 1800.0)),
    )

    rep_cfg = ReportingConfig(
        reports_dir=Path(str(rep_raw.get("reports_dir", "reports"))),
        immediate_classes=frozenset(
            str(c) for c in rep_raw.get("immediate_classes", IMMEDIATE_ALERT_CLASSES)
        ),
        escalate_on_statuses=frozenset(
            int(s) for s in rep_raw.get("escalate_on_statuses", (200, 500))
        ),
        static_200_ignore_paths=frozenset(
            str(p)
            for p in rep_raw.get(
                "static_200_ignore_paths",
                ("/", "/robots.txt", "/sitemap.xml", "/favicon.ico", "/index.xml"),
            )
        ),
        max_path_display_chars=int(rep_raw.get("max_path_display_chars", 160)),
        max_ua_display_chars=int(rep_raw.get("max_ua_display_chars", 120)),
        max_ref_display_chars=int(rep_raw.get("max_ref_display_chars", 120)),
    )

    sp_raw = raw.get("site_profile_path")
    return AppConfig(
        pull=pull_cfg,
        model=model_cfg,
        state=state_cfg,
        reporting=rep_cfg,
        site_profile_path=Path(str(sp_raw)) if sp_raw else None,
    )
