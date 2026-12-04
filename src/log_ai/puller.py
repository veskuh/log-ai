"""Restricted read-only SSH/rsync log puller (`web-host` -> `inference-vps`).

Security & reliability properties:
- Strictly parameterized `subprocess.run(..., shell=False)` with zero shell interpolation.
- Uses `BatchMode=yes`, `IdentitiesOnly=yes`, explicit key path, and timeout.
- Validates requested filenames against path traversal before passing `--include` filters.
- Uses `--inplace` so normal remote log appends preserve local inode & byte offsets.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from log_ai.config import PullConfig


class PullError(RuntimeError):
    """Raised when SSH/rsync log fetching fails or times out."""


@dataclass(frozen=True)
class PullResult:
    command: list[str]
    local_cache_dir: Path
    returncode: int
    stdout: str
    stderr: str


def _validate_filenames(files: tuple[str, ...]) -> None:
    if not files:
        raise ValueError("pull.files must contain at least one log filename")
    for name in files:
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"Unsafe log filename in pull.files: {name!r}")


def build_rsync_command(cfg: PullConfig) -> list[str]:
    """Construct a safe, non-interactive `rsync` over SSH command list."""
    _validate_filenames(cfg.files)

    ssh_parts = [
        "ssh",
        "-i",
        str(cfg.ssh_key_path),
        "-p",
        str(cfg.ssh_port),
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        f"StrictHostKeyChecking={cfg.strict_host_key_checking}",
        "-o",
        f"ConnectTimeout={min(30, max(5, cfg.timeout_seconds))}",
    ]
    if cfg.known_hosts_path is not None:
        ssh_parts.extend(["-o", f"UserKnownHostsFile={cfg.known_hosts_path}"])

    ssh_cmd = " ".join(shlex.quote(p) for p in ssh_parts)

    remote_dir = cfg.remote_log_dir.rstrip("/") + "/"
    remote_src = f"{cfg.ssh_user}@{cfg.ssh_host}:{remote_dir}"
    local_dst = str(cfg.local_cache_dir).rstrip("/") + "/"

    cmd: list[str] = [
        "rsync",
        "-az",
        "--inplace",
        "--partial",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "-e",
        ssh_cmd,
    ]
    for fname in cfg.files:
        cmd.append(f"--include={fname}")
    cmd.extend(["--exclude=*", remote_src, local_dst])
    return cmd


def pull_logs(cfg: PullConfig) -> PullResult:
    """Execute `rsync` over restricted SSH to mirror remote Nginx logs into `local_cache_dir`."""
    cfg.local_cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_rsync_command(cfg)
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise PullError(f"rsync pull timed out after {cfg.timeout_seconds}s") from exc
    except OSError as exc:
        raise PullError(f"Failed to execute rsync: {exc}") from exc

    if proc.returncode != 0:
        raise PullError(
            f"rsync pull failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    return PullResult(
        command=cmd,
        local_cache_dir=cfg.local_cache_dir,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
