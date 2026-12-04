"""Unit tests for the restricted SSH/rsync log puller."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from log_ai.config import PullConfig
from log_ai.puller import PullError, build_rsync_command, pull_logs


def test_build_rsync_command_includes_hardened_ssh_flags_and_filters(tmp_path: Path) -> None:
    cfg = PullConfig(
        ssh_host="web-host.example.com",
        ssh_user="logread",
        ssh_port=2222,
        ssh_key_path=tmp_path / "web_logread",
        remote_log_dir="/var/log/nginx",
        local_cache_dir=tmp_path / "cache",
        files=("access.log", "access.log.1"),
        known_hosts_path=tmp_path / "known_hosts",
    )
    cmd = build_rsync_command(cfg)
    assert cmd[0] == "rsync"
    assert "--inplace" in cmd
    assert "--include=access.log" in cmd
    assert "--include=access.log.1" in cmd
    assert "--exclude=*" in cmd
    assert "logread@web-host.example.com:/var/log/nginx/" in cmd

    ssh_flag_idx = cmd.index("-e") + 1
    ssh_str = cmd[ssh_flag_idx]
    assert "BatchMode=yes" in ssh_str
    assert "IdentitiesOnly=yes" in ssh_str
    assert "-p 2222" in ssh_str
    assert "UserKnownHostsFile=" in ssh_str


def test_build_rsync_command_rejects_path_traversal_filenames() -> None:
    with pytest.raises(ValueError, match="Unsafe log filename"):
        build_rsync_command(PullConfig(files=("../etc/passwd",)))


def test_pull_logs_handles_success_failure_and_timeout(tmp_path: Path) -> None:
    cfg = PullConfig(local_cache_dir=tmp_path / "cache")

    ok_proc = subprocess.CompletedProcess(args=["rsync"], returncode=0, stdout="ok", stderr="")
    with patch("log_ai.puller.subprocess.run", return_value=ok_proc) as mock_run:
        res = pull_logs(cfg)
        assert res.returncode == 0
        assert (tmp_path / "cache").is_dir()
        mock_run.assert_called_once()

    err_proc = subprocess.CompletedProcess(args=["rsync"], returncode=255, stdout="", stderr="Permission denied")
    with patch("log_ai.puller.subprocess.run", return_value=err_proc), pytest.raises(PullError, match="exit 255"):
        pull_logs(cfg)

    with (
        patch("log_ai.puller.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["rsync"], timeout=10)),
        pytest.raises(PullError, match="timed out"),
    ):
        pull_logs(cfg)
