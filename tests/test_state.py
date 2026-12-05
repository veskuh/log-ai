"""Unit tests for SQLite state, logrotate cursor plans, rolling windows, and cooldowns."""

from __future__ import annotations

from pathlib import Path

from log_ai.state import StateStore


def test_logrotate_rename_and_copytruncate_read_plans(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    active = tmp_path / "access.log"
    rotated = tmp_path / "access.log.1"

    active.write_bytes(b"line1\nline2\n")
    st1 = active.stat()

    with StateStore(db) as store:
        # Initial read -> offset 0
        plan0 = store.resolve_read_plan(file_key="access.log", active_path=active)
        assert len(plan0) == 1
        assert plan0[0].start_offset == 0 and plan0[0].update_cursor is True

        # Save cursor after line1
        store.set_cursor("access.log", st1.st_ino, 6)

        # Normal append -> resume at offset 6
        plan1 = store.resolve_read_plan(file_key="access.log", active_path=active)
        assert len(plan1) == 1
        assert plan1[0].start_offset == 6

        # Simulate standard logrotate rename: access.log -> access.log.1, new access.log created
        active.rename(rotated)
        active.write_bytes(b"new_line1\n")
        plan_rot = store.resolve_read_plan(
            file_key="access.log", active_path=active, rotated_path=rotated
        )
        assert len(plan_rot) == 2
        assert plan_rot[0].path == rotated and plan_rot[0].start_offset == 6 and plan_rot[0].update_cursor
        assert plan_rot[1].path == active and plan_rot[1].start_offset == 0 and plan_rot[1].update_cursor

        # Compressed rotated .gz file is skipped safely (st_size is compressed bytes)
        gz_rot = tmp_path / "access.log.1.gz"
        gz_rot.write_bytes(b"0" * 50)
        plan_gz = store.resolve_read_plan(
            file_key="access.log", active_path=active, rotated_path=gz_rot
        )
        assert len(plan_gz) == 1 and plan_gz[0].path == active

        # Update cursor to new inode at offset 10, then simulate copytruncate (smaller size, same inode)
        new_ino = active.stat().st_ino
        store.set_cursor("access.log", new_ino, 10)
        active.write_bytes(b"hi\n")  # 3 bytes < 10
        plan_trunc = store.resolve_read_plan(file_key="access.log", active_path=active)
        assert len(plan_trunc) == 1
        assert plan_trunc[0].start_offset == 0


def test_alert_cooldown_and_window_persistence_and_daily_summary(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    with StateStore(db) as store:
        # Cooldown behavior
        assert store.should_alert(ip="192.0.2.5", label="path_traversal_rce", now_ts=1000.0, cooldown_seconds=1800.0)
        store.record_alert_sent(ip="192.0.2.5", label="path_traversal_rce", now_ts=1000.0)
        assert not store.should_alert(ip="192.0.2.5", label="path_traversal_rce", now_ts=2000.0, cooldown_seconds=1800.0)
        assert store.should_alert(ip="192.0.2.5", label="path_traversal_rce", now_ts=2801.0, cooldown_seconds=1800.0)
        # Different label for same IP is independent
        assert store.should_alert(ip="192.0.2.5", label="injection_sqli_xss", now_ts=1100.0, cooldown_seconds=1800.0)

        # Window event persistence + pruning
        store.save_window_events(
            [
                ("192.0.2.1", 900.0, 404, 0, "/old"),
                ("192.0.2.2", 990.0, 401, 1, "/login"),
            ],
            prune_before=950.0,
        )
        loaded = store.load_window_events(min_timestamp=950.0)
        assert len(loaded) == 1 and loaded[0][0] == "192.0.2.2"

        # Daily summary aggregation
        store.record_daily_batch(
            day="2026-11-20",
            total_lines=10,
            parse_errors=1,
            label_counts={"benign": 7, "secret_cms_probe": 2, "path_traversal_rce": 1},
            ip_label_counts={("198.51.100.9", "secret_cms_probe"): 2, ("203.0.113.4", "path_traversal_rce"): 1},
            immediate_incidents=[
                {
                    "timestamp": 1000.0,
                    "ip": "203.0.113.4",
                    "label": "path_traversal_rce",
                    "confidence": 0.99,
                    "status": 400,
                    "sanitized_path": "/cgi-bin/.%2e/bin/sh",
                }
            ],
        )
        summary = store.get_daily_summary("2026-11-20")
        assert summary.total_lines == 10
        assert summary.parse_errors == 1
        assert summary.immediate_alerts == 1
        assert summary.counts_by_label["secret_cms_probe"] == 2
        assert summary.top_attacking_ips[0] == ("198.51.100.9", 2, "secret_cms_probe")
        assert len(summary.immediate_incidents) == 1
