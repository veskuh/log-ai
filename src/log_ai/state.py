"""SQLite persistent state for logrotate-safe cursors, IP windows, cooldowns, and daily stats."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self


@dataclass(frozen=True)
class FileCursor:
    file_key: str
    inode: int
    byte_offset: int
    updated_at: float


@dataclass(frozen=True)
class ReadSlice:
    path: Path
    inode: int
    start_offset: int
    update_cursor: bool  # True for the active file, False for draining a rotated .1 file


@dataclass(frozen=True)
class DailySummary:
    day: str
    total_lines: int
    parse_errors: int
    immediate_alerts: int
    counts_by_label: dict[str, int]
    top_attacking_ips: list[tuple[str, int, str]]  # (ip, total_suspicious, top_label)
    immediate_incidents: list[dict[str, Any]]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS file_cursors (
    file_key TEXT PRIMARY KEY,
    inode INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS window_events (
    ip TEXT NOT NULL,
    timestamp REAL NOT NULL,
    status INTEGER NOT NULL,
    is_auth_err INTEGER NOT NULL,
    path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_window_ts ON window_events(timestamp);

CREATE TABLE IF NOT EXISTS alert_cooldowns (
    ip TEXT NOT NULL,
    label TEXT NOT NULL,
    last_alert_ts REAL NOT NULL,
    PRIMARY KEY (ip, label)
);

CREATE TABLE IF NOT EXISTS daily_meta (
    day TEXT PRIMARY KEY,
    total_lines INTEGER NOT NULL DEFAULT 0,
    parse_errors INTEGER NOT NULL DEFAULT 0,
    immediate_alerts INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS daily_stats (
    day TEXT NOT NULL,
    label TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, label)
);

CREATE TABLE IF NOT EXISTS daily_ip_hits (
    day TEXT NOT NULL,
    ip TEXT NOT NULL,
    label TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, ip, label)
);

CREATE TABLE IF NOT EXISTS daily_immediate_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    ts REAL NOT NULL,
    ip TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    status INTEGER NOT NULL,
    sanitized_path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_daily_imm_day ON daily_immediate_log(day);
"""


class StateStore:
    """SQLite WAL-mode state store designed for short-lived batch CLI invocations."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # --- File cursors & logrotate handling ---

    def get_cursor(self, file_key: str) -> FileCursor | None:
        row = self._conn.execute(
            "SELECT file_key, inode, byte_offset, updated_at FROM file_cursors WHERE file_key = ?",
            (file_key,),
        ).fetchone()
        if row is None:
            return None
        return FileCursor(str(row[0]), int(row[1]), int(row[2]), float(row[3]))

    def set_cursor(self, file_key: str, inode: int, byte_offset: int) -> None:
        self._conn.execute(
            """
            INSERT INTO file_cursors (file_key, inode, byte_offset, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(file_key) DO UPDATE SET
                inode = excluded.inode,
                byte_offset = excluded.byte_offset,
                updated_at = excluded.updated_at
            """,
            (file_key, int(inode), int(byte_offset), time.time()),
        )
        self._conn.commit()

    def resolve_read_plan(
        self,
        *,
        file_key: str,
        active_path: Path,
        rotated_path: Path | None = None,
    ) -> list[ReadSlice]:
        """Compute logrotate-safe read slices for an active log file (and optional rotated `.1`)."""
        if not active_path.is_file():
            return []

        active_st = active_path.stat()
        active_inode = int(active_st.st_ino)
        active_size = int(active_st.st_size)
        cursor = self.get_cursor(file_key)

        if cursor is None:
            return [ReadSlice(active_path, active_inode, 0, update_cursor=True)]

        if cursor.inode == active_inode:
            if active_size >= cursor.byte_offset:
                return [ReadSlice(active_path, active_inode, cursor.byte_offset, update_cursor=True)]
            # copytruncate rotation: same inode, smaller file
            return [ReadSlice(active_path, active_inode, 0, update_cursor=True)]

        # Different inode -> standard rename rotation. Drain uncompressed rotated file if inode matches.
        # Note: assumes uncompressed rotated `.1` (logrotate `delaycompress`), since `st_size` on
        # `.gz`/`.xz` files reflects compressed bytes rather than uncompressed byte offsets.
        slices: list[ReadSlice] = []
        if (
            rotated_path is not None
            and rotated_path.is_file()
            and rotated_path.suffix.lower() not in (".gz", ".xz")
        ):
            rot_st = rotated_path.stat()
            if int(rot_st.st_ino) == cursor.inode and int(rot_st.st_size) > cursor.byte_offset:
                slices.append(
                    ReadSlice(rotated_path, int(rot_st.st_ino), cursor.byte_offset, update_cursor=True)
                )
        slices.append(ReadSlice(active_path, active_inode, 0, update_cursor=True))
        return slices

    # --- Rolling IP window persistence ---

    def load_window_events(self, min_timestamp: float) -> list[tuple[str, float, int, int, str]]:
        rows = self._conn.execute(
            "SELECT ip, timestamp, status, is_auth_err, path FROM window_events WHERE timestamp >= ? ORDER BY timestamp ASC",
            (min_timestamp,),
        ).fetchall()
        return [(str(r[0]), float(r[1]), int(r[2]), int(r[3]), str(r[4])) for r in rows]

    def save_window_events(
        self,
        rows: list[tuple[str, float, int, int, str]],
        *,
        prune_before: float,
    ) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM window_events")
            fresh = [r for r in rows if r[1] >= prune_before]
            if fresh:
                self._conn.executemany(
                    "INSERT INTO window_events (ip, timestamp, status, is_auth_err, path) VALUES (?, ?, ?, ?, ?)",
                    fresh,
                )

    # --- Alert cooldowns ---

    def should_alert(
        self,
        *,
        ip: str,
        label: str,
        now_ts: float,
        cooldown_seconds: float,
    ) -> bool:
        row = self._conn.execute(
            "SELECT last_alert_ts FROM alert_cooldowns WHERE ip = ? AND label = ?",
            (ip, label),
        ).fetchone()
        if row is None:
            return True
        return (now_ts - float(row[0])) >= cooldown_seconds

    def record_alert_sent(self, *, ip: str, label: str, now_ts: float) -> None:
        self._conn.execute(
            """
            INSERT INTO alert_cooldowns (ip, label, last_alert_ts)
            VALUES (?, ?, ?)
            ON CONFLICT(ip, label) DO UPDATE SET last_alert_ts = excluded.last_alert_ts
            """,
            (ip, label, now_ts),
        )
        self._conn.commit()

    # --- Daily aggregate stats ---

    def record_daily_batch(
        self,
        *,
        day: str,
        total_lines: int,
        parse_errors: int,
        label_counts: dict[str, int],
        ip_label_counts: dict[tuple[str, str], int],
        immediate_incidents: list[dict[str, Any]],
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO daily_meta (day, total_lines, parse_errors, immediate_alerts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    total_lines = daily_meta.total_lines + excluded.total_lines,
                    parse_errors = daily_meta.parse_errors + excluded.parse_errors,
                    immediate_alerts = daily_meta.immediate_alerts + excluded.immediate_alerts
                """,
                (day, total_lines, parse_errors, len(immediate_incidents)),
            )
            for label, cnt in label_counts.items():
                if cnt <= 0:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO daily_stats (day, label, count)
                    VALUES (?, ?, ?)
                    ON CONFLICT(day, label) DO UPDATE SET count = daily_stats.count + excluded.count
                    """,
                    (day, label, cnt),
                )
            for (ip, label), cnt in ip_label_counts.items():
                if cnt <= 0 or label == "benign":
                    continue
                self._conn.execute(
                    """
                    INSERT INTO daily_ip_hits (day, ip, label, count)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(day, ip, label) DO UPDATE SET count = daily_ip_hits.count + excluded.count
                    """,
                    (day, ip, label, cnt),
                )
            for inc in immediate_incidents:
                self._conn.execute(
                    """
                    INSERT INTO daily_immediate_log (day, ts, ip, label, confidence, status, sanitized_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        day,
                        float(inc["timestamp"]),
                        str(inc["ip"]),
                        str(inc["label"]),
                        float(inc["confidence"]),
                        int(inc["status"]),
                        str(inc["sanitized_path"]),
                    ),
                )

    def get_daily_alert_count(self, day: str) -> int:
        row = self._conn.execute(
            "SELECT immediate_alerts FROM daily_meta WHERE day = ?",
            (day,),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def get_daily_summary(self, day: str, *, top_n_ips: int = 10) -> DailySummary:
        meta = self._conn.execute(
            "SELECT total_lines, parse_errors, immediate_alerts FROM daily_meta WHERE day = ?",
            (day,),
        ).fetchone()
        total_lines, parse_errors, imm_alerts = (
            (int(meta[0]), int(meta[1]), int(meta[2])) if meta is not None else (0, 0, 0)
        )

        stat_rows = self._conn.execute(
            "SELECT label, count FROM daily_stats WHERE day = ? ORDER BY count DESC",
            (day,),
        ).fetchall()
        counts_by_label = {str(r[0]): int(r[1]) for r in stat_rows}

        ip_rows = self._conn.execute(
            """
            SELECT ip, SUM(count) AS total_cnt
            FROM daily_ip_hits
            WHERE day = ?
            GROUP BY ip
            ORDER BY total_cnt DESC
            LIMIT ?
            """,
            (day, top_n_ips),
        ).fetchall()
        top_ips: list[tuple[str, int, str]] = []
        for ip_val, total_cnt in ip_rows:
            top_lbl_row = self._conn.execute(
                """
                SELECT label FROM daily_ip_hits
                WHERE day = ? AND ip = ?
                ORDER BY count DESC LIMIT 1
                """,
                (day, str(ip_val)),
            ).fetchone()
            top_ips.append((str(ip_val), int(total_cnt), str(top_lbl_row[0]) if top_lbl_row else "unknown"))

        inc_rows = self._conn.execute(
            """
            SELECT ts, ip, label, confidence, status, sanitized_path
            FROM daily_immediate_log
            WHERE day = ?
            ORDER BY ts ASC
            """,
            (day,),
        ).fetchall()
        incidents = [
            {
                "timestamp": float(r[0]),
                "ip": str(r[1]),
                "label": str(r[2]),
                "confidence": float(r[3]),
                "status": int(r[4]),
                "sanitized_path": str(r[5]),
            }
            for r in inc_rows
        ]
        return DailySummary(
            day=day,
            total_lines=total_lines,
            parse_errors=parse_errors,
            immediate_alerts=imm_alerts,
            counts_by_label=counts_by_label,
            top_attacking_ips=top_ips,
            immediate_incidents=incidents,
        )
