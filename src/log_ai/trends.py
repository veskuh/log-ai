"""Parse daily Markdown digests and generate offline trend visualizations.

Security & privacy invariants:
- Parses the deterministic `YYYY-MM-DD.md` reports produced by `log_ai.reporter`.
- Zero external Python dependencies (stdlib only) and 100% offline HTML output
  enforced via a strict Content-Security-Policy (`default-src 'none'`).
- Untrusted log fields (such as `Sanitized Target`) are escaped in embedded JSON
  and rendered strictly via DOM `.textContent` — never `innerHTML`.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

CANONICAL_CLASSES: tuple[str, ...] = (
    "benign",
    "recon_scanner",
    "secret_cms_probe",
    "protocol_abuse",
    "open_proxy_ssrf",
    "path_traversal_rce",
    "injection_sqli_xss",
    "auth_bruteforce_abuse",
)

_REPORT_FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")
_TITLE_DATE_RE = re.compile(r"^#\s+Nginx Security Digest\s+[—\-–]+\s+(\d{4}-\d{2}-\d{2})\s*$")
_SUMMARY_INT_RE = re.compile(r"^\s*-\s+\*\*(.+?):\*\*\s+([0-9,]+)\s*$")
_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")


@dataclass(frozen=True)
class DailyTopIP:
    ip: str
    hits: int
    top_class: str


@dataclass(frozen=True)
class DailyIncident:
    day: str
    utc_time: str
    ip: str
    label: str
    status: int
    confidence: float
    sanitized_path: str


@dataclass(frozen=True)
class ParsedDailyReport:
    day: str
    total_lines: int
    benign_lines: int
    suspicious_lines: int
    immediate_alerts: int
    parse_errors: int
    counts_by_label: dict[str, int]
    top_attacking_ips: list[DailyTopIP]
    immediate_incidents: list[DailyIncident]


def _split_markdown_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped `|` characters."""
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return []
    inner = stripped[1:-1]
    return [cell.strip() for cell in _UNESCAPED_PIPE_RE.split(inner)]


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) is not None for c in cells)


def _strip_code_cell(cell: str) -> str:
    text = cell.strip()
    if len(text) >= 2 and text.startswith("`") and text.endswith("`"):
        text = text[1:-1]
    return text.replace(r"\|", "|")


def _parse_int(raw: str) -> int:
    return int(raw.replace(",", "").strip())


def parse_daily_report_markdown(
    text: str,
    *,
    fallback_day: str | None = None,
) -> ParsedDailyReport:
    """Parse a deterministic daily Markdown digest produced by `log_ai.reporter`."""
    day: str | None = None
    section: str | None = None

    total_lines: int | None = None
    benign_lines: int | None = None
    suspicious_lines: int | None = None
    immediate_alerts = 0
    parse_errors = 0

    counts_by_label: dict[str, int] = {}
    top_attacking_ips: list[DailyTopIP] = []
    immediate_incidents: list[DailyIncident] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if day is None:
            m_title = _TITLE_DATE_RE.match(line)
            if m_title:
                day = m_title.group(1)
                continue

        if line.startswith("## "):
            heading = line[3:].strip().lower()
            if heading.startswith("summary"):
                section = "summary"
            elif heading.startswith("breakdown by class"):
                section = "classes"
            elif heading.startswith("top source ips"):
                section = "top_ips"
            elif heading.startswith("immediate alerts"):
                section = "incidents"
            else:
                section = None
            continue

        if section == "summary":
            m_sum = _SUMMARY_INT_RE.match(line)
            if not m_sum:
                continue
            key = m_sum.group(1).strip().lower()
            val = _parse_int(m_sum.group(2))
            if "total lines" in key:
                total_lines = val
            elif "benign" in key:
                benign_lines = val
            elif "suspicious" in key:
                suspicious_lines = val
            elif "immediate alerts" in key:
                immediate_alerts = val
            elif "parse errors" in key:
                parse_errors = val
            continue

        if not line.startswith("|"):
            continue
        cells = _split_markdown_row(line)
        if not cells or _is_separator_row(cells):
            continue

        if section == "classes" and len(cells) >= 2:
            if cells[0].lower() == "class":
                continue
            if cells[0].startswith("*("):
                continue
            lbl = _strip_code_cell(cells[0])
            counts_by_label[lbl] = _parse_int(cells[1])
        elif section == "top_ips" and len(cells) >= 3:
            if cells[0].lower() == "source ip":
                continue
            if cells[0].startswith("*("):
                continue
            top_attacking_ips.append(
                DailyTopIP(
                    ip=_strip_code_cell(cells[0]),
                    hits=_parse_int(cells[1]),
                    top_class=_strip_code_cell(cells[2]),
                )
            )
        elif section == "incidents" and len(cells) >= 6:
            if cells[0].lower() == "utc time":
                continue
            effective_day = day or fallback_day or ""
            immediate_incidents.append(
                DailyIncident(
                    day=effective_day,
                    utc_time=cells[0].strip(),
                    ip=_strip_code_cell(cells[1]),
                    label=_strip_code_cell(cells[2]),
                    status=_parse_int(cells[3]),
                    confidence=float(cells[4].strip()),
                    sanitized_path=_strip_code_cell(cells[5]),
                )
            )

    resolved_day = day or fallback_day
    if not resolved_day:
        raise ValueError("Unable to determine report date from Markdown heading or filename.")
    date.fromisoformat(resolved_day)

    if total_lines is None:
        total_lines = sum(counts_by_label.values())
    if benign_lines is None:
        benign_lines = counts_by_label.get("benign", 0)
    if suspicious_lines is None:
        suspicious_lines = max(0, total_lines - benign_lines)

    # Ensure incident day matches resolved_day if title appeared after or fallback used
    normalized_incidents = [
        DailyIncident(
            day=resolved_day,
            utc_time=inc.utc_time,
            ip=inc.ip,
            label=inc.label,
            status=inc.status,
            confidence=inc.confidence,
            sanitized_path=inc.sanitized_path,
        )
        for inc in immediate_incidents
    ]

    return ParsedDailyReport(
        day=resolved_day,
        total_lines=total_lines,
        benign_lines=benign_lines,
        suspicious_lines=suspicious_lines,
        immediate_alerts=immediate_alerts,
        parse_errors=parse_errors,
        counts_by_label=counts_by_label,
        top_attacking_ips=top_attacking_ips,
        immediate_incidents=normalized_incidents,
    )


def load_reports_dir(
    reports_dir: Path,
    *,
    since: str | None = None,
    until: str | None = None,
    days: int | None = None,
) -> list[ParsedDailyReport]:
    """Load and filter `YYYY-MM-DD.md` digest files from `reports_dir` chronologically."""
    if not reports_dir.exists() or not reports_dir.is_dir():
        raise FileNotFoundError(f"Reports directory does not exist: {reports_dir}")

    since_date = date.fromisoformat(since) if since else None
    until_date = date.fromisoformat(until) if until else None
    if since_date and until_date and since_date > until_date:
        raise ValueError(f"--since ({since}) must not be after --until ({until}).")
    if days is not None and days <= 0:
        raise ValueError("--days must be a positive integer.")

    matched_files: list[tuple[date, Path]] = []
    for entry in reports_dir.iterdir():
        if not entry.is_file():
            continue
        m = _REPORT_FILENAME_RE.match(entry.name)
        if not m:
            continue
        file_day = date.fromisoformat(m.group(1))
        if since_date and file_day < since_date:
            continue
        if until_date and file_day > until_date:
            continue
        matched_files.append((file_day, entry))

    matched_files.sort(key=lambda item: item[0])

    if days is not None and matched_files:
        latest_day = matched_files[-1][0]
        cutoff = latest_day - timedelta(days=days - 1)
        matched_files = [(d, p) for d, p in matched_files if d >= cutoff]

    reports: list[ParsedDailyReport] = []
    for file_day, path in matched_files:
        content = path.read_text(encoding="utf-8", errors="replace")
        reports.append(parse_daily_report_markdown(content, fallback_day=file_day.isoformat()))
    return reports


def _compute_missing_days(days_present: list[str]) -> list[str]:
    if len(days_present) < 2:
        return []
    start = date.fromisoformat(days_present[0])
    end = date.fromisoformat(days_present[-1])
    present_set = set(days_present)
    missing: list[str] = []
    cur = start
    while cur <= end:
        iso = cur.isoformat()
        if iso not in present_set:
            missing.append(iso)
        cur += timedelta(days=1)
    return missing


def build_trends_payload(reports: list[ParsedDailyReport]) -> dict[str, Any]:
    """Aggregate parsed daily reports into a structured trends JSON payload."""
    ordered = sorted(reports, key=lambda r: r.day)
    days_present = [r.day for r in ordered]
    missing_days = _compute_missing_days(days_present)

    seen_classes: set[str] = set()
    for rep in ordered:
        seen_classes.update(rep.counts_by_label.keys())
        for inc in rep.immediate_incidents:
            seen_classes.add(inc.label)
    classes: list[str] = [c for c in CANONICAL_CLASSES if c in seen_classes]
    classes.extend(sorted(seen_classes - set(CANONICAL_CLASSES)))

    total_lines = sum(r.total_lines for r in ordered)
    benign_lines = sum(r.benign_lines for r in ordered)
    suspicious_lines = sum(r.suspicious_lines for r in ordered)
    immediate_alerts = sum(r.immediate_alerts for r in ordered)
    parse_errors = sum(r.parse_errors for r in ordered)
    suspicious_rate = round(suspicious_lines / total_lines, 6) if total_lines > 0 else 0.0

    daily_rows: list[dict[str, Any]] = []
    ip_hits: Counter[str] = Counter()
    ip_days: dict[str, set[str]] = defaultdict(set)
    ip_classes: dict[str, Counter[str]] = defaultdict(Counter)
    incidents: list[dict[str, Any]] = []

    for rep in ordered:
        rate = round(rep.suspicious_lines / rep.total_lines, 6) if rep.total_lines > 0 else 0.0
        daily_rows.append(
            {
                "day": rep.day,
                "total_lines": rep.total_lines,
                "benign_lines": rep.benign_lines,
                "suspicious_lines": rep.suspicious_lines,
                "suspicious_rate": rate,
                "immediate_alerts": rep.immediate_alerts,
                "parse_errors": rep.parse_errors,
                "counts_by_label": dict(rep.counts_by_label),
                "top_attacking_ips": [
                    {"ip": t.ip, "hits": t.hits, "top_class": t.top_class}
                    for t in rep.top_attacking_ips
                ],
                "incident_count": len(rep.immediate_incidents),
            }
        )
        for top_ip in rep.top_attacking_ips:
            ip_hits[top_ip.ip] += top_ip.hits
            ip_days[top_ip.ip].add(rep.day)
            ip_classes[top_ip.ip][top_ip.top_class] += top_ip.hits

        for inc in rep.immediate_incidents:
            incidents.append(
                {
                    "day": inc.day,
                    "utc_time": inc.utc_time,
                    "ip": inc.ip,
                    "label": inc.label,
                    "status": inc.status,
                    "confidence": inc.confidence,
                    "sanitized_path": inc.sanitized_path,
                }
            )

    incidents.sort(key=lambda item: (item["day"], item["utc_time"]), reverse=True)

    repeat_ips: list[dict[str, Any]] = []
    for ip, total_hits in sorted(ip_hits.items(), key=lambda kv: (-kv[1], -len(ip_days[kv[0]]), kv[0])):
        sorted_days = sorted(ip_days[ip])
        top_cls = ip_classes[ip].most_common(1)[0][0] if ip_classes[ip] else "-"
        repeat_ips.append(
            {
                "ip": ip,
                "total_hits": total_hits,
                "days_seen": len(sorted_days),
                "first_seen": sorted_days[0],
                "last_seen": sorted_days[-1],
                "top_class": top_cls,
                "classes": dict(ip_classes[ip]),
            }
        )

    calendar_days = 0
    if ordered:
        calendar_days = (
            date.fromisoformat(ordered[-1].day) - date.fromisoformat(ordered[0].day)
        ).days + 1

    return {
        "schema_version": 1,
        "generated_at": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_range": {
            "start": ordered[0].day if ordered else None,
            "end": ordered[-1].day if ordered else None,
            "report_days": len(ordered),
            "calendar_days": calendar_days,
            "missing_days": missing_days,
        },
        "totals": {
            "total_lines": total_lines,
            "benign_lines": benign_lines,
            "suspicious_lines": suspicious_lines,
            "suspicious_rate": suspicious_rate,
            "immediate_alerts": immediate_alerts,
            "parse_errors": parse_errors,
        },
        "classes": classes,
        "daily": daily_rows,
        "repeat_ips": repeat_ips,
        "incidents": incidents,
    }


def render_trends_csv(payload: dict[str, Any]) -> str:
    """Render daily time-series metrics as CSV."""
    classes: list[str] = list(payload.get("classes", []))
    fieldnames = [
        "day",
        "total_lines",
        "benign_lines",
        "suspicious_lines",
        "suspicious_rate",
        "immediate_alerts",
        "parse_errors",
        *classes,
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in payload.get("daily", []):
        out: dict[str, Any] = {
            "day": row["day"],
            "total_lines": row["total_lines"],
            "benign_lines": row["benign_lines"],
            "suspicious_lines": row["suspicious_lines"],
            "suspicious_rate": row["suspicious_rate"],
            "immediate_alerts": row["immediate_alerts"],
            "parse_errors": row["parse_errors"],
        }
        counts = row.get("counts_by_label", {})
        for cls in classes:
            out[cls] = counts.get(cls, 0)
        writer.writerow(out)
    return buf.getvalue()


def _safe_json_for_script_tag(payload: dict[str, Any]) -> str:
    """Serialize JSON safely for embedding inside `<script type="application/json">`."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';">
<title>log-ai — Security Trends Dashboard</title>
<style>
  :root {
    --bg: #0b1020;
    --surface: #12192e;
    --surface-2: #192340;
    --border: #263356;
    --text: #e6ecf8;
    --muted: #8ea0c4;
    --accent: #60a5fa;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.45;
  }
  .wrap { max-width: 1360px; margin: 0 auto; }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 20px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill-group {
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 3px;
    gap: 2px;
  }
  .pill {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }
  .pill:hover { color: var(--text); }
  .pill.active { background: var(--accent); color: #081020; font-weight: 600; }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface);
  }
  .badge.ok { color: var(--ok); border-color: rgba(52, 211, 153, 0.35); }
  .badge.warn { color: var(--warn); border-color: rgba(251, 191, 36, 0.35); }
  .badge.danger { color: var(--danger); border-color: rgba(248, 113, 113, 0.4); }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 26px; font-weight: 700; font-family: var(--font-mono); margin-top: 6px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 18px;
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .panel h2 { margin: 0; font-size: 15px; font-weight: 600; }
  .panel-note { font-size: 12px; color: var(--muted); }
  .two-col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }
  .two-col .panel { margin-bottom: 0; }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .legend-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    font-size: 12px;
    font-family: var(--font-mono);
    cursor: pointer;
  }
  .legend-btn.off { opacity: 0.4; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

  .chart-box { position: relative; width: 100%; overflow-x: auto; }
  svg.chart { display: block; width: 100%; height: auto; }
  .axis-text { fill: #8ea0c4; font-size: 11px; font-family: var(--font-mono); }
  .grid-line { stroke: #243050; stroke-width: 1; }
  .missing-bar { fill: rgba(251, 191, 36, 0.14); stroke: rgba(251, 191, 36, 0.5); stroke-dasharray: 3 2; }

  .filter-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }
  input[type="search"], select {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
  }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    color: var(--muted);
    cursor: pointer;
  }

  .table-wrap { overflow-x: auto; max-height: 440px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th {
    position: sticky;
    top: 0;
    background: var(--surface-2);
    color: var(--muted);
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    z-index: 1;
  }
  td.num, th.num { text-align: right; font-family: var(--font-mono); }
  td.mono { font-family: var(--font-mono); font-size: 12px; }
  td.target { font-family: var(--font-mono); font-size: 12px; word-break: break-all; max-width: 440px; }
  tr:hover td { background: rgba(96, 165, 250, 0.06); }
  .status-pill {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 600;
    background: var(--surface-2);
  }
  .status-pill.hot { background: rgba(248, 113, 113, 0.2); color: var(--danger); }
  .empty { padding: 28px; text-align: center; color: var(--muted); font-size: 14px; }

  #tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 999;
    background: #090e1c;
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 12px;
    font-family: var(--font-mono);
    color: var(--text);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    display: none;
    max-width: 320px;
    white-space: pre-line;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>log-ai Security Trends</h1>
      <div class="subtitle" id="subtitle">Loading...</div>
    </div>
    <div class="controls">
      <span class="badge" id="coverage-badge"></span>
      <div class="pill-group" id="range-pills">
        <button class="pill" data-days="7">7d</button>
        <button class="pill" data-days="14">14d</button>
        <button class="pill" data-days="30">30d</button>
        <button class="pill" data-days="90">90d</button>
        <button class="pill active" data-days="0">All</button>
      </div>
    </div>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <section class="panel">
    <div class="panel-head">
      <h2>Daily Traffic Volume &amp; Suspicious Rate</h2>
      <span class="panel-note">Stacked Benign vs. Suspicious requests + 7-day rolling suspicious %</span>
    </div>
    <div class="legend" id="traffic-legend"></div>
    <div class="chart-box" id="traffic-chart"></div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Attack Class Breakdown Over Time</h2>
      <label class="chk"><input type="checkbox" id="include-benign"> Include benign</label>
    </div>
    <div class="legend" id="class-legend"></div>
    <div class="chart-box" id="class-chart"></div>
  </section>

  <div class="two-col">
    <section class="panel">
      <div class="panel-head">
        <h2>Immediate Alerts Timeline</h2>
        <span class="panel-note">High-severity classes &amp; HTTP 200/500 escalations</span>
      </div>
      <div class="chart-box" id="alerts-chart"></div>
    </section>
    <section class="panel">
      <div class="panel-head">
        <h2>Parse Errors (&lt;UNPARSEABLE&gt;)</h2>
        <span class="panel-note">Malformed / non-HTTP lines per day</span>
      </div>
      <div class="chart-box" id="parse-chart"></div>
    </section>
  </div>

  <section class="panel">
    <div class="panel-head">
      <h2>Persistent / Repeat Attacking IPs</h2>
      <span class="panel-note">Aggregated from daily Top Source IPs tables within selected window</span>
    </div>
    <div class="filter-bar">
      <input type="search" id="ip-search" placeholder="Filter IP or class...">
      <select id="ip-sort">
        <option value="hits">Sort: Total Hits</option>
        <option value="days">Sort: Days Seen</option>
        <option value="recent">Sort: Last Seen</option>
      </select>
      <label class="chk"><input type="checkbox" id="ip-multiday"> Multi-day only (&ge;2 days)</label>
    </div>
    <div class="table-wrap" id="ip-table-wrap"></div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Immediate Alerts Log</h2>
      <span class="panel-note" id="incident-count-note"></span>
    </div>
    <div class="filter-bar">
      <input type="search" id="inc-search" placeholder="Search IP or target...">
      <select id="inc-class"><option value="">All classes</option></select>
      <select id="inc-status"><option value="">All statuses</option></select>
    </div>
    <div class="table-wrap" id="inc-table-wrap"></div>
  </section>
</div>
<div id="tooltip"></div>

<script id="trends-data" type="application/json">__TRENDS_JSON__</script>
<script>
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("trends-data").textContent || "{}");
  const CLASS_COLORS = {
    benign: "#475569",
    recon_scanner: "#38bdf8",
    secret_cms_probe: "#f59e0b",
    protocol_abuse: "#a78bfa",
    open_proxy_ssrf: "#2dd4bf",
    path_traversal_rce: "#f87171",
    injection_sqli_xss: "#fb7185",
    auth_bruteforce_abuse: "#fb923c"
  };
  const FALLBACK_COLORS = ["#60a5fa", "#34d399", "#f472b6", "#facc15", "#c084fc"];

  function colorFor(cls, idx) {
    return CLASS_COLORS[cls] || FALLBACK_COLORS[idx % FALLBACK_COLORS.length];
  }

  function fmtInt(n) { return Number(n || 0).toLocaleString(); }
  function fmtPct(r) { return (Number(r || 0) * 100).toFixed(1) + "%"; }

  function parseIsoDate(s) {
    const p = s.split("-").map(Number);
    return new Date(Date.UTC(p[0], p[1] - 1, p[2]));
  }
  function toIsoDate(d) {
    return d.toISOString().slice(0, 10);
  }
  function addDays(iso, delta) {
    const d = parseIsoDate(iso);
    d.setUTCDate(d.getUTCDate() + delta);
    return toIsoDate(d);
  }

  const state = {
    days: 0,
    hiddenClasses: new Set(),
    includeBenign: false,
    ipSearch: "",
    ipSort: "hits",
    ipMultiday: false,
    incSearch: "",
    incClass: "",
    incStatus: ""
  };

  const tooltip = document.getElementById("tooltip");
  function showTip(evt, text) {
    tooltip.textContent = text;
    tooltip.style.display = "block";
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - pad;
    tooltip.style.left = Math.max(8, x) + "px";
    tooltip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tooltip.style.display = "none"; }

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }
    return node;
  }

  function getFilteredSeries() {
    const daily = DATA.daily || [];
    if (!daily.length) return { calendar: [], reports: [], prevReports: [], missing: [] };
    const lastDay = daily[daily.length - 1].day;
    let startDay = daily[0].day;
    let reports = daily;
    let prevReports = [];

    if (state.days > 0) {
      startDay = addDays(lastDay, -(state.days - 1));
      reports = daily.filter(r => r.day >= startDay && r.day <= lastDay);
      const prevEnd = addDays(startDay, -1);
      const prevStart = addDays(prevEnd, -(state.days - 1));
      prevReports = daily.filter(r => r.day >= prevStart && r.day <= prevEnd);
    }

    const byDay = new Map(reports.map(r => [r.day, r]));
    const calendar = [];
    const missing = [];
    let cur = reports.length ? (state.days > 0 ? startDay : reports[0].day) : startDay;
    while (cur <= lastDay) {
      if (byDay.has(cur)) {
        calendar.push({ day: cur, missing: false, data: byDay.get(cur) });
      } else {
        calendar.push({ day: cur, missing: true, data: null });
        missing.push(cur);
      }
      cur = addDays(cur, 1);
    }
    return { calendar, reports, prevReports, missing };
  }

  function renderHeader(series) {
    const sub = document.getElementById("subtitle");
    const badge = document.getElementById("coverage-badge");
    if (!series.reports.length) {
      sub.textContent = "No daily reports found in this directory.";
      badge.className = "badge warn";
      badge.textContent = "0 reports";
      return;
    }
    const start = series.calendar[0].day;
    const end = series.calendar[series.calendar.length - 1].day;
    sub.textContent = start + " to " + end + " · Generated " + (DATA.generated_at || "");
    if (series.missing.length === 0) {
      badge.className = "badge ok";
      badge.textContent = series.reports.length + "/" + series.calendar.length + " days complete";
    } else {
      badge.className = "badge warn";
      badge.textContent = series.missing.length + " missing day" + (series.missing.length === 1 ? "" : "s");
      badge.title = "Missing: " + series.missing.join(", ");
    }
  }

  function renderKPIs(series) {
    const grid = document.getElementById("kpi-grid");
    grid.replaceChildren();
    const sum = (arr, fn) => arr.reduce((a, b) => a + fn(b), 0);
    const total = sum(series.reports, r => r.total_lines);
    const susp = sum(series.reports, r => r.suspicious_lines);
    const alerts = sum(series.reports, r => r.immediate_alerts);
    const parseErr = sum(series.reports, r => r.parse_errors);
    const rate = total > 0 ? susp / total : 0;
    const avgDay = series.reports.length ? Math.round(total / series.reports.length) : 0;

    let rateDelta = "Across " + series.reports.length + " reported day" + (series.reports.length === 1 ? "" : "s");
    if (series.prevReports.length) {
      const pTot = sum(series.prevReports, r => r.total_lines);
      const pSusp = sum(series.prevReports, r => r.suspicious_lines);
      const pRate = pTot > 0 ? pSusp / pTot : 0;
      const diffPp = (rate - pRate) * 100;
      rateDelta = (diffPp >= 0 ? "+" : "") + diffPp.toFixed(1) + " pp vs prior " + state.days + "d";
    }

    const startDay = series.calendar.length ? series.calendar[0].day : "";
    const endDay = series.calendar.length ? series.calendar[series.calendar.length - 1].day : "";
    const winInc = (DATA.incidents || []).filter(i => i.day >= startDay && i.day <= endDay);
    const hotStatus = winInc.filter(i => i.status === 200 || i.status === 500).length;

    const cards = [
      { label: "Total Requests", val: fmtInt(total), sub: "Avg " + fmtInt(avgDay) + " / day" },
      { label: "Suspicious Traffic", val: fmtInt(susp) + " (" + fmtPct(rate) + ")", sub: rateDelta },
      { label: "Immediate Alerts", val: fmtInt(alerts), sub: fmtInt(hotStatus) + " with HTTP 200/500" },
      { label: "Parse Errors", val: fmtInt(parseErr), sub: "<UNPARSEABLE> records" },
      {
        label: "Report Coverage",
        val: series.reports.length + " / " + series.calendar.length,
        sub: series.missing.length ? "Gaps: " + series.missing.slice(0, 3).join(", ") + (series.missing.length > 3 ? "..." : "") : "No missing days"
      }
    ];
    for (const c of cards) {
      const card = el("div", { class: "kpi" });
      card.append(el("div", { class: "kpi-label" }, c.label));
      card.append(el("div", { class: "kpi-val" }, c.val));
      card.append(el("div", { class: "kpi-sub" }, c.sub));
      grid.append(card);
    }
  }

  function renderTrafficChart(series) {
    const legend = document.getElementById("traffic-legend");
    const box = document.getElementById("traffic-chart");
    legend.replaceChildren();
    box.replaceChildren();

    const items = [
      { name: "Benign", color: "#3b82f6" },
      { name: "Suspicious", color: "#f97316" },
      { name: "7d Rolling Suspicious %", color: "#34d399" }
    ];
    for (const it of items) {
      const b = el("span", { class: "legend-btn" });
      b.style.cursor = "default";
      const sw = el("span", { class: "swatch" });
      sw.style.background = it.color;
      b.append(sw, document.createTextNode(it.name));
      legend.append(b);
    }

    const cal = series.calendar;
    if (!cal.length) {
      box.append(el("div", { class: "empty" }, "No data in selected range."));
      return;
    }

    const W = Math.max(760, cal.length * 16 + 110);
    const H = 260;
    const pad = { l: 56, r: 48, t: 16, b: 34 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const maxVal = Math.max(10, ...cal.map(c => c.missing ? 0 : c.data.total_lines));

    const svg = svgEl("svg", { class: "chart", viewBox: "0 0 " + W + " " + H });
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + plotH - (plotH * i) / 4;
      svg.append(svgEl("line", { class: "grid-line", x1: pad.l, x2: W - pad.r, y1: y, y2: y }));
      const lbl = svgEl("text", { class: "axis-text", x: pad.l - 8, y: y + 4, "text-anchor": "end" });
      lbl.textContent = fmtInt(Math.round((maxVal * i) / 4));
      svg.append(lbl);

      const rLbl = svgEl("text", { class: "axis-text", x: W - pad.r + 8, y: y + 4, "text-anchor": "start" });
      rLbl.textContent = (i * 25) + "%";
      svg.append(rLbl);
    }

    const step = plotW / cal.length;
    const barW = Math.max(3, Math.min(28, step * 0.72));
    const labelEvery = Math.max(1, Math.ceil(cal.length / 10));

    // Compute 7-day rolling suspicious rate over calendar window
    const rollingPts = [];
    for (let i = 0; i < cal.length; i++) {
      let winTot = 0, winSusp = 0;
      for (let j = Math.max(0, i - 6); j <= i; j++) {
        if (!cal[j].missing) {
          winTot += cal[j].data.total_lines;
          winSusp += cal[j].data.suspicious_lines;
        }
      }
      const xCenter = pad.l + i * step + step / 2;
      if (winTot > 0) {
        const rate = winSusp / winTot;
        const y = pad.t + plotH - Math.min(1, rate) * plotH;
        rollingPts.push({ x: xCenter, y, rate, i });
      }
    }

    cal.forEach((entry, idx) => {
      const x = pad.l + idx * step + (step - barW) / 2;
      if (entry.missing) {
        const rect = svgEl("rect", { class: "missing-bar", x, y: pad.t, width: barW, height: plotH });
        rect.addEventListener("mousemove", e => showTip(e, entry.day + "\nMissing report file"));
        rect.addEventListener("mouseleave", hideTip);
        svg.append(rect);
      } else {
        const d = entry.data;
        const benH = (d.benign_lines / maxVal) * plotH;
        const susH = (d.suspicious_lines / maxVal) * plotH;
        const yBen = pad.t + plotH - benH;
        const ySus = yBen - susH;

        const rBen = svgEl("rect", { x, y: yBen, width: barW, height: Math.max(0, benH), fill: "#3b82f6", rx: 1 });
        const rSus = svgEl("rect", { x, y: ySus, width: barW, height: Math.max(0, susH), fill: "#f97316", rx: 1 });
        const tip =
          d.day + "\n" +
          "Total: " + fmtInt(d.total_lines) + "\n" +
          "Benign: " + fmtInt(d.benign_lines) + "\n" +
          "Suspicious: " + fmtInt(d.suspicious_lines) + " (" + fmtPct(d.suspicious_rate) + ")\n" +
          "Alerts: " + fmtInt(d.immediate_alerts);
        for (const r of [rBen, rSus]) {
          r.addEventListener("mousemove", e => showTip(e, tip));
          r.addEventListener("mouseleave", hideTip);
          svg.append(r);
        }
      }

      if (idx % labelEvery === 0 || idx === cal.length - 1) {
        const tx = svgEl("text", {
          class: "axis-text",
          x: pad.l + idx * step + step / 2,
          y: H - 10,
          "text-anchor": "middle"
        });
        tx.textContent = entry.day.slice(5);
        svg.append(tx);
      }
    });

    if (rollingPts.length >= 2) {
      const dPath = rollingPts.map((p, k) => (k === 0 ? "M" : "L") + p.x.toFixed(1) + " " + p.y.toFixed(1)).join(" ");
      svg.append(svgEl("path", { d: dPath, fill: "none", stroke: "#34d399", "stroke-width": 2 }));
    }
    box.append(svg);
  }

  function renderClassChart(series) {
    const legend = document.getElementById("class-legend");
    const box = document.getElementById("class-chart");
    legend.replaceChildren();
    box.replaceChildren();

    const allClasses = (DATA.classes || []).filter(c => state.includeBenign || c !== "benign");
    allClasses.forEach((cls, idx) => {
      const btn = el("button", { class: "legend-btn" + (state.hiddenClasses.has(cls) ? " off" : "") });
      const sw = el("span", { class: "swatch" });
      sw.style.background = colorFor(cls, idx);
      btn.append(sw, document.createTextNode(cls));
      btn.addEventListener("click", () => {
        if (state.hiddenClasses.has(cls)) state.hiddenClasses.delete(cls);
        else state.hiddenClasses.add(cls);
        renderClassChart(series);
      });
      legend.append(btn);
    });

    const activeClasses = allClasses.filter(c => !state.hiddenClasses.has(c));
    const cal = series.calendar;
    if (!cal.length || !activeClasses.length) {
      box.append(el("div", { class: "empty" }, "No class data selected."));
      return;
    }

    const W = Math.max(760, cal.length * 16 + 90);
    const H = 250;
    const pad = { l: 56, r: 20, t: 16, b: 34 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;

    const maxVal = Math.max(
      1,
      ...cal.map(c => c.missing ? 0 : activeClasses.reduce((acc, cls) => acc + (c.data.counts_by_label[cls] || 0), 0))
    );

    const svg = svgEl("svg", { class: "chart", viewBox: "0 0 " + W + " " + H });
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + plotH - (plotH * i) / 4;
      svg.append(svgEl("line", { class: "grid-line", x1: pad.l, x2: W - pad.r, y1: y, y2: y }));
      const lbl = svgEl("text", { class: "axis-text", x: pad.l - 8, y: y + 4, "text-anchor": "end" });
      lbl.textContent = fmtInt(Math.round((maxVal * i) / 4));
      svg.append(lbl);
    }

    const step = plotW / cal.length;
    const barW = Math.max(3, Math.min(28, step * 0.72));
    const labelEvery = Math.max(1, Math.ceil(cal.length / 10));

    cal.forEach((entry, idx) => {
      const x = pad.l + idx * step + (step - barW) / 2;
      if (entry.missing) {
        const rect = svgEl("rect", { class: "missing-bar", x, y: pad.t, width: barW, height: plotH });
        rect.addEventListener("mousemove", e => showTip(e, entry.day + "\nMissing report file"));
        rect.addEventListener("mouseleave", hideTip);
        svg.append(rect);
      } else {
        let curY = pad.t + plotH;
        const lines = [entry.day];
        for (const cls of activeClasses) {
          const val = entry.data.counts_by_label[cls] || 0;
          if (val > 0) lines.push(cls + ": " + fmtInt(val));
        }
        const tip = lines.length > 1 ? lines.join("\n") : entry.day + "\n0 matched events";
        allClasses.forEach((cls, cIdx) => {
          if (state.hiddenClasses.has(cls)) return;
          const val = entry.data.counts_by_label[cls] || 0;
          if (val <= 0) return;
          const h = (val / maxVal) * plotH;
          curY -= h;
          const r = svgEl("rect", { x, y: curY, width: barW, height: Math.max(1, h), fill: colorFor(cls, cIdx) });
          r.addEventListener("mousemove", e => showTip(e, tip));
          r.addEventListener("mouseleave", hideTip);
          svg.append(r);
        });
      }
      if (idx % labelEvery === 0 || idx === cal.length - 1) {
        const tx = svgEl("text", {
          class: "axis-text",
          x: pad.l + idx * step + step / 2,
          y: H - 10,
          "text-anchor": "middle"
        });
        tx.textContent = entry.day.slice(5);
        svg.append(tx);
      }
    });
    box.append(svg);
  }

  function renderSimpleBarChart(containerId, series, valueFn, color, unitLabel) {
    const box = document.getElementById(containerId);
    box.replaceChildren();
    const cal = series.calendar;
    if (!cal.length) {
      box.append(el("div", { class: "empty" }, "No data in selected range."));
      return;
    }
    const W = Math.max(420, cal.length * 14 + 70);
    const H = 190;
    const pad = { l: 44, r: 16, t: 14, b: 30 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const maxVal = Math.max(1, ...cal.map(c => c.missing ? 0 : valueFn(c.data)));

    const svg = svgEl("svg", { class: "chart", viewBox: "0 0 " + W + " " + H });
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + plotH - (plotH * i) / 3;
      svg.append(svgEl("line", { class: "grid-line", x1: pad.l, x2: W - pad.r, y1: y, y2: y }));
      const lbl = svgEl("text", { class: "axis-text", x: pad.l - 6, y: y + 4, "text-anchor": "end" });
      lbl.textContent = fmtInt(Math.round((maxVal * i) / 3));
      svg.append(lbl);
    }

    const step = plotW / cal.length;
    const barW = Math.max(3, Math.min(24, step * 0.7));
    const labelEvery = Math.max(1, Math.ceil(cal.length / 7));

    cal.forEach((entry, idx) => {
      const x = pad.l + idx * step + (step - barW) / 2;
      if (!entry.missing) {
        const val = valueFn(entry.data);
        if (val > 0) {
          const h = (val / maxVal) * plotH;
          const r = svgEl("rect", { x, y: pad.t + plotH - h, width: barW, height: Math.max(2, h), fill: color, rx: 1 });
          r.addEventListener("mousemove", e => showTip(e, entry.day + "\n" + unitLabel + ": " + fmtInt(val)));
          r.addEventListener("mouseleave", hideTip);
          svg.append(r);
        }
      }
      if (idx % labelEvery === 0 || idx === cal.length - 1) {
        const tx = svgEl("text", {
          class: "axis-text",
          x: pad.l + idx * step + step / 2,
          y: H - 8,
          "text-anchor": "middle"
        });
        tx.textContent = entry.day.slice(5);
        svg.append(tx);
      }
    });
    box.append(svg);
  }

  function renderIPTable(series) {
    const wrap = document.getElementById("ip-table-wrap");
    wrap.replaceChildren();

    const byIp = new Map();
    for (const rep of series.reports) {
      for (const item of rep.top_attacking_ips || []) {
        let rec = byIp.get(item.ip);
        if (!rec) {
          rec = { ip: item.ip, total_hits: 0, days: new Set(), classes: new Map(), first: rep.day, last: rep.day };
          byIp.set(item.ip, rec);
        }
        rec.total_hits += item.hits;
        rec.days.add(rep.day);
        rec.classes.set(item.top_class, (rec.classes.get(item.top_class) || 0) + item.hits);
        if (rep.day < rec.first) rec.first = rep.day;
        if (rep.day > rec.last) rec.last = rep.day;
      }
    }

    const q = state.ipSearch.trim().toLowerCase();
    let rows = Array.from(byIp.values()).map(r => {
      let topClass = "-";
      let topHits = -1;
      for (const [c, h] of r.classes.entries()) {
        if (h > topHits) { topHits = h; topClass = c; }
      }
      return {
        ip: r.ip,
        total_hits: r.total_hits,
        days_seen: r.days.size,
        top_class: topClass,
        first_seen: r.first,
        last_seen: r.last
      };
    });

    if (state.ipMultiday) rows = rows.filter(r => r.days_seen >= 2);
    if (q) rows = rows.filter(r => r.ip.toLowerCase().includes(q) || r.top_class.toLowerCase().includes(q));

    rows.sort((a, b) => {
      if (state.ipSort === "days") return b.days_seen - a.days_seen || b.total_hits - a.total_hits;
      if (state.ipSort === "recent") return b.last_seen.localeCompare(a.last_seen) || b.total_hits - a.total_hits;
      return b.total_hits - a.total_hits || b.days_seen - a.days_seen;
    });

    if (!rows.length) {
      wrap.append(el("div", { class: "empty" }, "No matching attacking IPs in this window."));
      return;
    }

    const tbl = el("table");
    const thead = el("thead");
    const hr = el("tr");
    for (const [label, cls] of [
      ["Source IP", ""], ["Total Hits", "num"], ["Days Seen", "num"],
      ["Primary Class", ""], ["First Seen", ""], ["Last Seen", ""]
    ]) {
      hr.append(el("th", { class: cls }, label));
    }
    thead.append(hr);
    tbl.append(thead);

    const tbody = el("tbody");
    for (const r of rows.slice(0, 100)) {
      const tr = el("tr");
      tr.append(
        el("td", { class: "mono" }, r.ip),
        el("td", { class: "num" }, fmtInt(r.total_hits)),
        el("td", { class: "num" }, fmtInt(r.days_seen)),
        el("td", { class: "mono" }, r.top_class),
        el("td", { class: "mono" }, r.first_seen),
        el("td", { class: "mono" }, r.last_seen)
      );
      tbody.append(tr);
    }
    tbl.append(tbody);
    wrap.append(tbl);
  }

  function populateIncidentFilters() {
    const clsSel = document.getElementById("inc-class");
    const stSel = document.getElementById("inc-status");
    const classes = Array.from(new Set((DATA.incidents || []).map(i => i.label))).sort();
    const statuses = Array.from(new Set((DATA.incidents || []).map(i => String(i.status)))).sort();
    for (const c of classes) clsSel.append(el("option", { value: c }, c));
    for (const s of statuses) stSel.append(el("option", { value: s }, "HTTP " + s));
  }

  function renderIncidentTable(series) {
    const wrap = document.getElementById("inc-table-wrap");
    const note = document.getElementById("incident-count-note");
    wrap.replaceChildren();

    const startDay = series.calendar.length ? series.calendar[0].day : "";
    const endDay = series.calendar.length ? series.calendar[series.calendar.length - 1].day : "";
    const q = state.incSearch.trim().toLowerCase();

    let rows = (DATA.incidents || []).filter(i => i.day >= startDay && i.day <= endDay);
    if (state.incClass) rows = rows.filter(i => i.label === state.incClass);
    if (state.incStatus) rows = rows.filter(i => String(i.status) === state.incStatus);
    if (q) {
      rows = rows.filter(
        i => i.ip.toLowerCase().includes(q) ||
             i.sanitized_path.toLowerCase().includes(q) ||
             i.label.toLowerCase().includes(q)
      );
    }

    note.textContent = fmtInt(rows.length) + " incident" + (rows.length === 1 ? "" : "s") + " shown";
    if (!rows.length) {
      wrap.append(el("div", { class: "empty" }, "No immediate alerts matching current filters."));
      return;
    }

    const tbl = el("table");
    const thead = el("thead");
    const hr = el("tr");
    for (const [label, cls] of [
      ["Date", ""], ["UTC", ""], ["Source IP", ""], ["Class", ""],
      ["Status", "num"], ["Conf", "num"], ["Sanitized Target (Untrusted)", ""]
    ]) {
      hr.append(el("th", { class: cls }, label));
    }
    thead.append(hr);
    tbl.append(thead);

    const tbody = el("tbody");
    for (const inc of rows.slice(0, 250)) {
      const tr = el("tr");
      const tdStatus = el("td", { class: "num" });
      const pill = el("span", { class: "status-pill" + (inc.status === 200 || inc.status === 500 ? " hot" : "") }, inc.status);
      tdStatus.append(pill);

      tr.append(
        el("td", { class: "mono" }, inc.day),
        el("td", { class: "mono" }, inc.utc_time),
        el("td", { class: "mono" }, inc.ip),
        el("td", { class: "mono" }, inc.label),
        tdStatus,
        el("td", { class: "num" }, Number(inc.confidence).toFixed(2)),
        el("td", { class: "target" }, inc.sanitized_path)
      );
      tbody.append(tr);
    }
    tbl.append(tbody);
    wrap.append(tbl);
  }

  function renderAll() {
    const series = getFilteredSeries();
    renderHeader(series);
    renderKPIs(series);
    renderTrafficChart(series);
    renderClassChart(series);
    renderSimpleBarChart("alerts-chart", series, d => d.immediate_alerts, "#f87171", "Immediate alerts");
    renderSimpleBarChart("parse-chart", series, d => d.parse_errors, "#fbbf24", "Parse errors");
    renderIPTable(series);
    renderIncidentTable(series);
  }

  document.getElementById("range-pills").addEventListener("click", evt => {
    const btn = evt.target.closest("button[data-days]");
    if (!btn) return;
    state.days = Number(btn.getAttribute("data-days"));
    for (const b of document.querySelectorAll("#range-pills .pill")) b.classList.remove("active");
    btn.classList.add("active");
    renderAll();
  });
  document.getElementById("include-benign").addEventListener("change", evt => {
    state.includeBenign = evt.target.checked;
    renderClassChart(getFilteredSeries());
  });
  document.getElementById("ip-search").addEventListener("input", evt => {
    state.ipSearch = evt.target.value;
    renderIPTable(getFilteredSeries());
  });
  document.getElementById("ip-sort").addEventListener("change", evt => {
    state.ipSort = evt.target.value;
    renderIPTable(getFilteredSeries());
  });
  document.getElementById("ip-multiday").addEventListener("change", evt => {
    state.ipMultiday = evt.target.checked;
    renderIPTable(getFilteredSeries());
  });
  document.getElementById("inc-search").addEventListener("input", evt => {
    state.incSearch = evt.target.value;
    renderIncidentTable(getFilteredSeries());
  });
  document.getElementById("inc-class").addEventListener("change", evt => {
    state.incClass = evt.target.value;
    renderIncidentTable(getFilteredSeries());
  });
  document.getElementById("inc-status").addEventListener("change", evt => {
    state.incStatus = evt.target.value;
    renderIncidentTable(getFilteredSeries());
  });

  populateIncidentFilters();
  renderAll();
})();
</script>
</body>
</html>
"""


def render_trends_html(payload: dict[str, Any]) -> str:
    """Render a 100% offline, XSS-safe interactive HTML trends dashboard."""
    safe_json = _safe_json_for_script_tag(payload)
    return _HTML_TEMPLATE.replace("__TRENDS_JSON__", safe_json)
