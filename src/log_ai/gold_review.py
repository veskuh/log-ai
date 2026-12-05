"""Grouped-template interactive CLI for 100% manual review of Real-Traffic Gold candidates.

Subcommands:
- `status`   — Show reviewed/pending counts, unique pending groups, and gold-vs-silver agreement.
- `review`   — Interactively review pending candidates grouped by identical
               `(method, status, redacted_target, user_agent)` with resumable atomic saves.
- `finalize` — Materialize `real_gold_test.parquet` (refuses if any record remains unreviewed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from log_ai import ATTACK_CLASSES, IMMEDIATE_ALERT_CLASSES
from log_ai.dataset import finalize_gold_dataset

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"

LABEL_DESCRIPTIONS: dict[str, str] = {
    "benign": "Normal site/RSS/WebDAV traffic, search bots, harmless 404s, isolated RSS 401/500",
    "recon_scanner": "Internet scanners (Censys/zgrab/Nikto), 405/413 root probes, 404 dir sweeps",
    "secret_cms_probe": "Secrets & CMS probes (/.env, /.git, /wp-*, .php, /backup, /admin, even on 301)",
    "protocol_abuse": "Binary/non-HTTP garbage (RDP/TLS/SSH/Gh0st, PRI HTTP/2, malformed/unparseable)",
    "open_proxy_ssrf": "CONNECT tunnels, external http:// proxy targets, cloud metadata/gopher/file SSRF",
    "path_traversal_rce": "Path traversal (../, %2e%2e, /etc/passwd), /cgi-bin/ exploits, Shellshock, webshells",
    "injection_sqli_xss": "SQLi (UNION/OR 1=1/SLEEP), XSS (<script>/<svg), SSTI ({{7*7}}), Log4Shell (jndi:)",
    "auth_bruteforce_abuse": "Sustained 401/403 bursts (auth_err >= 5) against login, RSS, or WebDAV",
}


def _use_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _paint(text: str, code: str, *, color: bool) -> str:
    return f"{code}{text}{_RESET}" if color else text


def _color_label(label: str, *, color: bool) -> str:
    if label == "benign":
        return _paint(label, _GREEN, color=color)
    if label in IMMEDIATE_ALERT_CLASSES:
        return _paint(label, _BOLD + _RED, color=color)
    return _paint(label, _YELLOW, color=color)


def _color_status(status: int, *, color: bool) -> str:
    s = str(status)
    if 200 <= status < 300:
        return _paint(s, _GREEN, color=color)
    if 300 <= status < 400:
        return _paint(s, _CYAN, color=color)
    if 400 <= status < 500:
        return _paint(s, _YELLOW, color=color)
    if status >= 500:
        return _paint(s, _BOLD + _RED, color=color)
    return s


def format_label_menu(*, color: bool) -> str:
    lines: list[str] = []
    for i, lbl in enumerate(ATTACK_CLASSES):
        idx_s = _paint(f"[{i}]", _BOLD + _CYAN, color=color)
        lbl_s = _color_label(f"{lbl:<22}", color=color)
        desc_s = _paint(LABEL_DESCRIPTIONS[lbl], _DIM, color=color)
        lines.append(f"  {idx_s} {lbl_s} — {desc_s}")
    return "\n".join(lines)


LABEL_MENU = format_label_menu(color=False)


def load_audit_items(audit_path: Path) -> list[dict[str, Any]]:
    """Load all JSONL records from a gold audit candidate file."""
    items: list[dict[str, Any]] = []
    for raw in audit_path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            items.append(json.loads(raw))
    return items


def save_audit_items_atomic(audit_path: Path, items: list[dict[str, Any]]) -> None:
    """Persist updated audit items atomically so progress is never corrupted."""
    tmp = audit_path.with_suffix(audit_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, audit_path)


def group_pending_indices(items: list[dict[str, Any]]) -> list[tuple[tuple[Any, ...], list[int]]]:
    """Group pending audit item indices by identical sanitized request signature.

    Groups are sorted largest-first so high-volume patterns are cleared fastest.
    """
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        if item.get("review_status") == "reviewed" and item.get("gold_label") is not None:
            continue
        key = (
            str(item.get("method", "")),
            int(item.get("status", 0)),
            str(item.get("redacted_target", "")),
            str(item.get("user_agent", "")),
            str(item.get("silver_label", "")),
        )
        buckets[key].append(idx)
    return sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def compute_audit_status(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Return progress metrics for a gold audit JSONL dataset."""
    total = len(items)
    reviewed = [
        it for it in items if it.get("review_status") == "reviewed" and it.get("gold_label") is not None
    ]
    pending = total - len(reviewed)
    groups = group_pending_indices(items)
    agreements = sum(1 for it in reviewed if it["gold_label"] == it.get("silver_label"))
    return {
        "total": total,
        "reviewed": len(reviewed),
        "pending": pending,
        "pending_groups": len(groups),
        "gold_silver_agreement": round(agreements / len(reviewed), 4) if reviewed else None,
        "reviewed_by_gold_label": dict(Counter(it["gold_label"] for it in reviewed)),
    }


def _parse_label_choice(choice: str, silver_label: str) -> str | None:
    c = choice.strip().lower()
    if c in ("", "a"):
        return silver_label
    if c.isdigit():
        idx = int(c)
        if 0 <= idx < len(ATTACK_CLASSES):
            return ATTACK_CLASSES[idx]
    if c in ATTACK_CLASSES:
        return c
    return None


def interactive_review(
    audit_path: Path,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    color: bool | None = None,
) -> dict[str, Any]:
    """Run resumable grouped-template interactive review over pending Gold candidates."""
    use_color = _use_color() if color is None else color
    menu = format_label_menu(color=use_color)
    items = load_audit_items(audit_path)
    groups = group_pending_indices(items)
    if not groups:
        output_fn("All records are already reviewed! Run `finalize` to build real_gold_test.parquet.")
        return compute_audit_status(items)

    output_fn(f"Loaded {len(items)} records ({len(groups)} pending unique groups).")
    output_fn("Labels:\n" + menu)
    output_fn(
        "Commands: [Enter/a] accept silver | [0-7] assign label | [i] inspect items individually | "
        "[?] show legend | [s] skip | [q] save & quit\n"
    )

    for g_num, (key, indices) in enumerate(groups, start=1):
        method, status, target, ua, silver = key
        win_reqs = [int(items[idx].get("win_reqs", 1)) for idx in indices]
        win_auth = [int(items[idx].get("win_auth_err", 0)) for idx in indices]

        header_line = (
            f"{_paint(f'Group {g_num}/{len(groups)}', _BOLD + _CYAN, color=use_color)} | "
            f"{_paint(f'n={len(indices)}', _BOLD, color=use_color)} | "
            f"HTTP {_paint(method, _BOLD, color=use_color)} {_color_status(status, color=use_color)} | "
            f"silver={_color_label(silver, color=use_color)}"
        )
        auth_range = f"[{min(win_auth)}..{max(win_auth)}]"
        if max(win_auth) >= 5:
            auth_range = _paint(auth_range, _BOLD + _RED, color=use_color)

        output_fn(_paint("=" * 72, _DIM, color=use_color))
        output_fn(header_line)
        output_fn(f"  Target: {_paint(target, _BOLD, color=use_color)}")
        output_fn(f"  UA:     {_paint(ua, _DIM, color=use_color)}")
        output_fn(
            f"  Win60s: reqs=[{min(win_reqs)}..{max(win_reqs)}], auth_err={auth_range}"
        )

        while True:
            ans = input_fn("Choice [Enter=accept / 0-7 / i / ? / s / q]: ").strip().lower()
            if ans in ("?", "h", "help"):
                output_fn("Labels:\n" + menu)
                continue
            if ans == "q":
                save_audit_items_atomic(audit_path, items)
                output_fn("Saved progress.")
                return compute_audit_status(items)
            if ans == "s":
                break
            if ans == "i":
                quit_requested = False
                for sub_i, idx in enumerate(indices, start=1):
                    it = items[idx]
                    output_fn(
                        f"  [{sub_i}/{len(indices)}] {it['audit_id']} day={it.get('day')} "
                        f"win_reqs={it.get('win_reqs')} auth_err={it.get('win_auth_err')} "
                        f"err_rate={it.get('win_err_rate')} silver={it.get('silver_label')}"
                    )
                    while True:
                        sub_ans = input_fn("    Label [Enter=accept / 0-7 / s / q]: ").strip().lower()
                        if sub_ans == "q":
                            quit_requested = True
                            break
                        if sub_ans == "s":
                            break
                        lbl = _parse_label_choice(sub_ans, str(it.get("silver_label", "benign")))
                        if lbl is not None:
                            it["gold_label"] = lbl
                            it["review_status"] = "reviewed"
                            save_audit_items_atomic(audit_path, items)
                            break
                        output_fn("    Invalid choice; enter 0-7, a, s, or q.")
                    if quit_requested:
                        save_audit_items_atomic(audit_path, items)
                        output_fn("Saved progress.")
                        return compute_audit_status(items)
                break

            lbl = _parse_label_choice(ans, silver)
            if lbl is not None:
                for idx in indices:
                    items[idx]["gold_label"] = lbl
                    items[idx]["review_status"] = "reviewed"
                save_audit_items_atomic(audit_path, items)
                break
            output_fn("Invalid choice; enter 0-7, a, i, s, or q.")

    save_audit_items_atomic(audit_path, items)
    return compute_audit_status(items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="log-ai-gold-review",
        description="Grouped-template manual review helper for Real-Traffic Gold Test Set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="Show review progress and pending group count.")
    p_st.add_argument("--audit", type=Path, default=Path("data/gold_audit_candidates.jsonl"))

    p_rev = sub.add_parser("review", help="Interactively review pending groups.")
    p_rev.add_argument("--audit", type=Path, default=Path("data/gold_audit_candidates.jsonl"))

    p_fin = sub.add_parser("finalize", help="Finalize 100%-reviewed audit JSONL to Parquet.")
    p_fin.add_argument("--audit", type=Path, default=Path("data/gold_audit_candidates.jsonl"))
    p_fin.add_argument("--output", type=Path, default=Path("data/real_gold_test.parquet"))

    args = parser.parse_args(argv)
    if args.command == "status":
        st = compute_audit_status(load_audit_items(args.audit))
        print(json.dumps(st, indent=2))
        return 0
    if args.command == "review":
        st = interactive_review(args.audit)
        print(json.dumps(st, indent=2))
        return 0
    if args.command == "finalize":
        n = finalize_gold_dataset(args.audit, args.output)
        print(f"Finalized Real-Traffic Gold Test Set: {n} manually reviewed records -> {args.output}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
