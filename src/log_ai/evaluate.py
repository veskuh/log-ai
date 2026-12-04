"""Separated evaluation harness with exact support counts, 95% CIs, and burst metrics.

Evaluation invariants (per PLAN.md / AGENTS.md):
- Never pool weak-supervision (silver) or synthetic rows into Real-Traffic Gold.
- Report three strictly separated suites side-by-side:
  1. Real-Traffic Gold Test Set (100% manually reviewed primary accuracy gate)
  2. Chronological Real-Traffic Silver Set (scale / weak-rule agreement monitor)
  3. Synthetic & Unseen-Family Robustness Suite (request, adversarial padding, session/burst)
- Always report exact per-class support (n), 95% Wilson CIs, bootstrap Macro-F1 CIs,
  and explicit low-support warnings (n < 20).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from log_ai import ATTACK_CLASSES, IMMEDIATE_ALERT_CLASSES

LOW_SUPPORT_THRESHOLD = 20
Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _macro_f1_present(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[str, ...],
) -> tuple[float, list[str]]:
    f1s: list[float] = []
    present: list[str] = []
    for lbl in labels:
        true_mask = y_true == lbl
        support = int(true_mask.sum())
        if support == 0:
            continue
        present.append(lbl)
        pred_mask = y_pred == lbl
        tp = int((true_mask & pred_mask).sum())
        fp = int((~true_mask & pred_mask).sum())
        fn = support - tp
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    if not f1s:
        return 0.0, []
    return float(np.mean(f1s)), present


def bootstrap_macro_f1_ci(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    *,
    labels: tuple[str, ...] = ATTACK_CLASSES,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_macro_f1, ci_low, ci_high) via nonparametric bootstrap."""
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    n = len(yt)
    if n == 0:
        return 0.0, 0.0, 0.0

    point, _ = _macro_f1_present(yt, yp, labels)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i], _ = _macro_f1_present(yt[idx], yp[idx], labels)

    low, high = np.percentile(scores, [2.5, 97.5])
    return round(point, 4), round(float(low), 4), round(float(high), 4)


def evaluate_classification(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    *,
    labels: tuple[str, ...] = ATTACK_CLASSES,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-class metrics with support, 95% Wilson CIs, Macro-F1 CI, and benign FPRs."""
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")

    per_class: dict[str, dict[str, Any]] = {}
    low_support_classes: list[str] = []

    for lbl in labels:
        true_mask = yt == lbl
        pred_mask = yp == lbl
        support = int(true_mask.sum())
        pred_count = int(pred_mask.sum())
        tp = int((true_mask & pred_mask).sum())
        fp = pred_count - tp
        fn = support - tp

        precision = (tp / pred_count) if pred_count > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

        low_sup = 0 < support < LOW_SUPPORT_THRESHOLD
        if low_sup:
            low_support_classes.append(lbl)

        per_class[lbl] = {
            "support": support,
            "predicted": pred_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "precision_ci95": list(wilson_ci(tp, pred_count)),
            "recall": round(recall, 4),
            "recall_ci95": list(wilson_ci(tp, support)),
            "f1": round(f1, 4),
            "low_support_warning": low_sup,
        }

    macro_f1, f1_lo, f1_hi = bootstrap_macro_f1_ci(
        yt, yp, labels=labels, n_bootstrap=n_bootstrap, seed=seed
    )

    benign_mask = yt == "benign"
    benign_support = int(benign_mask.sum())
    benign_fp = int((benign_mask & (yp != "benign")).sum())
    benign_imm_fp = int(
        (benign_mask & np.isin(yp, list(IMMEDIATE_ALERT_CLASSES))).sum()
    )

    return {
        "total": len(yt),
        "macro_f1": macro_f1,
        "macro_f1_ci95": [f1_lo, f1_hi],
        "present_classes": [lbl for lbl in labels if per_class[lbl]["support"] > 0],
        "low_support_classes": low_support_classes,
        "benign_support": benign_support,
        "benign_fpr": round(benign_fp / benign_support, 4) if benign_support > 0 else 0.0,
        "benign_fpr_ci95": list(wilson_ci(benign_fp, benign_support)),
        "immediate_alert_fpr": (
            round(benign_imm_fp / benign_support, 4) if benign_support > 0 else 0.0
        ),
        "immediate_alert_fpr_ci95": list(wilson_ci(benign_imm_fp, benign_support)),
        "per_class": per_class,
    }


def evaluate_adversarial_padding(
    df: pd.DataFrame,
    y_pred: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Evaluate detection recall on the adversarial padding sub-suite by boundary family."""
    yp = np.asarray(y_pred, dtype=object)
    if len(df) != len(yp):
        raise ValueError("df and y_pred length mismatch")

    total = len(df)
    if total == 0:
        return {"total": 0, "exact_recall": 0.0, "any_attack_recall": 0.0, "by_family": {}}

    y_true = df["label"].to_numpy(dtype=object)
    exact_hits = int((yp == y_true).sum())
    any_attack_hits = int((yp != "benign").sum())

    by_family: dict[str, dict[str, Any]] = {}
    for fam, grp_idx in df.groupby("family").groups.items():
        idx = np.asarray(list(grp_idx), dtype=int)
        n_fam = len(idx)
        fam_exact = int((yp[idx] == y_true[idx]).sum())
        fam_any = int((yp[idx] != "benign").sum())
        by_family[str(fam)] = {
            "support": n_fam,
            "exact_recall": round(fam_exact / n_fam, 4),
            "exact_recall_ci95": list(wilson_ci(fam_exact, n_fam)),
            "any_attack_recall": round(fam_any / n_fam, 4),
            "any_attack_recall_ci95": list(wilson_ci(fam_any, n_fam)),
        }

    return {
        "total": total,
        "exact_recall": round(exact_hits / total, 4),
        "exact_recall_ci95": list(wilson_ci(exact_hits, total)),
        "any_attack_recall": round(any_attack_hits / total, 4),
        "any_attack_recall_ci95": list(wilson_ci(any_attack_hits, total)),
        "by_family": by_family,
    }


def evaluate_sessions(
    df: pd.DataFrame,
    y_pred: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Evaluate multi-line IP sessions at burst level (recall, reqs-to-first-alert, benign FAR)."""
    yp = np.asarray(y_pred, dtype=object)
    if len(df) != len(yp):
        raise ValueError("df and y_pred length mismatch")

    work = df.reset_index(drop=True).copy()
    work["_pred"] = yp
    work = work[work["session_id"].astype(str) != ""]

    if work.empty:
        return {
            "attack_sessions": 0,
            "benign_sessions": 0,
            "exact_burst_recall": 0.0,
            "any_attack_burst_recall": 0.0,
            "benign_session_far": 0.0,
            "benign_session_immediate_far": 0.0,
            "requests_to_first_alert_median": None,
            "requests_to_first_alert_p95": None,
            "by_family": {},
        }

    attack_total = 0
    attack_exact_detected = 0
    attack_any_detected = 0
    benign_total = 0
    benign_false_alert = 0
    benign_imm_false_alert = 0
    reqs_to_first: list[int] = []
    fam_stats: dict[str, dict[str, int]] = {}

    for _sid, grp in work.groupby("session_id", sort=False):
        grp_sorted = grp.sort_values("timestamp", kind="stable")
        s_label = str(grp_sorted["session_label"].iloc[0])
        fam = str(grp_sorted["family"].iloc[0])
        preds = grp_sorted["_pred"].to_numpy(dtype=object)
        labels = grp_sorted["label"].to_numpy(dtype=object)

        st = fam_stats.setdefault(fam, {"total": 0, "detected_exact": 0, "false_alert": 0})
        st["total"] += 1

        if s_label == "benign":
            benign_total += 1
            if bool((preds != "benign").any()):
                benign_false_alert += 1
                st["false_alert"] += 1
            if bool(np.isin(preds, list(IMMEDIATE_ALERT_CLASSES)).any()):
                benign_imm_false_alert += 1
        else:
            attack_total += 1
            exact_hit = bool((preds == s_label).any())
            any_hit = bool((preds != "benign").any())
            if exact_hit:
                attack_exact_detected += 1
                st["detected_exact"] += 1
            if any_hit:
                attack_any_detected += 1
                # Count 1-based offset from first attack-labeled request in the session
                attack_positions = np.flatnonzero(labels != "benign")
                start_pos = int(attack_positions[0]) if len(attack_positions) > 0 else 0
                sub_preds = preds[start_pos:]
                hit_offsets = np.flatnonzero(sub_preds != "benign")
                if len(hit_offsets) > 0:
                    reqs_to_first.append(int(hit_offsets[0]) + 1)

    by_family = {}
    for fam, st in sorted(fam_stats.items()):
        by_family[fam] = {
            "sessions": st["total"],
            "detected_exact": st["detected_exact"],
            "false_alert_sessions": st["false_alert"],
        }

    return {
        "attack_sessions": attack_total,
        "benign_sessions": benign_total,
        "exact_burst_recall": (
            round(attack_exact_detected / attack_total, 4) if attack_total > 0 else 0.0
        ),
        "exact_burst_recall_ci95": list(wilson_ci(attack_exact_detected, attack_total)),
        "any_attack_burst_recall": (
            round(attack_any_detected / attack_total, 4) if attack_total > 0 else 0.0
        ),
        "any_attack_burst_recall_ci95": list(wilson_ci(attack_any_detected, attack_total)),
        "benign_session_far": (
            round(benign_false_alert / benign_total, 4) if benign_total > 0 else 0.0
        ),
        "benign_session_far_ci95": list(wilson_ci(benign_false_alert, benign_total)),
        "benign_session_immediate_far": (
            round(benign_imm_false_alert / benign_total, 4) if benign_total > 0 else 0.0
        ),
        "benign_session_immediate_far_ci95": list(wilson_ci(benign_imm_false_alert, benign_total)),
        "requests_to_first_alert_median": (
            round(float(np.median(reqs_to_first)), 2) if reqs_to_first else None
        ),
        "requests_to_first_alert_p95": (
            round(float(np.percentile(reqs_to_first, 95)), 2) if reqs_to_first else None
        ),
        "by_family": by_family,
    }


def evaluate_separated_suites(
    *,
    model_name: str,
    real_gold: tuple[pd.DataFrame, np.ndarray | list[str]] | None = None,
    real_silver: tuple[pd.DataFrame, np.ndarray | list[str]] | None = None,
    synthetic_robustness: tuple[pd.DataFrame, np.ndarray | list[str]] | None = None,
    n_bootstrap: int = 300,
) -> dict[str, Any]:
    """Produce a strictly separated multi-suite evaluation report (never pooled)."""
    report: dict[str, Any] = {"model_name": model_name, "suites": {}}

    if real_gold is not None:
        df_g, pred_g = real_gold
        report["suites"]["real_traffic_gold"] = evaluate_classification(
            df_g["label"].to_numpy(dtype=object), pred_g, n_bootstrap=n_bootstrap
        )

    if real_silver is not None:
        df_s, pred_s = real_silver
        report["suites"]["real_traffic_silver"] = evaluate_classification(
            df_s["label"].to_numpy(dtype=object), pred_s, n_bootstrap=n_bootstrap
        )

    if synthetic_robustness is not None:
        df_syn, pred_syn = synthetic_robustness
        yp_syn = np.asarray(pred_syn, dtype=object)
        syn_section: dict[str, Any] = {
            "overall_request_level": evaluate_classification(
                df_syn["label"].to_numpy(dtype=object), yp_syn, n_bootstrap=n_bootstrap
            )
        }
        req_mask = (df_syn["subsuite"] == "request").to_numpy()
        if req_mask.any():
            syn_section["unseen_family_requests"] = evaluate_classification(
                df_syn.loc[req_mask, "label"].to_numpy(dtype=object),
                yp_syn[req_mask],
                n_bootstrap=n_bootstrap,
            )
        pad_mask = (df_syn["subsuite"] == "adversarial_padding").to_numpy()
        if pad_mask.any():
            syn_section["adversarial_padding"] = evaluate_adversarial_padding(
                df_syn.loc[pad_mask].reset_index(drop=True),
                yp_syn[pad_mask],
            )
        sess_mask = (df_syn["subsuite"] == "session").to_numpy()
        if sess_mask.any():
            syn_section["session_request_level"] = evaluate_classification(
                df_syn.loc[sess_mask, "label"].to_numpy(dtype=object),
                yp_syn[sess_mask],
                n_bootstrap=n_bootstrap,
            )
            syn_section["session_burst_level"] = evaluate_sessions(
                df_syn.loc[sess_mask].reset_index(drop=True),
                yp_syn[sess_mask],
            )
        report["suites"]["synthetic_robustness"] = syn_section

    return report


def format_evaluation_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary of separated evaluation suites."""
    lines = [f"# Evaluation Report: {report['model_name']}", ""]
    suites = report.get("suites", {})

    for suite_key, title in (
        ("real_traffic_gold", "1. Real-Traffic Gold Test Set (Primary Gate)"),
        ("real_traffic_silver", "2. Chronological Real-Traffic Silver Set (Agreement Monitor)"),
    ):
        if suite_key not in suites:
            continue
        s = suites[suite_key]
        lines.append(f"## {title}")
        lines.append(
            f"- **Rows:** {s['total']} | **Macro-F1:** {s['macro_f1']:.4f} "
            f"(95% CI {s['macro_f1_ci95']}) | **Benign FPR:** {s['benign_fpr']:.4f} "
            f"(95% CI {s['benign_fpr_ci95']}) | **Immediate-Alert FPR:** "
            f"{s['immediate_alert_fpr']:.4f}"
        )
        if s["low_support_classes"]:
            lines.append(f"- **Low-support classes (n < {LOW_SUPPORT_THRESHOLD}):** {', '.join(s['low_support_classes'])}")
        lines.append("")
        lines.append("| Class | n | Precision (95% CI) | Recall (95% CI) | F1 |")
        lines.append("| :--- | ---: | :--- | :--- | ---: |")
        for lbl, m in s["per_class"].items():
            if m["support"] == 0 and m["predicted"] == 0:
                continue
            warn = " (!)" if m["low_support_warning"] else ""
            lines.append(
                f"| `{lbl}`{warn} | {m['support']} | "
                f"{m['precision']:.4f} {m['precision_ci95']} | "
                f"{m['recall']:.4f} {m['recall_ci95']} | {m['f1']:.4f} |"
            )
        lines.append("")

    if "synthetic_robustness" in suites:
        syn = suites["synthetic_robustness"]
        lines.append("## 3. Synthetic & Unseen-Family Robustness Suite")
        if "unseen_family_requests" in syn:
            u = syn["unseen_family_requests"]
            lines.append(
                f"- **Unseen-Family Requests (n={u['total']}):** "
                f"Macro-F1 {u['macro_f1']:.4f} (95% CI {u['macro_f1_ci95']})"
            )
        if "adversarial_padding" in syn:
            p = syn["adversarial_padding"]
            lines.append(
                f"- **Adversarial Padding (n={p['total']}):** "
                f"Exact Recall {p['exact_recall']:.4f} {p['exact_recall_ci95']} | "
                f"Any-Attack Recall {p['any_attack_recall']:.4f} {p['any_attack_recall_ci95']}"
            )
        if "session_burst_level" in syn:
            b = syn["session_burst_level"]
            lines.append(
                f"- **Session / Burst Level (attack={b['attack_sessions']}, "
                f"benign={b['benign_sessions']}):** "
                f"Exact Burst Recall {b['exact_burst_recall']:.4f} {b['exact_burst_recall_ci95']} | "
                f"Benign Session FAR {b['benign_session_far']:.4f} {b['benign_session_far_ci95']} | "
                f"Reqs-to-first-alert median={b['requests_to_first_alert_median']}"
            )
        lines.append("")

    if "runtime_benchmark" in report:
        rt = report["runtime_benchmark"]
        gates = rt.get("gates", {})
        lines.append("## 4. Runtime & Resource Gates")
        lines.append(
            f"- **CPU Threads:** {rt.get('onnx_threads')} | **Batch Size:** {rt.get('batch_size')} | "
            f"**Load Time:** {rt.get('load_seconds')} s"
        )
        lines.append(
            f"- **100-Line Latency:** {rt.get('latency_100_lines_seconds')} s "
            f"({'PASS' if gates.get('latency_100_under_limit') else 'FAIL'}) | "
            f"**Peak RSS:** {rt.get('peak_rss_mb')} MB "
            f"({'PASS' if gates.get('rss_under_limit') else 'FAIL'}) | "
            f"**Fuzz Stability:** {'PASS' if gates.get('fuzz_passed') else 'FAIL'}"
        )
        lines.append("")

    return "\n".join(lines)
