"""Unit tests for separated evaluation metrics, CIs, padding, and session/burst metrics."""

from __future__ import annotations

import pandas as pd

from log_ai.evaluate import (
    bootstrap_macro_f1_ci,
    evaluate_adversarial_padding,
    evaluate_classification,
    evaluate_separated_suites,
    evaluate_sessions,
    format_evaluation_markdown,
    wilson_ci,
)


def test_wilson_ci_bounds_and_zero_handling() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(9, 10)
    assert 0.5 < lo < 0.9 < hi <= 1.0
    lo_all, hi_all = wilson_ci(100, 100)
    assert lo_all > 0.95 and hi_all == 1.0


def test_evaluate_classification_support_low_support_flag_and_fpr() -> None:
    y_true = ["benign"] * 50 + ["secret_cms_probe"] * 25 + ["injection_sqli_xss"] * 3
    y_pred = (
        ["benign"] * 48
        + ["recon_scanner", "path_traversal_rce"]  # 2 benign FPs, 1 immediate-alert FP
        + ["secret_cms_probe"] * 25
        + ["injection_sqli_xss"] * 2
        + ["benign"]
    )
    res = evaluate_classification(y_true, y_pred, n_bootstrap=50, seed=1)
    assert res["total"] == 78
    assert res["benign_support"] == 50
    assert res["benign_fpr"] == 0.04
    assert res["immediate_alert_fpr"] == 0.02
    assert "injection_sqli_xss" in res["low_support_classes"]
    assert res["per_class"]["injection_sqli_xss"]["support"] == 3
    assert res["per_class"]["injection_sqli_xss"]["low_support_warning"] is True
    assert res["per_class"]["secret_cms_probe"]["low_support_warning"] is False

    pt, lo, hi = bootstrap_macro_f1_ci(y_true, y_pred, n_bootstrap=50, seed=1)
    assert 0.0 <= lo <= pt <= hi <= 1.0


def test_evaluate_adversarial_padding_reports_per_boundary_family() -> None:
    df = pd.DataFrame(
        [
            {"label": "injection_sqli_xss", "family": "pad:path_prefix_sqli_query"},
            {"label": "injection_sqli_xss", "family": "pad:path_prefix_sqli_query"},
            {"label": "path_traversal_rce", "family": "pad:ua_prefix_shellshock_tail"},
        ]
    )
    y_pred = ["injection_sqli_xss", "recon_scanner", "path_traversal_rce"]
    res = evaluate_adversarial_padding(df, y_pred)
    assert res["total"] == 3
    assert res["exact_recall"] == round(2 / 3, 4)
    assert res["any_attack_recall"] == 1.0
    assert res["by_family"]["pad:path_prefix_sqli_query"]["exact_recall"] == 0.5
    assert res["by_family"]["pad:ua_prefix_shellshock_tail"]["exact_recall"] == 1.0


def test_evaluate_sessions_computes_burst_recall_latency_and_benign_far() -> None:
    df = pd.DataFrame(
        [
            # Session 1: mixed benign + auth burst (detected on 2nd attack req)
            {"session_id": "s1", "session_label": "auth_bruteforce_abuse", "family": "f_auth", "timestamp": 1.0, "label": "benign"},
            {"session_id": "s1", "session_label": "auth_bruteforce_abuse", "family": "f_auth", "timestamp": 2.0, "label": "auth_bruteforce_abuse"},
            {"session_id": "s1", "session_label": "auth_bruteforce_abuse", "family": "f_auth", "timestamp": 3.0, "label": "auth_bruteforce_abuse"},
            # Session 2: benign session with zero false alerts
            {"session_id": "s2", "session_label": "benign", "family": "f_ben", "timestamp": 10.0, "label": "benign"},
            {"session_id": "s2", "session_label": "benign", "family": "f_ben", "timestamp": 11.0, "label": "benign"},
            # Session 3: benign session with one false immediate alert
            {"session_id": "s3", "session_label": "benign", "family": "f_ben", "timestamp": 20.0, "label": "benign"},
            {"session_id": "s3", "session_label": "benign", "family": "f_ben", "timestamp": 21.0, "label": "benign"},
        ]
    )
    y_pred = [
        "benign",
        "benign",
        "auth_bruteforce_abuse",  # 2nd attack request in s1
        "benign",
        "benign",
        "benign",
        "path_traversal_rce",  # false immediate alert in s3
    ]
    res = evaluate_sessions(df, y_pred)
    assert res["attack_sessions"] == 1
    assert res["benign_sessions"] == 2
    assert res["exact_burst_recall"] == 1.0
    assert res["requests_to_first_alert_median"] == 2.0
    assert res["benign_session_far"] == 0.5
    assert res["benign_session_immediate_far"] == 0.5


def test_evaluate_separated_suites_and_markdown_rendering() -> None:
    df_gold = pd.DataFrame([{"label": "benign"}, {"label": "secret_cms_probe"}])
    df_silver = pd.DataFrame([{"label": "benign"}, {"label": "recon_scanner"}])
    df_syn = pd.DataFrame(
        [
            {"label": "injection_sqli_xss", "family": "syn:sqli", "subsuite": "request", "session_id": "", "session_label": "", "timestamp": 1.0},
            {"label": "injection_sqli_xss", "family": "pad:q", "subsuite": "adversarial_padding", "session_id": "", "session_label": "", "timestamp": 2.0},
            {"label": "auth_bruteforce_abuse", "family": "syn_sess:a", "subsuite": "session", "session_id": "s1", "session_label": "auth_bruteforce_abuse", "timestamp": 3.0},
        ]
    )
    report = evaluate_separated_suites(
        model_name="test-model",
        real_gold=(df_gold, ["benign", "secret_cms_probe"]),
        real_silver=(df_silver, ["benign", "recon_scanner"]),
        synthetic_robustness=(df_syn, ["injection_sqli_xss", "injection_sqli_xss", "auth_bruteforce_abuse"]),
        n_bootstrap=30,
    )
    assert set(report["suites"].keys()) == {
        "real_traffic_gold",
        "real_traffic_silver",
        "synthetic_robustness",
    }
    report["runtime_benchmark"] = {
        "onnx_threads": 2,
        "batch_size": 16,
        "load_seconds": 0.06,
        "latency_100_lines_seconds": 0.55,
        "peak_rss_mb": 165.0,
        "fuzz_passed": True,
        "gates": {"rss_under_limit": True, "latency_100_under_limit": True, "fuzz_passed": True},
    }
    md = format_evaluation_markdown(report)
    assert "Real-Traffic Gold Test Set" in md
    assert "Chronological Real-Traffic Silver Set" in md
    assert "Synthetic & Unseen-Family Robustness Suite" in md
    assert "Runtime & Resource Gates" in md
    assert "165.0 MB (PASS)" in md
