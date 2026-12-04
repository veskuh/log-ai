"""Unit tests for the TF-IDF classical baseline and threshold calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from log_ai.train_baseline import (
    ThresholdConfig,
    calibrate_thresholds,
    predict_with_thresholds,
    train_and_evaluate_baseline,
)


def test_predict_with_thresholds_enforces_higher_bar_for_immediate_classes() -> None:
    classes = ["benign", "recon_scanner", "path_traversal_rce"]
    probs = np.array(
        [
            [0.40, 0.60, 0.00],  # recon >= 0.55 -> recon_scanner
            [0.50, 0.50, 0.00],  # recon < 0.55 -> falls back to benign
            [0.35, 0.00, 0.65],  # rce < 0.75 -> falls back to benign
            [0.15, 0.00, 0.85],  # rce >= 0.75 -> path_traversal_rce
        ]
    )
    preds = predict_with_thresholds(
        probs, classes, ThresholdConfig(attack_threshold=0.55, immediate_threshold=0.75)
    )
    assert list(preds) == ["recon_scanner", "benign", "benign", "path_traversal_rce"]


def test_calibrate_thresholds_sets_independent_per_class_thresholds() -> None:
    classes = ["benign", "recon_scanner", "injection_sqli_xss"]
    # 20 benign rows: 19 clearly benign, 1 borderline recon_scanner at 0.80, 0 sqli FPs
    probs = np.array(
        [[0.95, 0.03, 0.02]] * 19 + [[0.18, 0.80, 0.02]]
    )
    y_true = ["benign"] * 20
    cfg = calibrate_thresholds(probs, y_true, classes, target_benign_fpr=0.01, target_immediate_fpr=0.005)
    # recon_scanner needs >= 0.85 to suppress its benign FP, while injection_sqli_xss respects floor 0.75
    assert cfg.per_class_thresholds["recon_scanner"] >= 0.85
    assert cfg.per_class_thresholds["injection_sqli_xss"] == 0.75


def test_train_and_evaluate_baseline_end_to_end_on_tiny_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "models"
    data_dir.mkdir()

    train_rows = (
        [{"text": f"[WIN reqs=1/60s] METHOD=GET STATUS=200 PATH=/blog/post-{i} QUERY=- UA=Mozilla", "label": "benign"} for i in range(25)]
        + [{"text": f"[WIN reqs=2/60s] METHOD=GET STATUS=404 PATH=/.env.{i} QUERY=- UA=curl", "label": "secret_cms_probe"} for i in range(20)]
        + [{"text": f"[WIN reqs=3/60s] METHOD=GET STATUS=400 PATH=/cgi-bin/.%2e/bin/sh QUERY=x={i} UA=curl", "label": "path_traversal_rce"} for i in range(20)]
    )
    val_rows = train_rows[:30]
    syn_rows = [
        {"text": "[WIN reqs=1/60s] METHOD=GET STATUS=400 PATH=/cgi-bin/.%2e/bin/sh QUERY=- UA=curl", "label": "path_traversal_rce", "family": "syn:rce", "subsuite": "request", "session_id": "", "session_label": "", "timestamp": 1.0},
        {"text": "[WIN reqs=1/60s] METHOD=GET STATUS=400 PATH=/blog/aaa...<TRUNC>.../cgi-bin/.%2e/bin/sh QUERY=- UA=curl", "label": "path_traversal_rce", "family": "pad:rce", "subsuite": "adversarial_padding", "session_id": "", "session_label": "", "timestamp": 2.0},
        {"text": "[WIN reqs=1/60s] METHOD=GET STATUS=200 PATH=/blog/ok QUERY=- UA=Mozilla", "label": "benign", "family": "syn_sess:b", "subsuite": "session", "session_id": "s1", "session_label": "benign", "timestamp": 3.0},
    ]

    pd.DataFrame(train_rows).to_parquet(data_dir / "train.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(data_dir / "val.parquet", index=False)
    pd.DataFrame(val_rows).to_parquet(data_dir / "real_silver_test.parquet", index=False)
    pd.DataFrame(syn_rows).to_parquet(data_dir / "synthetic_robustness_test.parquet", index=False)

    report = train_and_evaluate_baseline(
        data_dir=data_dir,
        output_dir=out_dir,
        max_word_features=500,
        max_char_features=500,
        max_iter=100,
        n_bootstrap=20,
    )
    assert (out_dir / "baseline.joblib").is_file()
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "eval_report.md").is_file()
    assert "real_traffic_silver" in report["suites"]
    assert "synthetic_robustness" in report["suites"]
