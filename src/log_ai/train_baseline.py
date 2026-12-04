"""Classical TF-IDF + Logistic Regression baseline for benchmarking the encoder SLM.

Trains a word + char n-gram TF-IDF classifier on `data/train.parquet`, calibrates
non-benign and immediate-alert probability thresholds on `data/val.parquet` to control
benign FPR, and evaluates strictly separated test suites via `evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from log_ai import IMMEDIATE_ALERT_CLASSES
from log_ai.evaluate import evaluate_separated_suites, format_evaluation_markdown


@dataclass(frozen=True)
class ThresholdConfig:
    attack_threshold: float = 0.50
    immediate_threshold: float = 0.65


def predict_with_thresholds(
    probs: np.ndarray,
    classes: list[str] | np.ndarray,
    thresholds: ThresholdConfig,
) -> np.ndarray:
    """Map class probabilities to predicted labels using calibrated thresholds.

    If the top non-benign class does not exceed its threshold (higher bar for immediate
    alert classes), the prediction falls back to `benign`.
    """
    class_list = [str(c) for c in classes]
    top_idx = np.argmax(probs, axis=1)
    top_prob = probs[np.arange(len(probs)), top_idx]
    preds = np.empty(len(probs), dtype=object)

    for i in range(len(probs)):
        lbl = class_list[int(top_idx[i])]
        p = float(top_prob[i])
        if lbl == "benign":
            preds[i] = "benign"
        elif lbl in IMMEDIATE_ALERT_CLASSES:
            preds[i] = lbl if p >= thresholds.immediate_threshold else "benign"
        else:
            preds[i] = lbl if p >= thresholds.attack_threshold else "benign"
    return preds


def calibrate_thresholds(
    val_probs: np.ndarray,
    val_true: list[str] | np.ndarray,
    classes: list[str] | np.ndarray,
    *,
    target_benign_fpr: float = 0.002,
    target_immediate_fpr: float = 0.0005,
) -> ThresholdConfig:
    """Pick the lowest probability thresholds meeting benign FPR targets on validation data."""
    yt = np.asarray(val_true, dtype=object)
    benign_mask = yt == "benign"
    if not benign_mask.any():
        return ThresholdConfig()

    class_list = [str(c) for c in classes]
    top_idx = np.argmax(val_probs, axis=1)
    top_prob = val_probs[np.arange(len(val_probs)), top_idx]
    top_lbl = np.asarray([class_list[int(i)] for i in top_idx], dtype=object)

    b_top_prob = top_prob[benign_mask]
    b_top_lbl = top_lbl[benign_mask]
    n_benign = len(b_top_prob)

    grid = [round(0.30 + 0.05 * k, 2) for k in range(14)]  # 0.30 .. 0.95

    chosen_attack = 0.95
    for thr in grid:
        fp = int(((b_top_lbl != "benign") & (b_top_prob >= thr)).sum())
        if (fp / n_benign) <= target_benign_fpr:
            chosen_attack = thr
            break

    chosen_imm = 0.95
    is_imm = np.isin(b_top_lbl, list(IMMEDIATE_ALERT_CLASSES))
    for thr in grid:
        if thr < chosen_attack:
            continue
        fp_imm = int((is_imm & (b_top_prob >= thr)).sum())
        if (fp_imm / n_benign) <= target_immediate_fpr:
            chosen_imm = thr
            break

    return ThresholdConfig(attack_threshold=chosen_attack, immediate_threshold=chosen_imm)


def build_baseline_pipeline(
    *,
    max_word_features: int = 30_000,
    max_char_features: int = 50_000,
    max_iter: int = 300,
) -> Pipeline:
    """Create a word + char_wb TF-IDF + class-weighted Logistic Regression pipeline."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_word_features,
                    sublinear_tf=True,
                    lowercase=False,
                    token_pattern=r"(?u)[^\s=]+",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_char_features,
                    sublinear_tf=True,
                    lowercase=False,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=2.0,
        max_iter=max_iter,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("tfidf", features), ("clf", clf)])


def train_and_evaluate_baseline(
    *,
    data_dir: Path,
    output_dir: Path,
    max_word_features: int = 30_000,
    max_char_features: int = 50_000,
    max_iter: int = 300,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Train TF-IDF baseline, calibrate on val, save artifact, and evaluate separated suites."""
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")

    pipe = build_baseline_pipeline(
        max_word_features=max_word_features,
        max_char_features=max_char_features,
        max_iter=max_iter,
    )
    pipe.fit(train_df["text"].astype(str).tolist(), train_df["label"].astype(str).tolist())
    classes = list(pipe.named_steps["clf"].classes_)

    val_probs = pipe.predict_proba(val_df["text"].astype(str).tolist())
    thresholds = calibrate_thresholds(val_probs, val_df["label"].to_numpy(dtype=object), classes)

    def _predict_df(df: pd.DataFrame) -> np.ndarray:
        probs = pipe.predict_proba(df["text"].astype(str).tolist())
        return predict_with_thresholds(probs, classes, thresholds)

    real_gold_arg = None
    gold_path = data_dir / "real_gold_test.parquet"
    if gold_path.is_file():
        gold_df = pd.read_parquet(gold_path)
        real_gold_arg = (gold_df, _predict_df(gold_df))

    real_silver_arg = None
    silver_path = data_dir / "real_silver_test.parquet"
    if silver_path.is_file():
        silver_df = pd.read_parquet(silver_path)
        real_silver_arg = (silver_df, _predict_df(silver_df))

    syn_arg = None
    syn_path = data_dir / "synthetic_robustness_test.parquet"
    if syn_path.is_file():
        syn_df = pd.read_parquet(syn_path)
        syn_arg = (syn_df, _predict_df(syn_df))

    report = evaluate_separated_suites(
        model_name="tfidf-logreg-baseline",
        real_gold=real_gold_arg,
        real_silver=real_silver_arg,
        synthetic_robustness=syn_arg,
        n_bootstrap=n_bootstrap,
    )
    report["thresholds"] = {
        "attack_threshold": thresholds.attack_threshold,
        "immediate_threshold": thresholds.immediate_threshold,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "classes": classes, "thresholds": thresholds}, output_dir / "baseline.joblib")
    (output_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "eval_report.md").write_text(format_evaluation_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate TF-IDF baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/baseline"))
    args = parser.parse_args(argv)

    report = train_and_evaluate_baseline(data_dir=args.data_dir, output_dir=args.output_dir)
    print(format_evaluation_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
