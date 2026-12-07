"""Classical TF-IDF + Logistic Regression baseline for benchmarking the encoder SLM.

Trains a word + char n-gram TF-IDF classifier on `data/train.parquet`, calibrates
non-benign and immediate-alert probability thresholds on `data/val.parquet` to control
benign FPR, and evaluates strictly separated test suites via `evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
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
from log_ai.feedback import load_corrections_dataframe


@dataclass(frozen=True)
class ThresholdConfig:
    attack_threshold: float = 0.50
    immediate_threshold: float = 0.65
    per_class_thresholds: dict[str, float] = field(default_factory=dict)

    def threshold_for(self, label: str) -> float:
        if label in self.per_class_thresholds:
            return float(self.per_class_thresholds[label])
        if label in IMMEDIATE_ALERT_CLASSES:
            return self.immediate_threshold
        return self.attack_threshold


def predict_with_thresholds(
    probs: np.ndarray,
    classes: list[str] | np.ndarray,
    thresholds: ThresholdConfig,
) -> np.ndarray:
    """Map class probabilities to predicted labels using calibrated per-class thresholds.

    If the top non-benign class does not exceed its threshold, the prediction falls back
    to `benign`.
    """
    class_list = [str(c) for c in classes]
    top_idx = np.argmax(probs, axis=1)
    top_prob = probs[np.arange(len(probs)), top_idx]
    preds = np.empty(len(probs), dtype=object)

    for i in range(len(probs)):
        lbl = class_list[int(top_idx[i])]
        if lbl == "benign":
            preds[i] = "benign"
        else:
            preds[i] = lbl if float(top_prob[i]) >= thresholds.threshold_for(lbl) else "benign"
    return preds


def calibrate_thresholds(
    val_probs: np.ndarray,
    val_true: list[str] | np.ndarray,
    classes: list[str] | np.ndarray,
    *,
    target_benign_fpr: float = 0.002,
    target_immediate_fpr: float = 0.0005,
    min_attack_threshold: float = 0.55,
    min_immediate_threshold: float = 0.75,
) -> ThresholdConfig:
    """Pick the lowest per-class probability thresholds meeting benign FPR budgets on val."""
    yt = np.asarray(val_true, dtype=object)
    benign_mask = yt == "benign"
    if not benign_mask.any():
        return ThresholdConfig(
            attack_threshold=min_attack_threshold,
            immediate_threshold=min_immediate_threshold,
        )

    class_list = [str(c) for c in classes]
    top_idx = np.argmax(val_probs, axis=1)
    top_prob = val_probs[np.arange(len(val_probs)), top_idx]
    top_lbl = np.asarray([class_list[int(i)] for i in top_idx], dtype=object)

    b_top_prob = top_prob[benign_mask]
    b_top_lbl = top_lbl[benign_mask]
    n_benign = len(b_top_prob)

    grid = [round(0.35 + 0.05 * k, 2) for k in range(13)]  # 0.35 .. 0.95

    non_benign = [c for c in class_list if c != "benign"]
    imm_classes = [c for c in non_benign if c in IMMEDIATE_ALERT_CLASSES]
    digest_classes = [c for c in non_benign if c not in IMMEDIATE_ALERT_CLASSES]

    imm_cap_each = target_immediate_fpr / max(1, len(imm_classes))
    digest_budget = max(0.0, target_benign_fpr - target_immediate_fpr)
    digest_cap_each = digest_budget / max(1, len(digest_classes))

    per_class: dict[str, float] = {}
    for cls in non_benign:
        is_imm = cls in IMMEDIATE_ALERT_CLASSES
        cls_cap = imm_cap_each if is_imm else digest_cap_each
        floor_thr = min_immediate_threshold if is_imm else min_attack_threshold
        cls_mask = b_top_lbl == cls
        chosen = 0.95
        for thr in grid:
            if thr < floor_thr:
                continue
            fp_cls = int((cls_mask & (b_top_prob >= thr)).sum())
            if (fp_cls / n_benign) <= cls_cap:
                chosen = thr
                break
        per_class[cls] = chosen

    digest_vals = [per_class[c] for c in digest_classes] or [min_attack_threshold]
    imm_vals = [per_class[c] for c in imm_classes] or [min_immediate_threshold]
    return ThresholdConfig(
        attack_threshold=round(float(np.median(digest_vals)), 2),
        immediate_threshold=round(float(np.median(imm_vals)), 2),
        per_class_thresholds=per_class,
    )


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
    corrections_path: Path | None = None,
    corrections_weight: int = 5,
) -> dict[str, Any]:
    """Train TF-IDF baseline, calibrate on val, save artifact, and evaluate separated suites."""
    train_df = pd.read_parquet(data_dir / "train.parquet")
    if corrections_path is not None and corrections_path.is_file():
        corr_df = load_corrections_dataframe(corrections_path, repeat=corrections_weight)
        if len(corr_df) > 0:
            train_df = pd.concat([train_df, corr_df], ignore_index=True)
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
        "per_class_thresholds": thresholds.per_class_thresholds,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipe, "classes": classes, "thresholds": asdict(thresholds)},
        output_dir / "baseline.joblib",
    )
    (output_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "eval_report.md").write_text(format_evaluation_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate TF-IDF baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/baseline"))
    parser.add_argument(
        "--corrections",
        type=Path,
        default=None,
        help="Optional human_corrections.jsonl to merge into training data.",
    )
    parser.add_argument(
        "--corrections-weight",
        type=int,
        default=5,
        help="Upsampling factor for human corrections (default: 5).",
    )
    args = parser.parse_args(argv)

    report = train_and_evaluate_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        corrections_path=args.corrections,
        corrections_weight=args.corrections_weight,
    )
    print(format_evaluation_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
