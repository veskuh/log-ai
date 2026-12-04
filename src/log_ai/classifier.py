"""Decoupled classifier protocol and factory supporting ONNX SLM and TF-IDF backends.

Allows swapping a rebalanced/case-sensitive ONNX bundle or falling back to the
classical TF-IDF baseline via `config.yaml` (`model.backend`) with zero CLI changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from log_ai import IMMEDIATE_ALERT_CLASSES
from log_ai.config import ModelConfig
from log_ai.features import FieldBudget, WindowFeatures, format_model_input
from log_ai.infer import OnnxLogClassifier, Prediction
from log_ai.parser import ParsedAccessRecord


class LogClassifier(Protocol):
    """Minimal inference interface consumed by the CLI and pipeline."""

    @property
    def backend_name(self) -> str: ...

    def predict_records(
        self,
        records: list[ParsedAccessRecord],
        windows: list[WindowFeatures],
        *,
        batch_size: int = 16,
    ) -> list[Prediction]: ...


class TfidfLogClassifier:
    """Adapter wrapping a saved `baseline.joblib` TF-IDF pipeline behind `LogClassifier`."""

    def __init__(self, baseline_path: Path | str) -> None:
        import joblib

        path = Path(baseline_path)
        if not path.is_file():
            raise FileNotFoundError(f"TF-IDF baseline artifact not found: {path}")
        payload = joblib.load(path)
        self.pipeline = payload["pipeline"]
        self.classes: list[str] = [str(c) for c in payload["classes"]]
        raw_thr = payload["thresholds"]
        if isinstance(raw_thr, dict):
            self.attack_threshold = float(raw_thr.get("attack_threshold", 0.50))
            self.immediate_threshold = float(raw_thr.get("immediate_threshold", 0.65))
            self.per_class_thresholds = {
                str(k): float(v) for k, v in (raw_thr.get("per_class_thresholds") or {}).items()
            }
        else:
            self.attack_threshold = float(raw_thr.attack_threshold)
            self.immediate_threshold = float(raw_thr.immediate_threshold)
            self.per_class_thresholds = {
                str(k): float(v) for k, v in (raw_thr.per_class_thresholds or {}).items()
            }
        self.budget = FieldBudget()

    def _threshold_for(self, label: str) -> float:
        if label in self.per_class_thresholds:
            return self.per_class_thresholds[label]
        if label in IMMEDIATE_ALERT_CLASSES:
            return self.immediate_threshold
        return self.attack_threshold

    @property
    def backend_name(self) -> str:
        return "tfidf"

    def predict_records(
        self,
        records: list[ParsedAccessRecord],
        windows: list[WindowFeatures],
        *,
        batch_size: int = 16,
    ) -> list[Prediction]:
        if len(records) != len(windows):
            raise ValueError("records and windows length mismatch")
        if not records:
            return []

        texts = [
            format_model_input(rec, win, budget=self.budget, tokenizer=None)
            for rec, win in zip(records, windows, strict=True)
        ]

        results: list[Prediction] = []
        benign_idx = self.classes.index("benign") if "benign" in self.classes else 0
        step = max(1, batch_size)
        for start in range(0, len(texts), step):
            batch_texts = texts[start : start + step]
            probs = np.asarray(self.pipeline.predict_proba(batch_texts), dtype=np.float32)
            top_idx = np.argmax(probs, axis=1)
            for i in range(len(probs)):
                raw_lbl = self.classes[int(top_idx[i])]
                raw_conf = float(probs[i, int(top_idx[i])])
                if raw_lbl == "benign":
                    final_lbl = "benign"
                    final_conf = raw_conf
                elif raw_conf >= self._threshold_for(raw_lbl):
                    final_lbl = raw_lbl
                    final_conf = raw_conf
                else:
                    final_lbl = "benign"
                    final_conf = float(probs[i, benign_idx])
                results.append(
                    Prediction(
                        label=final_lbl,
                        confidence=round(final_conf, 4),
                        raw_top_label=raw_lbl,
                        raw_top_confidence=round(raw_conf, 4),
                        model_text=batch_texts[i],
                    )
                )
        return results


class _OnnxAdapter:
    """Thin adapter exposing `backend_name` alongside `OnnxLogClassifier`."""

    def __init__(self, inner: OnnxLogClassifier) -> None:
        self._inner = inner

    @property
    def backend_name(self) -> str:
        return "onnx"

    def predict_records(
        self,
        records: list[ParsedAccessRecord],
        windows: list[WindowFeatures],
        *,
        batch_size: int = 16,
    ) -> list[Prediction]:
        return self._inner.predict_records(records, windows, batch_size=batch_size)


def load_classifier(model_cfg: ModelConfig) -> LogClassifier:
    """Instantiate the configured classifier backend (`onnx` or `tfidf`)."""
    if model_cfg.backend == "onnx":
        return _OnnxAdapter(
            OnnxLogClassifier(model_cfg.bundle_dir, onnx_threads=model_cfg.onnx_threads)
        )
    if model_cfg.backend == "tfidf":
        return TfidfLogClassifier(model_cfg.baseline_path)
    raise ValueError(f"Unsupported classifier backend: {model_cfg.backend!r}")
