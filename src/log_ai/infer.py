"""Lightweight CPU-only INT8 ONNX inference engine (zero PyTorch/Transformers dependency).

Designed for short-lived batch CLI execution on resource-constrained VPS hosts
(target <= 350 MB peak RSS, <= 2 CPU threads, fixed mini-batches).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from log_ai import IMMEDIATE_ALERT_CLASSES
from log_ai.features import FieldBudget, WindowFeatures, format_model_input
from log_ai.parser import ParsedAccessRecord


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    raw_top_label: str
    raw_top_confidence: float
    model_text: str


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _resolve_pad_token(tokenizer: Tokenizer) -> tuple[int, str]:
    """Detect backbone-appropriate pad token (`[PAD]` for BERT/MiniLM, `<pad>` for RoBERTa/DeBERTa)."""
    for candidate in ("[PAD]", "<pad>", "<|pad|>"):
        tok_id = tokenizer.token_to_id(candidate)
        if tok_id is not None:
            return int(tok_id), candidate
    return 0, "[PAD]"


class OnnxLogClassifier:
    """CPU-bounded INT8 ONNX Runtime sequence classifier with field-aware tokenization."""

    def __init__(
        self,
        bundle_dir: Path | str,
        *,
        onnx_threads: int = 2,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        meta_path = self.bundle_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}")

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.label_names: list[str] = [str(x) for x in self.metadata["label_names"]]
        self.max_length: int = int(self.metadata.get("max_length", 256))
        self.input_names: list[str] = list(
            self.metadata.get("input_names", ["input_ids", "attention_mask"])
        )

        budget_raw = self.metadata.get("field_budget") or {}
        self.budget = FieldBudget(
            path_chars=int(budget_raw.get("path_chars", 160)),
            query_chars=int(budget_raw.get("query_chars", 180)),
            ua_chars=int(budget_raw.get("ua_chars", 120)),
            path_tokens=int(budget_raw.get("path_tokens", 68)),
            query_tokens=int(budget_raw.get("query_tokens", 72)),
            ua_tokens=int(budget_raw.get("ua_tokens", 56)),
        )

        thr = self.metadata.get("thresholds") or {}
        self.attack_threshold: float = float(thr.get("attack_threshold", 0.50))
        self.immediate_threshold: float = float(thr.get("immediate_threshold", 0.65))
        raw_per_cls = thr.get("per_class_thresholds") or {}
        self.per_class_thresholds: dict[str, float] = {
            str(k): float(v) for k, v in raw_per_cls.items()
        }

        tok_file = self.bundle_dir / str(self.metadata.get("tokenizer_filename", "tokenizer.json"))
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        pad_id, pad_token = _resolve_pad_token(self.tokenizer)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        # Keep an unpadded copy for exact per-field token slicing in format_model_input
        self._slice_tokenizer = Tokenizer.from_file(str(tok_file))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, onnx_threads)
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        onnx_file = self.bundle_dir / str(self.metadata.get("onnx_filename", "model.int8.onnx"))
        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def predict_proba_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Run fixed mini-batch ONNX inference on pre-formatted model input strings."""
        if not texts:
            return np.empty((0, len(self.label_names)), dtype=np.float32)

        all_probs: list[np.ndarray] = []
        for start in range(0, len(texts), max(1, batch_size)):
            batch_texts = texts[start : start + max(1, batch_size)]
            encodings = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)

            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                token_type_ids = np.asarray([e.type_ids for e in encodings], dtype=np.int64)
                feeds["token_type_ids"] = token_type_ids

            logits = self.session.run(["logits"], feeds)[0]
            all_probs.append(_softmax(np.asarray(logits, dtype=np.float32)))

        return np.concatenate(all_probs, axis=0)

    def _threshold_for(self, label: str) -> float:
        if label in self.per_class_thresholds:
            return self.per_class_thresholds[label]
        if label in IMMEDIATE_ALERT_CLASSES:
            return self.immediate_threshold
        return self.attack_threshold

    def _apply_thresholds(self, probs: np.ndarray, texts: list[str]) -> list[Prediction]:
        top_idx = np.argmax(probs, axis=1)
        benign_idx = self.label_names.index("benign")
        results: list[Prediction] = []
        for i in range(len(probs)):
            raw_lbl = self.label_names[int(top_idx[i])]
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
                    model_text=texts[i],
                )
            )
        return results

    def predict_texts(self, texts: list[str], *, batch_size: int = 16) -> list[Prediction]:
        probs = self.predict_proba_texts(texts, batch_size=batch_size)
        return self._apply_thresholds(probs, texts)

    def predict_records(
        self,
        records: list[ParsedAccessRecord],
        windows: list[WindowFeatures],
        *,
        batch_size: int = 16,
    ) -> list[Prediction]:
        """Format records with exact per-field token budgets and score in fixed mini-batches."""
        if len(records) != len(windows):
            raise ValueError("records and windows length mismatch")
        texts = [
            format_model_input(
                rec,
                win,
                budget=self.budget,
                tokenizer=self._slice_tokenizer,
            )
            for rec, win in zip(records, windows, strict=True)
        ]
        return self.predict_texts(texts, batch_size=batch_size)
