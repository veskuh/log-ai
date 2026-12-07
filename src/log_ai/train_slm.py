"""Encoder SLM fine-tuning pipeline with token-exact field-aware input budgeting.

Key design points:
- Re-formats each Parquet row using the target model's exact HuggingFace fast tokenizer
  so PATH, QUERY, and UA stay within independent per-field token budgets (<= 256 total).
- Uses dampened inverse-frequency class weights so rare high-severity classes
  (`injection_sqli_xss`, `auth_bruteforce_abuse`) receive strong training signal.
- Calibrates non-benign and immediate-alert probability thresholds on `val.parquet`
  and evaluates separated suites via `evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from log_ai import ATTACK_CLASSES
from log_ai.evaluate import evaluate_separated_suites, format_evaluation_markdown
from log_ai.features import FieldBudget, TokenizerLike, WindowFeatures, format_model_input
from log_ai.feedback import load_corrections_dataframe
from log_ai.parser import ParsedAccessRecord
from log_ai.train_baseline import (
    ThresholdConfig,
    calibrate_thresholds,
    predict_with_thresholds,
)


@dataclass(frozen=True)
class SLMTrainConfig:
    data_dir: Path
    output_dir: Path
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_length: int = 256
    batch_size: int = 32
    eval_batch_size: int = 64
    epochs: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_train_samples: int | None = 30_000
    synthetic_upsample: int = 3
    corrections_path: Path | None = None
    corrections_weight: int = 5
    seed: int = 42
    device: str = "auto"
    n_bootstrap: int = 200


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _safe_int(val: Any, default: int) -> int:
    return default if val is None or pd.isna(val) else int(val)


def _safe_float(val: Any, default: float) -> float:
    return default if val is None or pd.isna(val) else float(val)


def _safe_str(val: Any, default: str) -> str:
    return default if val is None or pd.isna(val) else str(val)


def _safe_bool(val: Any, default: bool) -> bool:
    return default if val is None or pd.isna(val) else bool(val)


def row_to_model_text(
    row: dict[str, Any],
    *,
    budget: FieldBudget,
    fast_tokenizer: TokenizerLike | None,
) -> str:
    """Re-format a dataset row with exact per-field token budgeting when raw columns exist."""
    if (
        pd.isna(row.get("path"))
        or pd.isna(row.get("method"))
        or pd.isna(row.get("status"))
    ):
        return str(row["text"])

    path_str = str(row["path"])
    rec = ParsedAccessRecord(
        ip="-",
        remote_user="-",
        timestamp=None,
        raw_timestamp="",
        method=str(row["method"]),
        raw_target=path_str,
        path=path_str,
        query=_safe_str(row.get("query"), ""),
        proto=_safe_str(row.get("proto"), ""),
        status=_safe_int(row.get("status"), 0),
        bytes_sent=_safe_int(row.get("bytes_sent"), 0),
        referrer="-",
        referrer_type=_safe_str(row.get("referrer_type"), "none") or "none",
        user_agent=_safe_str(row.get("user_agent"), "-") or "-",
        raw_request="",
        parse_error=_safe_bool(row.get("parse_error"), False),
        is_malformed_request=False,
        line_truncated=_safe_bool(row.get("line_truncated"), False),
    )
    win = WindowFeatures(
        reqs=_safe_int(row.get("win_reqs"), 1),
        err_rate=_safe_float(row.get("win_err_rate"), 0.0),
        auth_err=_safe_int(row.get("win_auth_err"), 0),
        uniq_paths=_safe_int(row.get("win_uniq_paths"), 1),
    )
    return format_model_input(rec, win, budget=budget, tokenizer=fast_tokenizer)


def format_dataframe_texts(
    df: pd.DataFrame,
    *,
    budget: FieldBudget,
    fast_tokenizer: TokenizerLike | None,
) -> list[str]:
    """Format all rows in a DataFrame using token-exact per-field budgets."""
    records = df.to_dict(orient="records")
    return [
        row_to_model_text(r, budget=budget, fast_tokenizer=fast_tokenizer)
        for r in records
    ]


def stratified_cap_train_df(
    df: pd.DataFrame,
    *,
    max_samples: int | None,
    synthetic_upsample: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Cap large majority classes while keeping 100% of rare classes and upsampling train synthetics."""
    has_source = "source" in df.columns
    is_syn = (df["source"] == "synthetic_train") if has_source else pd.Series(False, index=df.index)

    if synthetic_upsample > 1 and is_syn.any():
        syn_rows = df[is_syn]
        extra = pd.concat([syn_rows] * (synthetic_upsample - 1), ignore_index=True)
        df = pd.concat([df, extra], ignore_index=True)
        is_syn = df["source"] == "synthetic_train"

    if max_samples is None or len(df) <= max_samples:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    keep_all_labels = {"injection_sqli_xss", "auth_bruteforce_abuse", "open_proxy_ssrf", "path_traversal_rce"}
    must_keep_mask = is_syn | df["label"].isin(keep_all_labels)
    must_keep = df[must_keep_mask]
    rest = df[~must_keep_mask]

    remaining = max(0, max_samples - len(must_keep))
    if remaining == 0 or rest.empty:
        return must_keep.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Sample proportionally across remaining majority classes
    parts = [must_keep]
    counts = rest["label"].value_counts()
    total_rest = int(counts.sum())
    for lbl, cnt in counts.items():
        quota = max(1, int(remaining * (cnt / total_rest)))
        sub = rest[rest["label"] == lbl]
        parts.append(sub.sample(n=min(quota, len(sub)), random_state=seed))

    combined = pd.concat(parts, ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_class_weights(
    label_ids: list[int],
    num_classes: int,
    *,
    power: float = 0.5,
    min_weight: float = 0.5,
    max_weight: float = 8.0,
) -> torch.Tensor:
    """Compute dampened inverse-frequency class weights."""
    counts = np.bincount(label_ids, minlength=num_classes).astype(np.float64)
    total = float(max(1, len(label_ids)))
    weights = np.ones(num_classes, dtype=np.float32)
    for idx in range(num_classes):
        if counts[idx] > 0:
            raw = (total / (num_classes * counts[idx])) ** power
            weights[idx] = float(np.clip(raw, min_weight, max_weight))
        else:
            weights[idx] = 1.0
    return torch.tensor(weights, dtype=torch.float32)


class _DynamicTextDataset(Dataset[tuple[str, int | None]]):
    def __init__(self, texts: list[str], labels: list[int] | None) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int | None]:
        return self.texts[idx], (self.labels[idx] if self.labels is not None else None)


def _make_collate_fn(tokenizer: Any, max_length: int):
    def _collate(batch: list[tuple[str, int | None]]) -> dict[str, torch.Tensor]:
        texts = [item[0] for item in batch]
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        out: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "token_type_ids" in enc:
            out["token_type_ids"] = enc["token_type_ids"]
        if batch[0][1] is not None:
            out["labels"] = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
        return out

    return _collate


@torch.no_grad()
def predict_proba_pytorch(
    model: nn.Module,
    texts: list[str],
    tokenizer: Any,
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run length-sorted dynamic-padded batched inference with a PyTorch HF classifier."""
    if not texts:
        return np.empty((0, len(ATTACK_CLASSES)), dtype=np.float32)

    model.eval()
    # Sort by length so each eval batch has minimal padding, then restore original order
    order = np.argsort([len(t) for t in texts], kind="stable")
    sorted_texts = [texts[int(i)] for i in order]

    ds = _DynamicTextDataset(sorted_texts, None)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate_fn(tokenizer, max_length),
    )
    chunks: list[np.ndarray] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        chunks.append(probs)
    sorted_probs = np.concatenate(chunks, axis=0)

    restored = np.empty_like(sorted_probs)
    restored[order] = sorted_probs
    return restored


def train_slm_model(
    config: SLMTrainConfig,
    *,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Fine-tune an encoder SLM, calibrate thresholds on val, save HF checkpoint, and evaluate."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = select_device(config.device)

    label2id = {lbl: idx for idx, lbl in enumerate(ATTACK_CLASSES)}
    id2label = {idx: lbl for idx, lbl in enumerate(ATTACK_CLASSES)}

    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(config.model_name)
    fast_tok: TokenizerLike | None = getattr(tok, "backend_tokenizer", None)
    budget = FieldBudget()

    mdl = (
        model
        if model is not None
        else AutoModelForSequenceClassification.from_pretrained(
            config.model_name,
            num_labels=len(ATTACK_CLASSES),
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
    )
    mdl.to(device)

    train_df_full = pd.read_parquet(config.data_dir / "train.parquet")
    train_df = stratified_cap_train_df(
        train_df_full,
        max_samples=config.max_train_samples,
        synthetic_upsample=config.synthetic_upsample,
        seed=config.seed,
    )
    if config.corrections_path is not None and config.corrections_path.is_file():
        corr_df = load_corrections_dataframe(
            config.corrections_path, repeat=config.corrections_weight
        )
        if len(corr_df) > 0:
            train_df = pd.concat([train_df, corr_df], ignore_index=True)
    val_df = pd.read_parquet(config.data_dir / "val.parquet")

    train_texts = format_dataframe_texts(train_df, budget=budget, fast_tokenizer=fast_tok)
    train_labels = [label2id[str(lbl)] for lbl in train_df["label"].tolist()]
    val_texts = format_dataframe_texts(val_df, budget=budget, fast_tokenizer=fast_tok)

    train_ds = _DynamicTextDataset(train_texts, train_labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=_make_collate_fn(tok, config.max_length),
    )

    class_weights = compute_class_weights(train_labels, len(ATTACK_CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        mdl.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = math.ceil(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(
        f"[train_slm] device={device} train_rows={len(train_df)} val_rows={len(val_df)} "
        f"epochs={config.epochs} steps/epoch={len(train_loader)}",
        flush=True,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        mdl.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            labels_t = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = mdl(**inputs).logits
            loss = loss_fn(logits, labels_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            steps += 1
        avg_loss = running_loss / max(1, steps)
        history.append({"epoch": float(epoch), "train_loss": round(avg_loss, 4)})
        print(f"[train_slm] epoch {epoch}/{config.epochs} train_loss={avg_loss:.4f}", flush=True)

    # Calibrate probability thresholds on validation split
    print("[train_slm] calibrating thresholds on val split...", flush=True)
    val_probs = predict_proba_pytorch(
        mdl,
        val_texts,
        tok,
        max_length=config.max_length,
        batch_size=config.eval_batch_size,
        device=device,
    )
    thresholds: ThresholdConfig = calibrate_thresholds(
        val_probs, val_df["label"].to_numpy(dtype=object), list(ATTACK_CLASSES)
    )

    def _predict_df(df: pd.DataFrame) -> np.ndarray:
        texts = format_dataframe_texts(df, budget=budget, fast_tokenizer=fast_tok)
        probs = predict_proba_pytorch(
            mdl,
            texts,
            tok,
            max_length=config.max_length,
            batch_size=config.eval_batch_size,
            device=device,
        )
        return predict_with_thresholds(probs, list(ATTACK_CLASSES), thresholds)

    real_gold_arg = None
    gold_path = config.data_dir / "real_gold_test.parquet"
    if gold_path.is_file():
        gold_df = pd.read_parquet(gold_path)
        real_gold_arg = (gold_df, _predict_df(gold_df))

    real_silver_arg = None
    silver_path = config.data_dir / "real_silver_test.parquet"
    if silver_path.is_file():
        silver_df = pd.read_parquet(silver_path)
        real_silver_arg = (silver_df, _predict_df(silver_df))

    syn_arg = None
    syn_path = config.data_dir / "synthetic_robustness_test.parquet"
    if syn_path.is_file():
        syn_df = pd.read_parquet(syn_path)
        syn_arg = (syn_df, _predict_df(syn_df))

    report = evaluate_separated_suites(
        model_name=f"slm-pytorch:{config.model_name}",
        real_gold=real_gold_arg,
        real_silver=real_silver_arg,
        synthetic_robustness=syn_arg,
        n_bootstrap=config.n_bootstrap,
    )
    report["training"] = {
        "device": str(device),
        "train_rows_used": len(train_df),
        "epochs": config.epochs,
        "history": history,
    }
    report["thresholds"] = asdict(thresholds)

    # Save HF checkpoint + metadata for ONNX export
    ckpt_dir = config.output_dir / "hf_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mdl.save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)

    metadata = {
        "base_model": config.model_name,
        "label_names": list(ATTACK_CLASSES),
        "max_length": config.max_length,
        "field_budget": asdict(budget),
        "thresholds": asdict(thresholds),
    }
    (config.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (config.output_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (config.output_dir / "eval_report.md").write_text(
        format_evaluation_markdown(report), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune encoder SLM for Nginx attack detection.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/slm"))
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-train-samples", type=int, default=30_000)
    parser.add_argument("--synthetic-upsample", type=int, default=3)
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
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    cfg = SLMTrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        synthetic_upsample=args.synthetic_upsample,
        corrections_path=args.corrections,
        corrections_weight=args.corrections_weight,
        device=args.device,
    )
    report = train_slm_model(cfg)
    print(format_evaluation_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
