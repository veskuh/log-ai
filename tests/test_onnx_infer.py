"""Unit tests for INT8 ONNX export and zero-PyTorch runtime inference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from log_ai import ATTACK_CLASSES
from log_ai.export_onnx import export_to_int8_onnx
from log_ai.features import WindowFeatures
from log_ai.infer import OnnxLogClassifier, _resolve_pad_token
from log_ai.parser import parse_access_line


def _save_offline_checkpoint(ckpt_dir: Path, meta_path: Path) -> tuple[BertForSequenceClassification, PreTrainedTokenizerFast]:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for tok in (
        "METHOD", "GET", "POST", "STATUS", "200", "404", "400", "PATH", "QUERY", "UA",
        "blog", "env", "cgi-bin", "curl", "Mozilla", "WIN", "META", "TRUNC",
    ):
        vocab[tok] = len(vocab)
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=256,
        num_labels=len(ATTACK_CLASSES),
    )
    torch.manual_seed(7)
    model = BertForSequenceClassification(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    fast_tok.save_pretrained(ckpt_dir)

    meta = {
        "base_model": "offline-tiny-bert",
        "label_names": list(ATTACK_CLASSES),
        "max_length": 64,
        "field_budget": {
            "path_chars": 160,
            "query_chars": 180,
            "ua_chars": 120,
            "path_tokens": 20,
            "query_tokens": 20,
            "ua_tokens": 16,
        },
        "thresholds": {"attack_threshold": 0.50, "immediate_threshold": 0.65},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, fast_tok


def test_export_int8_onnx_and_inference_parity(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_checkpoint"
    meta_path = tmp_path / "metadata.json"
    bundle_dir = tmp_path / "bundle"
    _save_offline_checkpoint(ckpt_dir, meta_path)

    bundle_meta = export_to_int8_onnx(
        checkpoint_dir=ckpt_dir,
        metadata_path=meta_path,
        output_dir=bundle_dir,
        keep_fp32=False,
    )
    assert (bundle_dir / "model.int8.onnx").is_file()
    assert not (bundle_dir / "model.fp32.onnx").exists()
    assert (bundle_dir / "tokenizer.json").is_file()
    assert bundle_meta["int8_size_mb"] <= bundle_meta["fp32_size_mb"] + 0.05

    clf = OnnxLogClassifier(bundle_dir, onnx_threads=2)

    # Empty batch safe
    assert clf.predict_texts([]) == []

    # Score parsed records including an adversarial padded record across multiple mini-batches
    raw_lines = [
        '192.0.2.1 - - [20/Nov/2026:00:44:05 +0000] "GET /blog/post HTTP/1.1" 200 1000 "-" "Mozilla"',
        '192.0.2.2 - - [20/Nov/2026:00:44:06 +0000] "GET /.env HTTP/1.1" 404 150 "-" "curl"',
        (
            '192.0.2.3 - - [20/Nov/2026:00:44:07 +0000] '
            f'"GET /blog/{"a" * 800}?q=1+UNION+SELECT HTTP/1.1" 200 150 "-" "curl"'
        ),
    ]
    records = [parse_access_line(line) for line in raw_lines]
    windows = [WindowFeatures(1, 0.0, 0, 1)] * len(records)

    preds = clf.predict_records(records, windows, batch_size=2)
    assert len(preds) == 3
    for pred in preds:
        assert pred.label in ATTACK_CLASSES
        assert 0.0 <= pred.confidence <= 1.0
    assert "UNION+SELECT" in preds[2].model_text
    assert "trunc=1" in preds[2].model_text

    probs = clf.predict_proba_texts([p.model_text for p in preds], batch_size=2)
    assert probs.shape == (3, len(ATTACK_CLASSES))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_resolve_pad_token_supports_bert_and_roberta_styles() -> None:
    bert_tok = Tokenizer(WordLevel(vocab={"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
    assert _resolve_pad_token(bert_tok) == (0, "[PAD]")

    roberta_tok = Tokenizer(WordLevel(vocab={"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}, unk_token="<unk>"))
    assert _resolve_pad_token(roberta_tok) == (1, "<pad>")


def test_infer_module_has_zero_torch_or_transformers_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, log_ai.infer; assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
