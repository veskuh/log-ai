"""Offline unit tests for the INT8 ONNX runtime benchmark and evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from log_ai import ATTACK_CLASSES
from log_ai.benchmark import benchmark_onnx_runtime
from log_ai.export_onnx import export_to_int8_onnx


def _make_bundle(tmp_path: Path) -> Path:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for tok in ("METHOD", "GET", "STATUS", "200", "PATH", "QUERY", "UA", "blog", "Mozilla", "WIN", "META"):
        vocab[tok] = len(vocab)
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]"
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
    torch.manual_seed(11)
    model = BertForSequenceClassification(cfg)
    ckpt_dir = tmp_path / "hf_checkpoint"
    ckpt_dir.mkdir(parents=True)
    model.save_pretrained(ckpt_dir)
    fast_tok.save_pretrained(ckpt_dir)

    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "base_model": "offline-tiny-bert",
                "label_names": list(ATTACK_CLASSES),
                "max_length": 64,
                "thresholds": {"attack_threshold": 0.50, "immediate_threshold": 0.65},
            }
        ),
        encoding="utf-8",
    )
    bundle_dir = tmp_path / "bundle"
    export_to_int8_onnx(checkpoint_dir=ckpt_dir, metadata_path=meta_path, output_dir=bundle_dir)
    return bundle_dir


def test_benchmark_onnx_runtime_checks_latency_rss_and_fuzz(tmp_path: Path) -> None:
    bundle_dir = _make_bundle(tmp_path)
    sample_texts = [
        "[WIN reqs=1/60s err_rate=0.00 auth_err=0 uniq_paths=1] [META path_len=10 query_len=0 ua_len=7 trunc=0 mid_sig=0] METHOD=GET PROTO=HTTP/1.1 STATUS=200 BYTES=500 REF=none PATH=/blog/post QUERY=- UA=Mozilla"
    ] * 20
    res = benchmark_onnx_runtime(
        bundle_dir=bundle_dir,
        sample_texts=sample_texts,
        onnx_threads=2,
        batch_size=8,
    )
    assert res["fuzz_passed"] is True
    assert res["latency_100_lines_seconds"] >= 0.0
    assert res["peak_rss_mb"] > 0.0
    assert res["gates"]["fuzz_passed"] is True
