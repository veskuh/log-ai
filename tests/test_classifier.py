"""Unit tests for AppConfig loading and decoupled ONNX / TF-IDF classifier factory."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from log_ai import ATTACK_CLASSES
from log_ai.classifier import load_classifier
from log_ai.config import ModelConfig, load_app_config
from log_ai.export_onnx import export_to_int8_onnx
from log_ai.features import WindowFeatures
from log_ai.parser import parse_access_line
from log_ai.train_baseline import train_and_evaluate_baseline


def test_load_example_config_yaml() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_app_config(repo_root / "deploy" / "config.example.yaml")
    assert cfg.model.backend == "tfidf"
    assert cfg.model.onnx_threads == 2
    assert cfg.model.batch_size == 16
    assert cfg.model.max_lines_per_run == 5000
    assert cfg.state.alert_cooldown_seconds == 1800.0
    assert 200 in cfg.reporting.escalate_on_statuses
    assert 500 in cfg.reporting.escalate_on_statuses


def test_load_app_config_rejects_unknown_backend(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("model:\n  backend: invalid_engine\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported model.backend"):
        load_app_config(bad_cfg)


def test_load_classifier_swaps_between_onnx_and_tfidf_cleanly(tmp_path: Path) -> None:
    # 1. Build a tiny offline ONNX bundle
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "METHOD": 4, "GET": 5}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]"
    )
    torch.manual_seed(3)
    mdl = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=256,
            num_labels=len(ATTACK_CLASSES),
        )
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    mdl.save_pretrained(ckpt)
    fast_tok.save_pretrained(ckpt)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"label_names": list(ATTACK_CLASSES), "max_length": 64}), encoding="utf-8")
    bundle = tmp_path / "bundle"
    export_to_int8_onnx(checkpoint_dir=ckpt, metadata_path=meta, output_dir=bundle)

    # 2. Build a tiny TF-IDF baseline
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = (
        [{"text": f"METHOD=GET PATH=/blog/{i} STATUS=200 UA=Mozilla", "label": "benign"} for i in range(15)]
        + [{"text": f"METHOD=GET PATH=/.env.{i} STATUS=404 UA=curl", "label": "secret_cms_probe"} for i in range(15)]
    )
    pd.DataFrame(rows).to_parquet(data_dir / "train.parquet", index=False)
    pd.DataFrame(rows).to_parquet(data_dir / "val.parquet", index=False)
    base_dir = tmp_path / "baseline"
    train_and_evaluate_baseline(
        data_dir=data_dir, output_dir=base_dir, max_word_features=200, max_char_features=200, max_iter=50, n_bootstrap=10
    )

    rec = parse_access_line('192.0.2.1 - - [20/Nov/2026:00:44:05 +0100] "GET /.env HTTP/1.1" 404 150 "-" "curl"')
    win = WindowFeatures(1, 1.0, 0, 1)

    onnx_clf = load_classifier(ModelConfig(backend="onnx", bundle_dir=bundle))
    tfidf_clf = load_classifier(ModelConfig(backend="tfidf", baseline_path=base_dir / "baseline.joblib"))

    assert onnx_clf.backend_name == "onnx"
    assert tfidf_clf.backend_name == "tfidf"

    p_onnx = onnx_clf.predict_records([rec], [win], batch_size=4)
    p_tfidf = tfidf_clf.predict_records([rec], [win], batch_size=4)
    assert len(p_onnx) == 1 and p_onnx[0].label in ATTACK_CLASSES
    assert len(p_tfidf) == 1 and p_tfidf[0].label == "secret_cms_probe"
