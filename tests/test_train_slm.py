"""Offline unit tests for token-exact SLM training and checkpoint saving."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from log_ai import ATTACK_CLASSES
from log_ai.train_slm import (
    SLMTrainConfig,
    compute_class_weights,
    stratified_cap_train_df,
    train_slm_model,
)


def _build_offline_tiny_model_and_tokenizer():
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
    model = BertForSequenceClassification(cfg)
    return model, fast_tok


def test_compute_class_weights_boosts_rare_classes() -> None:
    w = compute_class_weights([0] * 100 + [1] * 5, num_classes=3)
    assert float(w[1]) > float(w[0])
    assert float(w[2]) == 1.0


def test_stratified_cap_preserves_all_rare_and_upsamples_synthetic_rows() -> None:
    df = pd.DataFrame(
        [{"label": "benign", "source": "real_silver"}] * 100
        + [{"label": "injection_sqli_xss", "source": "real_silver"}] * 5
        + [{"label": "benign", "source": "synthetic_train"}] * 10
    )
    capped = stratified_cap_train_df(df, max_samples=50, synthetic_upsample=3, seed=42)
    assert len(capped) <= 51
    assert int((capped["label"] == "injection_sqli_xss").sum()) == 5
    assert int((capped["source"] == "synthetic_train").sum()) == 30


def test_train_slm_model_offline_saves_checkpoint_and_metadata(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "models" / "slm"
    data_dir.mkdir(parents=True)

    rows = [
        {
            "text": "METHOD=GET PATH=/blog/post QUERY=- UA=Mozilla",
            "label": "benign",
            "source": "real_silver",
            "family": "benign:static",
            "subsuite": "real",
            "session_id": "",
            "session_label": "",
            "timestamp": 1.0,
            "method": "GET",
            "path": "/blog/post",
            "query": "",
            "proto": "HTTP/1.1",
            "status": 200,
            "bytes_sent": 1000,
            "referrer_type": "none",
            "user_agent": "Mozilla",
            "parse_error": False,
            "line_truncated": False,
            "win_reqs": 1,
            "win_err_rate": 0.0,
            "win_auth_err": 0,
            "win_uniq_paths": 1,
        }
        for _ in range(12)
    ] + [
        {
            "text": "METHOD=GET PATH=/.env QUERY=- UA=curl",
            "label": "secret_cms_probe",
            "source": "real_silver",
            "family": "probe:dotenv",
            "subsuite": "real",
            "session_id": "",
            "session_label": "",
            "timestamp": 2.0,
            "method": "GET",
            "path": "/.env",
            "query": "",
            "proto": "HTTP/1.1",
            "status": 404,
            "bytes_sent": 150,
            "referrer_type": "none",
            "user_agent": "curl",
            "parse_error": False,
            "line_truncated": False,
            "win_reqs": 2,
            "win_err_rate": 1.0,
            "win_auth_err": 0,
            "win_uniq_paths": 2,
        }
        for _ in range(12)
    ]

    df = pd.DataFrame(rows)
    df.to_parquet(data_dir / "train.parquet", index=False)
    df.to_parquet(data_dir / "val.parquet", index=False)
    df.to_parquet(data_dir / "real_silver_test.parquet", index=False)

    model, tok = _build_offline_tiny_model_and_tokenizer()
    report = train_slm_model(
        SLMTrainConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            model_name="offline-tiny-bert",
            max_length=64,
            batch_size=8,
            eval_batch_size=8,
            epochs=1,
            max_train_samples=None,
            device="cpu",
            n_bootstrap=10,
        ),
        model=model,
        tokenizer=tok,
    )

    assert (out_dir / "hf_checkpoint" / "config.json").is_file()
    assert (out_dir / "hf_checkpoint" / "tokenizer.json").is_file()
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["label_names"] == list(ATTACK_CLASSES)
    assert "real_traffic_silver" in report["suites"]


def test_train_slm_model_with_human_corrections_handles_nan_columns(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "models" / "slm_corr"
    data_dir.mkdir(parents=True)

    rows = [
        {
            "text": "METHOD=GET PATH=/blog/post QUERY=- UA=Mozilla",
            "label": "benign",
            "source": "real_silver",
            "family": "benign:static",
            "subsuite": "real",
            "session_id": "",
            "session_label": "",
            "timestamp": 1.0,
            "method": "GET",
            "path": "/blog/post",
            "query": "",
            "proto": "HTTP/1.1",
            "status": 200,
            "bytes_sent": 1000,
            "referrer_type": "none",
            "user_agent": "Mozilla",
            "parse_error": False,
            "line_truncated": False,
            "win_reqs": 1,
            "win_err_rate": 0.0,
            "win_auth_err": 0,
            "win_uniq_paths": 1,
        }
        for _ in range(8)
    ] + [
        {
            "text": "METHOD=GET PATH=/.env QUERY=- UA=curl",
            "label": "secret_cms_probe",
            "source": "real_silver",
            "family": "probe:dotenv",
            "subsuite": "real",
            "session_id": "",
            "session_label": "",
            "timestamp": 2.0,
            "method": "GET",
            "path": "/.env",
            "query": "",
            "proto": "HTTP/1.1",
            "status": 404,
            "bytes_sent": 150,
            "referrer_type": "none",
            "user_agent": "curl",
            "parse_error": False,
            "line_truncated": False,
            "win_reqs": 2,
            "win_err_rate": 1.0,
            "win_auth_err": 0,
            "win_uniq_paths": 2,
        }
        for _ in range(8)
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(data_dir / "train.parquet", index=False)
    df.to_parquet(data_dir / "val.parquet", index=False)

    # Mix one text-only correction (produces NaN metadata cols after concat) and one rich correction
    corr_path = data_dir / "human_corrections.jsonl"
    corr_path.write_text(
        json.dumps({"text": "METHOD=GET PATH=/custom QUERY=- UA=Mozilla", "label": "benign"})
        + "\n"
        + json.dumps(
            {
                "text": "METHOD=POST PATH=/cgi-bin/webapi QUERY=- UA=-",
                "label": "path_traversal_rce",
                "status": 404,
                "method": "POST",
                "path": "/cgi-bin/webapi",
                "query": "",
                "user_agent": "-",
                "win_reqs": 1,
                "win_err_rate": 1.0,
                "win_auth_err": 0,
                "win_uniq_paths": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    model, tok = _build_offline_tiny_model_and_tokenizer()
    report = train_slm_model(
        SLMTrainConfig(
            data_dir=data_dir,
            output_dir=out_dir,
            model_name="offline-tiny-bert",
            max_length=64,
            batch_size=8,
            eval_batch_size=8,
            epochs=1,
            max_train_samples=None,
            corrections_path=corr_path,
            corrections_weight=3,
            device="cpu",
            n_bootstrap=10,
        ),
        model=model,
        tokenizer=tok,
    )
    assert (out_dir / "hf_checkpoint" / "config.json").is_file()
    assert "thresholds" in report
