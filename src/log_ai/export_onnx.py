"""Export a fine-tuned HuggingFace encoder SLM to a quantized INT8 ONNX bundle.

Bundle layout (`output_dir/`):
- `model.int8.onnx` — Dynamically quantized INT8 ONNX model
- `tokenizer.json` — Standalone fast tokenizer (loaded via `tokenizers`, no `transformers`)
- `metadata.json` — Label map, thresholds, field budget, max_length, and ONNX input names
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_to_int8_onnx(
    *,
    checkpoint_dir: Path,
    metadata_path: Path,
    output_dir: Path,
    keep_fp32: bool = False,
) -> dict[str, Any]:
    """Export a saved HF sequence classifier to FP32 ONNX and quantize dynamically to INT8."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    max_length = int(metadata.get("max_length", 256))

    tok = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.eval()
    model.to("cpu")

    # Determine whether the model forward() expects token_type_ids
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    sample = tok(
        "METHOD=GET STATUS=200 PATH=/ QUERY=- UA=Mozilla",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=min(32, max_length),
    )

    input_names: list[str] = ["input_ids", "attention_mask"]
    dummy_inputs: list[torch.Tensor] = [sample["input_ids"], sample["attention_mask"]]
    if "token_type_ids" in sample and "token_type_ids" in fwd_params:
        input_names.append("token_type_ids")
        dummy_inputs.append(sample["token_type_ids"])

    dynamic_axes: dict[str, dict[int, str]] = {
        name: {0: "batch_size", 1: "seq_len"} for name in input_names
    }
    dynamic_axes["logits"] = {0: "batch_size"}

    fp32_path = output_dir / "model.fp32.onnx"
    int8_path = output_dir / "model.int8.onnx"

    # Export using legacy TorchScript ONNX exporter for broad dynamic-axis + ORT INT8 compatibility
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, tuple(dummy_inputs), str(fp32_path), **export_kwargs)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)

    if not keep_fp32 and fp32_path.exists():
        fp32_path.unlink()

    # Copy standalone fast tokenizer.json
    src_tok_json = checkpoint_dir / "tokenizer.json"
    dst_tok_json = output_dir / "tokenizer.json"
    if src_tok_json.is_file():
        shutil.copy2(src_tok_json, dst_tok_json)
    else:
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is None:
            raise RuntimeError("Tokenizer does not provide a standalone tokenizer.json")
        backend.save(str(dst_tok_json))

    bundle_meta = dict(metadata)
    bundle_meta.update(
        {
            "onnx_filename": int8_path.name,
            "tokenizer_filename": dst_tok_json.name,
            "input_names": input_names,
            "fp32_size_mb": fp32_mb,
            "int8_size_mb": int8_mb,
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8"
    )
    return bundle_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export HF SLM checkpoint to INT8 ONNX bundle.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models/slm/hf_checkpoint"))
    parser.add_argument("--metadata", type=Path, default=Path("models/slm/metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/current"))
    parser.add_argument("--keep-fp32", action="store_true")
    args = parser.parse_args(argv)

    meta = export_to_int8_onnx(
        checkpoint_dir=args.checkpoint_dir,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        keep_fp32=args.keep_fp32,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
