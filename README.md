# log-ai

Lightweight **INT8 ONNX encoder Small Language Model (SLM)** pipeline for analyzing Nginx access logs and flagging web attacks on a resource-constrained VM (~1.3 GiB free RAM, no swap).

See [PLAN.md](./PLAN.md) for the full architecture, security trust boundaries, field-aware anti-padding input design, and evaluation methodology.

## Quickstart (Development / Training)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,dev]"
pytest
```

## Minimal Runtime Install (`inference-vps`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Privacy & Site Configuration

Copy the sanitized templates to local gitignored files before training or deploying:

```bash
cp deploy/site_profile.example.yaml site_profile.yaml
cp deploy/config.example.yaml config.yaml
```

Never commit `nginx/`, `data/`, `models/`, `config.yaml`, `site_profile.yaml`, or `.privacy-denylist`.
Run `log-ai-privacy-check` (or `pytest tests/test_privacy.py`) before pushing.
