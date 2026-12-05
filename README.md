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

## Visualizing Daily Report Trends

Parse synced `YYYY-MM-DD.md` daily digests into a 100% offline, interactive HTML trends dashboard (zero extra Python dependencies, strict `default-src 'none'` CSP, XSS-safe DOM rendering):

```bash
log-ai trends --reports-dir /path/to/reports --out log-ai-trends.html --open
```

You can also set `LOG_AI_REPORTS_DIR` instead of passing `--reports-dir`, filter by date (`--days 30`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`), or export aggregated daily series via `--format json` or `--format csv`.

## Privacy & Site Configuration

Copy the sanitized templates to local gitignored files before training or deploying:

```bash
cp deploy/site_profile.example.yaml site_profile.yaml
cp deploy/config.example.yaml config.yaml
```

Never commit `nginx/`, `data/`, `models/`, `config.yaml`, `site_profile.yaml`, `*-trends.html`, or `.privacy-denylist`.
Run `log-ai-privacy-check` (or `pytest tests/test_privacy.py`) before pushing.
