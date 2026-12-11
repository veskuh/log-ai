# log-ai

Lightweight **INT8 ONNX encoder Small Language Model (SLM)** (with a classical TF-IDF baseline backend) for analyzing Nginx access logs and flagging web attacks on a resource-constrained VM (~1.3 GiB free RAM, no swap).

See [PLAN.md](./PLAN.md) for the full architecture, security trust boundaries, field-aware anti-padding input design, and evaluation methodology.

## Installation

Requires **Python 3.11+**.

### Development & Training (`dev-workstation`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,dev]"
pytest
```

### Minimal Runtime (`inference-vps`)

No PyTorch or Transformers dependencies are installed on the inference host:

```bash
python3 -m venv .venv
source .venv/bin/activate

# If using model.backend: "tfidf" (default in deploy/config.example.yaml):
pip install -e ".[tfidf]"

# Or, if using model.backend: "onnx" only:
pip install -e .
```

## CLI Usage

Installing the package provides three entrypoints: `log-ai`, `log-ai-gold-review`, and `log-ai-privacy-check`.

### Production Polling, Digests & Local Scoring

```bash
# Pull new log deltas via restricted SSH/rsync, score, update SQLite state & daily digest, emit JSON:
log-ai run --config config.yaml

# Replay already-cached local logs without pulling:
log-ai run --config config.yaml --no-pull

# Deliver immediate alerts directly via Telegram Bot API (stdlib urllib, no LLM relay):
LOG_AI_TELEGRAM_BOT_TOKEN=... LOG_AI_TELEGRAM_CHAT_ID=... \
  log-ai run --config config.yaml --notify-telegram

# Finalize a daily Markdown digest and print an aggregate-only JSON summary:
log-ai digest --config config.yaml --date yesterday

# Statelessly score a single local log file (plain, .gz, or .xz):
log-ai score-file --config config.yaml --file nginx/access.log --limit 1000
```

> Direct `--notify-telegram` delivery reads `LOG_AI_TELEGRAM_BOT_TOKEN` (fallback `TELEGRAM_BOT_TOKEN`) and `LOG_AI_TELEGRAM_CHAT_ID` (fallbacks `TELEGRAM_CHAT_ID`, `TELEGRAM_HOME_CHANNEL`). All untrusted log fields are sanitized, credentials redacted, URLs defanged, and Telegram link previews disabled before sending.

### Visualizing Daily Report Trends

Parse synced `YYYY-MM-DD.md` daily digests into a 100% offline, interactive HTML trends dashboard (zero extra Python dependencies, strict `default-src 'none'` CSP, XSS-safe DOM rendering):

```bash
log-ai trends --reports-dir /path/to/reports --out log-ai-trends.html --open
```

You can also resolve the reports directory from `LOG_AI_REPORTS_DIR` or `--config config.yaml`, filter by date (`--days 30`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`), or export aggregated daily series via `--format json` or `--format csv`.

## Training, Gold Review & Evaluation (`dev-workstation`)

All datasets, checkpoints, and exported models stay in gitignored `data/` and `models/` directories:

```bash
# 1. Build chronological train/val/silver splits, synthetic robustness suite & Gold audit candidates:
python -m log_ai.dataset --log-dir nginx --output-dir data --site-profile site_profile.yaml

# 2. Manually review 100% of Real-Traffic Gold candidates and materialize real_gold_test.parquet:
log-ai-gold-review status
log-ai-gold-review review
log-ai-gold-review finalize

# 3. Train and evaluate the TF-IDF classical baseline:
python -m log_ai.train_baseline --data-dir data --output-dir models/baseline

# 4. Fine-tune an encoder SLM, export to INT8 ONNX, and verify accuracy + CPU/RSS gates:
python -m log_ai.train_slm --data-dir data --output-dir models/slm
python -m log_ai.export_onnx --checkpoint-dir models/slm/hf_checkpoint --metadata models/slm/metadata.json --output-dir models/current
python -m log_ai.benchmark --bundle-dir models/current --data-dir data --onnx-threads 2
```

## Deployment

See [deploy/ansible/README.md](./deploy/ansible/README.md) for anonymized Ansible reference playbooks (`web-host` read-only `rrsync` log account and `inference-vps` runtime + optional `systemd` timer fallback) and [deploy/hermes-skill/SKILL.md](./deploy/hermes-skill/SKILL.md) for the Hermes Agent scheduled cron skill.

## Privacy & Site Configuration

Copy the sanitized templates to local gitignored files before training or deploying:

```bash
cp deploy/site_profile.example.yaml site_profile.yaml
cp deploy/config.example.yaml config.yaml
```

Never commit `nginx/`, `data/`, `models/`, `config.yaml`, `site_profile.yaml`, `*-trends.html`, or `.privacy-denylist`.
Run `log-ai-privacy-check` (or `pytest tests/test_privacy.py`) before pushing.
