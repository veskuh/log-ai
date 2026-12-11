# Deployment Reference (`web-host` & `inference-vps`)

These anonymized Ansible reference playbooks configure:
1. **`web-host`** ([web_host_logread.yml](./web_host_logread.yml)) — Dedicated read-only `logread` SSH user restricted via `ForceCommand` (`rrsync -ro /var/log/nginx`) and source-IP lock (`from="198.51.100.20"`).
2. **`inference-vps`** ([inference_vps_setup.yml](./inference_vps_setup.yml)) — Private runtime directory `/opt/hermes/data/log-ai/` (excluded from Syncthing), Syncthing-synced reports directory `/opt/hermes/data/workspace/log-ai/reports/`, minimal Python venv (`pip install -e ".[tfidf]"` — zero PyTorch bloat), and an optional resource-capped host `systemd` timer fallback.

---

## Pre-Deployment Checklist

1. **Generate a dedicated SSH keypair** on `inference-vps` (or `dev-workstation` and copy privately):
   ```bash
   ssh-keygen -t ed25519 -N "" -C "log-ai-pull@inference-vps" -f /opt/hermes/data/log-ai/ssh/web_logread
   chmod 600 /opt/hermes/data/log-ai/ssh/web_logread
   ```
2. **Verify `hermes-agent` container runtime** on `inference-vps`:
   ```bash
   docker exec hermes-agent sh -c 'which ssh rsync python3 && python3 --version'
   ```
   * If `ssh`, `rsync`, and Python ≥ 3.11 are available inside the container, Hermes can invoke `/opt/hermes/data/log-ai/.venv/bin/log-ai` directly via [../hermes-skill/SKILL.md](../hermes-skill/SKILL.md).
   * If the container lacks `ssh`/`rsync` or glibc compatibility for `onnxruntime`, set `enable_host_systemd_timer: true` in `inference_vps_setup.yml` so the host runs the short-lived pull+score job under UID/GID `10000:10000` with strict cgroup caps (`MemoryHigh=350M`, `MemoryMax=512M`, `CPUQuota=100%`) and writes the alert JSON + Markdown digests into `/opt/hermes/data/` for Hermes to relay. (To deliver immediate alerts directly to Telegram from the host `systemd` unit without Hermes relay, pass `--notify-telegram` and provide `LOG_AI_TELEGRAM_BOT_TOKEN` + `LOG_AI_TELEGRAM_CHAT_ID` via a `chmod 600` `EnvironmentFile=`.)
3. **Copy private local configs and model artifacts** from `dev-workstation` to `inference-vps` (never via git or Syncthing):
   ```bash
   rsync -avz config.yaml site_profile.yaml inference-vps:/opt/hermes/data/log-ai/
   rsync -avz models/baseline/baseline.joblib inference-vps:/opt/hermes/data/log-ai/models/baseline/
   # Optional: also stage the ONNX bundle for Phase 5 challenger swap
   rsync -avz models/current/ inference-vps:/opt/hermes/data/log-ai/models/current/
   ```
4. **Verify end-to-end manually** before enabling the Hermes schedule (and re-test once after a `logrotate` cycle, since `create 0640` can mask default POSIX ACLs on newly rotated files depending on distro defaults — if needed, add `setfacl -m u:logread:r /var/log/nginx/access.log` to nginx's `logrotate` `postrotate` block or grant group read):
   ```bash
   /opt/hermes/data/log-ai/.venv/bin/log-ai run --config /opt/hermes/data/log-ai/config.yaml
   /opt/hermes/data/log-ai/.venv/bin/log-ai digest --config /opt/hermes/data/log-ai/config.yaml --date today
   ```

---

## Swapping to a Phase 5 ONNX Challenger Model (`distilroberta-base`, etc.)

Because `classifier.py` decouples inference from the CLI, promoting a new INT8 ONNX bundle that clears the Real-Traffic Gold gate requires **zero code or pipeline changes**:

1. Copy the new bundle (`model.int8.onnx`, `tokenizer.json`, `metadata.json`) to `/opt/hermes/data/log-ai/models/current/`.
2. Edit `/opt/hermes/data/log-ai/config.yaml` and change one line:
   ```yaml
   model:
     backend: "onnx"
   ```
3. Verify peak RSS and latency on `inference-vps` before the next cron cycle:
   ```bash
   /opt/hermes/data/log-ai/.venv/bin/python -m log_ai.benchmark \
     --bundle-dir /opt/hermes/data/log-ai/models/current --runtime-only --onnx-threads 2
   ```
