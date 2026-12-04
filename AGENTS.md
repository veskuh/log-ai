# Agent Instructions (`log-ai`)

Read [PLAN.md](./PLAN.md) before making architectural or modeling changes.

## 1. Public GitHub & Privacy Policy (Mandatory)

This repository is intended for **public GitHub**. Every tracked file (code, docs, plans, configs, tests, fixtures, commit messages) must remain strictly anonymized:

* **Forbidden in tracked files**: Real domain names, personal hostnames, real IP addresses, usernames, absolute home-directory paths, private keys/tokens, or paths/links to private sibling infrastructure repositories.
* **Required placeholders**:
  * Host roles: `dev-workstation`, `web-host`, `inference-vps`
  * Domains: RFC 2606 (`example.com`)
  * IPs: RFC 5737 documentation ranges (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`)
  * Hosted web apps: keep generalized (`static site`, `RSS reader API`, `WebDAV`); generic tooling names (`Nginx`, `Fail2ban`, `Hermes Agent`, `Syncthing`, `Telegram`) are allowed.
* **Private artifacts (must stay gitignored, never committed)**:
  * Raw and processed logs/datasets (`nginx/`, `data/`, `*.log`, `*.xz`, `*.parquet`, `*.jsonl`)
  * Trained model weights and checkpoints (`models/`, `*.onnx`, `*.pt`, `*.safetensors`)
  * Runtime state & secrets (`*.db`, `.env`, SSH keys)
  * Real host/site configs (`config.yaml`, `site_profile.yaml`) — commit only sanitized `*.example.yaml` templates.
* **Pre-commit check**: Before committing or pushing, verify no personal hostnames, real IPs, or local user paths appear in tracked files (using the local gitignored `.privacy-denylist` check once configured).

## 2. Architecture & Resource Constraints

* **Model**: Fine-tuned **INT8 ONNX encoder SLM** (~22M–150M params) benchmarked against a classical TF-IDF baseline.
* **Runtime budget (`inference-vps`)**: 2 vCPUs, 3.7 GiB RAM, **no swap**, ~1.3 GiB free under normal load. Run inference as a **short-lived batch CLI process** (target ≤ 350 MB peak RSS, releasing all RAM on exit).
* **Transport & execution**: Restricted read-only SSH pull (`rsync`/SSH) every 5–15 minutes from `web-host` to `inference-vps`, driven periodically by Hermes Agent.
* **Scope (v1)**: Strictly **detect & alert only**; active IP blocking remains with `Fail2ban` on `web-host`.
* **Alert routing**:
  * Routine `400`/`404` scanner noise → daily Markdown digest (written to the Syncthing-synced reports directory).
  * Immediate Telegram alerts → high-severity classes (`path_traversal_rce`, `injection_sqli_xss`, `auth_bruteforce_abuse`) or **any suspicious request returning `200` or `500`**.

## 3. Security & ML Engineering Invariants

* **Untrusted-input trust boundary**: Treat Nginx paths, queries, User-Agents, and referrers as 100% attacker-controlled.
  * Format Telegram alerts and Markdown digests with **deterministic Python templates** — never feed raw log strings into an LLM prompt or Hermes instructions.
  * Sanitize before output: redact sensitive query params/credentials (`token`, `api_key`, `auth`, `password`, `secret`, etc.), strip ASCII control & Unicode bidi-override characters, enforce display length caps, escape Markdown/Telegram markup, defang URLs, and disable Telegram link previews.
* **Field-aware model input (anti-padding evasion)**:
  * Never rely on global tail truncation for model input.
  * Place compact fixed headers (`[WIN ...]`, `[META ...]`, `METHOD`, `PROTO`, `STATUS`, `BYTES`, `REF`) first, split `PATH` and `QUERY`, and enforce independent per-field token budgets (`PATH`, `QUERY`, `UA`) staying within `max_length=256`.
  * Preserve **both head and tail** (`<head>...<TRUNC>...<tail>`) when a field exceeds its budget, include original-length and `trunc` metadata, and retain an omitted-middle anomaly signal (`mid_sig`).
* **Defensive parsing**: Read logs in binary mode with a hard **16 KiB per-line cap**, decode invalid UTF-8/binary bytes losslessly as `\xNN`, use linear-time non-backtracking parsing with an explicit `<UNPARSEABLE>` fallback, handle partial EOF lines and `logrotate` inodes safely, and enforce fixed mini-batches + per-run spike checkpointing.
* **Evaluation rigor**:
  * Never pool weak-supervision (silver) labels or synthetic rows into the primary Real-Traffic Gold Test Set.
  * Report three separated suites side-by-side with exact per-class support (`n`) and 95% confidence intervals: (1) **100% manually reviewed Real-Traffic Gold**, (2) **Chronological Real-Traffic Silver** (agreement/scale monitor), and (3) **Synthetic & Unseen-Family Robustness** (split by normalized attack family/template, covering request-level, adversarial padding beyond every truncation boundary, and coherent multi-line session/burst evaluation).
