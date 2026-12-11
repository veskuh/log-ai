# Nginx Attack Detection with a Small Language Model — Project Plan

## 1. Objective

Build, train, and deploy a lightweight **Small Language Model (SLM)** that analyzes Nginx logs from a public web server (`web-host`) and flags malicious activity, running reliably on a resource-constrained inference VM (`inference-vps`) and driven periodically by **Hermes Agent**.

* **Development & Training Host (`dev-workstation`)**: Apple Silicon workstation (24 GB unified memory, macOS) — handles data exploration, dataset labeling, synthetic augmentation, model training, ONNX INT8 quantization, and evaluation.
* **Inference & Alerting Host (`inference-vps`)**: Linux VPS (**2 vCPUs, 3.7 GiB RAM, no swap, ~1.3 GiB free under normal load**) — runs the quantized ONNX SLM via a CLI script invoked periodically by Hermes Agent.
* **Log Source (`web-host`)**: Linux VPS — hosts Nginx (e.g., static site, RSS reader API, WebDAV) and Fail2ban, exposing Nginx logs read-only over a restricted SSH pull account.

---

## 2. Confirmed Architectural Decisions

| Area | Decision |
| :--- | :--- |
| **Model Style** | **INT8 ONNX Encoder SLM** (~22M–150M params) for low RAM, fast CPU execution, deterministic attack classes + calibrated confidence scores, and clean MLOps evaluation. **Deterministic Python templates** format alerts and reports; Hermes acts only as scheduler and delivery relay (never reasoning over raw untrusted log text). |
| **Log Transport & Cadence** | **Restricted SSH pull (`rsync`/SSH)** from `inference-vps` to `web-host` every **5–15 minutes** (no Syncthing for live logs; no new public ports). |
| **Execution & Alerting** | **Hermes-driven CLI script** run on a periodic schedule. **Immediate alerts** (pre-rendered, escaped, link previews disabled) sent to **Telegram** via Hermes; **daily Markdown digest reports** written to Hermes's Syncthing-backed workspace so they sync automatically to `dev-workstation`. |
| **Noise & Severity Policy** | Routine `400`/`404` scanner noise routed to the **daily digest**. **Immediate alerts** reserved for high-severity attacks (`path_traversal_rce`, `injection_sqli_xss`, `auth_bruteforce_abuse`) or **any suspicious request returning `200` or `500`**. |
| **Response Scope (v1)** | Strictly **detect & alert only**. Active IP banning stays with existing `fail2ban` on `web-host`. |
| **Memory Strategy** | Stay within `inference-vps`'s **~1.3 GiB available RAM (no swap)** by running inference as a **short-lived batch CLI process** (~150–300 MB peak RSS for a few seconds per run, releasing 100% of RAM back to the OS on exit). |
| **Public Repo Hygiene** | Repository is designed for **public GitHub**: zero real hostnames, domains, IPs, personal paths, raw logs, or site-specific configs are committed to git. All site-specific settings live in gitignored config files (`config.yaml`, `site_profile.yaml`) alongside sanitized `*.example.yaml` templates. |

---

## 3. Observed Log Corpus Profile (Local `nginx/`, Gitignored)

An initial scan of the local `nginx/` training corpus (`access.log*` and `error.log*`) establishes the scale and traffic profile we are designing for:

| Metric | Observed Value | Design Implication |
| :--- | :--- | :--- |
| **Access logs** | ~451k lines (18 files, ~13 months) | Rich real-world training & chronological validation corpus |
| **Error logs** | ~98k lines (6 files; ~92% `No such file or directory`) | Useful secondary signal (e.g., TLS/upstream errors, forbidden access) |
| **Daily volume** | Avg **~1,130 lines/day** (min ~450, max ~4,900) | ~8–12 lines per 15-min poll on average — ephemeral CLI inference finishes in **< 1–2 seconds** |
| **Unique source IPs** | ~58.6k | Exclude raw IPs from model text so the SLM generalizes on request structure + IP window behavior |
| **Legitimate services** | Static site pages/feeds, RSS reader API (`PUT`, multi-segment API paths), WebDAV (`PROPFIND`), ACME/Let's Encrypt | Strong benign & "hard negative" coverage (`PROPFIND`, `PUT`, valid 404s, RSS clients) to keep false positives near zero |
| **Observed attack traffic** | Secret/CMS probes (~104k: `/.env`, `/.git/config`, `/wp-content/...`, `.php`), binary/protocol abuse (~16.7k: RDP `\x03\x00`, Gh0st RAT, TLS-on-HTTP, SSH banners), path traversal/RCE (~4.5k: `/cgi-bin/.%2e/.../bin/sh`), open proxy `CONNECT` (~1.5k), SQLi/XSS/JNDI (~15) | Historical logs have very few SQLi/XSS/JNDI samples — **synthetic + public payload augmentation is required** |

---

## 4. Target System Architecture

```mermaid
flowchart LR
    subgraph Dev ["dev-workstation (Apple Silicon, 24 GB)"]
        RawLogs[(Local nginx/ logs<br>gitignored)] --> Prep[Parser + Normalizer<br>+ Labeling Pipeline]
        Aug[Synthetic & Public<br>Attack Payloads] --> Prep
        Prep --> Train[Encoder SLM Fine-Tuning<br>& INT8 ONNX Export]
        Train --> Eval[Chronological Eval<br>& RAM/CPU Benchmarks]
        Eval -->|Versioned ONNX + Code| Deploy[Ansible / rsync Deploy]
    end

    subgraph Web ["web-host (Nginx VPS)"]
        Nginx[Nginx + Fail2ban] --> LiveLogs["/var/log/nginx/<br>access.log & error.log"]
        RestrictedSSH[Restricted Read-Only<br>SSH User / ForceCommand] --- LiveLogs
    end

    subgraph AI ["inference-vps (2 vCPU, ~1.3 GiB free RAM)"]
        Hermes[Hermes Agent<br>Scheduled Cron Skill] -->|Runs every 10-15 min| CLI[log-ai CLI<br>Short-Lived Process]
        CLI -->|1. Pull deltas| RestrictedSSH
        CLI -->|2. Score batch| ONNX[INT8 ONNX Encoder SLM<br>~150-300 MB Peak RSS]
        CLI -->|3. Offset + dedup| SQLite[(state.db<br>Non-synced data dir)]
        CLI -->|4. Pre-rendered escaped alert| Hermes
        CLI -->|5. Sanitized daily .md| Reports["workspace/log-ai/reports/<br>YYYY-MM-DD.md"]
        Hermes -->|Verbatim relay, no previews| Telegram([Telegram Bot])
        Reports -->|Syncthing| DevSync([dev-workstation local copy])
    end

    Deploy -.->|Model weights + CLI| CLI
```

### Storage & Secret Isolation on `inference-vps`
Secrets, keys, and runtime state are strictly excluded from Syncthing mounts:
* **Private runtime directory** (`/opt/hermes/data/log-ai/` — **NOT synced** by Syncthing):
  * `models/current/` — Quantized INT8 ONNX model + tokenizer + `metadata.json`
  * `config.yaml` & `site_profile.yaml` — Host-specific runtime settings and benign route patterns
  * `ssh/web_logread` — Dedicated keypair (`chmod 600`) restricted on `web-host` to read-only access on `/var/log/nginx/`
  * `state.db` — SQLite DB tracking logrotate-safe file inode/byte offsets, rolling IP windows, flagged events, and alert cooldowns
  * `logs_cache/` — Local synced mirror/delta buffer of `web-host` Nginx logs
* **Synced report directory** (`/opt/hermes/data/workspace/log-ai/reports/` — **synced to `dev-workstation`** via Syncthing):
  * `YYYY-MM-DD.md` — Daily Markdown security digest (scanner totals, top attacking IPs, attack breakdown, any high-severity incidents)

---

## 5. Model Architecture & Training Plan (on `dev-workstation`)

### 5.1 Candidate Models & Export
We will benchmark two encoder backbones against a classical ML baseline on identical chronological splits:
1. **Classical Baseline**: Character + word n-gram TF-IDF + Logistic Regression / LightGBM (establishes a strict performance floor).
2. **Primary SLM Candidate**: `microsoft/deberta-v3-xsmall` (~22M backbone / ~70M total with embeddings) or `sentence-transformers/all-MiniLM-L6-v2` (~22M total) — fine-tuned for multi-class sequence classification, exported to ONNX, and quantized with **INT8 dynamic quantization** (`onnxruntime`).
3. **Secondary SLM Candidate (if extra accuracy needed)**: `answerdotai/ModernBERT-base` (~149M) or `distilroberta-base` (~82M) quantized to INT8 ONNX, provided peak RSS stays safely under **350 MB**.

> **Why short-lived ONNX CLI beats a resident daemon here:** Because polls run every 10–15 minutes on ~10–50 new lines, loading the ~30–100 MB INT8 ONNX model, scoring the batch, writing results, and exiting takes ~1–3 seconds total and uses **0 MB RAM between runs** — eliminating long-term memory pressure on the no-swap VM.

### 5.2 Attack Taxonomy (8 Classes)
| Label | Description | Alert Routing |
| :--- | :--- | :--- |
| `benign` | Normal static site browsing, RSS reader API (`PUT`, feed sync routes), WebDAV (`PROPFIND`), ACME/Let's Encrypt, legitimate crawlers, harmless 404s | Ignored (counted in traffic stats) |
| `recon_scanner` | Generic automated scanners/fingerprinting (Censys, zgrab, random path sweeps) | Daily digest *(Immediate if status `200`/`500`)* |
| `secret_cms_probe` | Credential/config/CMS probes (`/.env`, `/.git`, `/wp-login.php`, `.php`, `appsettings.json`) | Daily digest *(Immediate if status `200`/`500`)* |
| `protocol_abuse` | Malformed HTTP, binary protocol probes (RDP `\x03\x00`, Gh0st RAT, SSH/TLS on HTTP port) | Daily digest *(Immediate if status `200`/`500`)* |
| `open_proxy_ssrf` | `CONNECT` tunnel probes, absolute-URI proxy abuse, cloud metadata SSRF probes | Daily digest *(Immediate if status `200`/`500`)* |
| `path_traversal_rce` | Directory traversal, CGI/shell exploits (`/cgi-bin/.%2e/.../bin/sh`, `/etc/passwd`, webshells) | **Immediate Telegram Alert** + Daily digest |
| `injection_sqli_xss` | SQLi, XSS, SSTI, JNDI/Log4Shell, command injection in path/query/User-Agent | **Immediate Telegram Alert** + Daily digest |
| `auth_bruteforce_abuse` | Repeated `401`/`403`/login bursts targeting authenticated APIs, WebDAV, or login endpoints | **Immediate Telegram Alert** + Daily digest |

### 5.3 Input Representation, Field-Aware Budgeting & Malformed/Oversized Handling
Each log line is parsed into explicit fields (`PATH` split from `QUERY`, plus `UA`, `METHOD`, `PROTO`, `STATUS`, `BYTES`, `REF`) and enriched with a lightweight rolling IP-window header and length/truncation metadata while stripping raw IP addresses and dates from the model input:

```text
[WIN reqs=18/60s err_rate=0.94 auth_err=0 uniq_paths=16] [META path_len=31 query_len=0 ua_len=10 trunc=0 mid_sig=0] METHOD=GET PROTO=HTTP/1.1 STATUS=400 BYTES=150 REF=none PATH=/cgi-bin/.%2e/.%2e/bin/sh QUERY=- UA=curl/8.5.0
```

* **Normalized / bucketed**: Referrer mapped to `self` (matching configured `site_domains`, e.g., `example.com`), `external`, or `none`; binary/non-ASCII sequences preserved in `\xNN` form (strong signal for `protocol_abuse`); `auth_err` tracks `401`/`403` and auth-endpoint failures in the rolling IP window.
* **Excluded from model text**: Raw source IP and timestamp (kept as structured metadata for grouping, cooldowns, and alerts).

#### Field-Aware Input Construction (Anti-Padding-Evasion)
Global end-truncation would allow an attacker to pad `PATH` or `QUERY` with benign bytes to push a malicious suffix or `User-Agent` payload (e.g., Log4Shell/Shellshock/SQLi in `UA`) past the tokenizer cutoff. To prevent field starvation and padding evasion:
* **Fixed Structural Prefix First**: Always place compact fixed-length headers (`[WIN ...]`, `[META ...]`, `METHOD`, `PROTO`, `STATUS`, `BYTES`, `REF`) at the start so they can never be crowded out.
* **Independent Per-Field Budgets (Guaranteed Fixed Slots)**: Split `PATH` and `QUERY` into separate fields and enforce **independent token budgets** for each variable-length field before final assembly (targeting `max_length=256` total tokens with zero reliance on global tail truncation):
  * Fixed metadata/window/method/status header: reserved ~45 tokens
  * `PATH`: capped independently (e.g., ≤ 70 tokens)
  * `QUERY`: capped independently (e.g., ≤ 75 tokens)
  * `UA`: capped independently (e.g., ≤ 60 tokens — always guaranteed its own slot regardless of `PATH`/`QUERY` length)
* **Head + Tail Preservation**: Whenever `PATH`, `QUERY`, or `UA` exceeds its per-field budget, preserve **both the beginning (head) and the end (tail)** joined by an explicit marker (`<head>...<TRUNC>...<tail>`), so prefix-padding cannot hide a malicious suffix.
* **Original-Length, Truncation & Omitted-Middle Signals**: Always include `path_len`, `query_len`, `ua_len`, and `trunc=1` (triggered by either per-field truncation or >16 KiB line truncation) in `[META ...]`. When middle characters are omitted during head+tail slicing, also extract a compact structural signal from the omitted middle span (e.g., `mid_sig=1` if suspicious metacharacters/encodings such as `%`, `../`, `\x`, `${`, `'`, `<script`, `union` occur in the omitted middle) so middle-padded payloads remain detectable.

#### Defensive Parsing & Resource-Bounded Handling of Malformed/Oversized Records
Because Nginx logs contain raw binary probes (`Gh0st\xAD...`, RDP, TLS ClientHello) and attackers can intentionally send multi-kilobyte URIs, null bytes, or malformed headers to trigger parser crashes or OOM on `inference-vps`:
* **Hard Per-Line Byte Cap**: Read log files in binary mode (`rb`) with a hard cap of **16 KiB per line**. Any line exceeding 16 KiB is truncated at the stream reader boundary (draining the remainder up to `\n`), tagged `trunc=1` (`line_truncated=true`), and never buffered unboundedly in RAM.
* **Lossless Safe Byte Decoding**: Decode raw bytes without ever throwing `UnicodeDecodeError` (explicitly escaping invalid UTF-8 and non-printable ASCII `0x00–0x1F`, `0x7F` as `\xNN`) so binary attack fingerprints remain intact and safe.
* **Linear-Time Parsing & Unparseable Fallback**: Avoid backtracking/ReDoS regexes. If a record fails structured Nginx parsing, emit a safe fallback record (`METHOD=<UNPARSEABLE>`, `parse_error=true`, head+tail bounded sanitized raw preview) rather than crashing or silently dropping it; track `parse_error` counts in run telemetry and allow classification under `protocol_abuse`.
* **Partial-Line & Logrotate Safety**: Never process or advance the SQLite byte offset past an incomplete (non-`\n`-terminated) trailing line at EOF. Detect rotation via `(inode, file_size < offset)` and drain any rotated previous file safely before switching to the new inode.
* **Batch & Spike Memory Bounds**: Because per-field token budgets keep every record strictly within `max_length=256` tokens, attention memory stays strictly bounded (quadratic attention capped at `L ≤ 256`). Score logs in fixed small mini-batches (`batch_size=16`–`32`) with a **per-run line cap + incremental checkpointing** (e.g., checkpoint every 500 lines) so even a sudden 100k-line traffic spike drains cleanly in bounded RAM across runs.

### 5.4 Dataset Pipeline, Session Synthesis & Family-Grouped Splits
1. **Parse & Deduplicate**: Parse all historical access lines (plus error log correlation). Cap identical normalized templates in the **training split only** so high-volume lines (`GET /`, `GET /.env`) do not drown out rarer attack structures (test distributions remain unaltered).
2. **Weak Supervision Bootstrap (Training & Silver Scale Only)**: Assign silver labels to historical training data using configurable site-profile benign allowlists (loaded from local gitignored `site_profile.yaml`) + high-precision attack regexes. **Weak-supervision labels are never treated as ground truth for primary evaluation.**
3. **Synthetic Attack & Multi-Line Session Generation**:
   * **Single-Request Payloads** (`injection_sqli_xss`, obfuscated `path_traversal_rce`, `open_proxy_ssrf`): Render diverse payloads into standard Nginx combined log format (using RFC 5737 test IPs and `example.com`) with realistic status/byte/UA distributions.
   * **Coherent Multi-Line IP Sessions** (`auth_bruteforce_abuse` and scanner bursts): Generate **complete multi-line IP sessions** rather than isolated lines — including realistic inter-arrival timestamps (fast credential stuffing, slow-and-low retries, staggered backoff), coherent User-Agents and target paths (configured auth/API/WebDAV/login paths), realistic status sequences (`401`/`403` bursts, occasional `200` compromise events), and **mixed benign + attack sessions** (simulating shared NAT/proxy IPs or legitimate browsing before/after probing). All synthetic sessions are passed through the **exact same `features.py` rolling IP-window builder** used at inference time so `reqs`, `err_rate`, `auth_err`, and `uniq_paths` match live runtime distributions.
   * **Attack-Family / Template Grouping**: Normalize every synthetic and real attack payload to its **canonical attack family/template** (e.g., CVE/exploit family, SQLi syntax family, CMS probe family, encoding pattern) and split strictly at the **family-group level** so related payload variants cannot appear in both training and any test suite.
4. **Hard Negatives**: Explicitly include realistic challenging benign traffic — normal broken-link `404`s, legitimate `PUT` & multi-segment RSS API calls, WebDAV `PROPFIND`, multi-asset page-load bursts from one IP, and benign search/RSS crawlers.
5. **Chronological Split & Three Strictly Separated Evaluation Suites**:
   * **Train**: Oldest ~10 months of real logs (silver + reviewed edge cases) + train-group synthetic payloads/sessions.
   * **Validation**: Next ~1.5 months of real logs (hyperparameter tuning & threshold calibration).
   * **Three Independent Test Suites (never pooled into a single headline metric)**:
     1. **Real-Traffic Gold Test Set *(Primary Accuracy Gate)***: A **100% manually reviewed** stratified subset (target ~1,000–2,000 real log lines) drawn strictly from the most recent ~1.5 months (zero temporal overlap, zero synthetic lines, zero unreviewed silver labels). Covers benign traffic, hard negatives, ambiguous 404s, and every real attack class observed in the held-out window.
     2. **Chronological Real-Traffic Silver Test Set *(Scale & Drift Monitor)***: The full unreviewed most recent ~1.5 months of real logs — reported separately as *silver-rule agreement* and large-scale operational FPR/volume sanity check, never conflated with Gold accuracy.
     3. **Synthetic & Unseen-Family Robustness Suite *(Generalization Gate)***: Held-out attack families/templates and held-out synthetic multi-line brute-force/burst sessions evaluated completely separately from real-traffic metrics.

### 5.5 Evaluation Gates (Before Deploying to `inference-vps`)
All three suites are reported side-by-side with **exact per-class support counts (n)** and **95% confidence intervals** (Wilson score intervals for Precision/Recall/FPR; bootstrap CIs for Macro-F1). Low-support real classes (such as real `injection_sqli_xss` where historical n ≈ 15) are flagged explicitly rather than masked inside an unweighted Macro-F1 headline.

* **Real-Traffic Gold Test Set**: Per-class Precision/Recall/F1 + 95% CIs, overall Macro-F1, and benign **False Positive Rate (FPR) < 0.2%** (targeting near **0%** for immediate-alert classes after threshold calibration).
* **Synthetic & Unseen-Family Robustness Suite**:
  * **Request-level**: Recall/Precision across held-out unseen payload families (SQLi, XSS, SSTI, JNDI, obfuscated RCE, SSRF).
  * **Adversarial Padding Sub-suite**: Explicitly test padded malicious values placed **beyond each field's truncation boundary** (long benign path + malicious query suffix; long padded query + malicious tail; long padded path + malicious `User-Agent` injection; padded `User-Agent` with malicious suffix; middle-padded payload; and >16 KiB oversized lines) and verify zero slot starvation and maintained detection recall.
  * **Session / Burst-level**: For `auth_bruteforce_abuse` and scanner bursts, evaluate **burst detection recall**, **requests-to-first-alert**, and **false-alert rate per benign IP session** (including mixed benign+attack sessions).
* **Real-Traffic Silver Test Set**: Large-scale alert volume projection (expected immediate alerts/week and digest lines/day) and disagreement audit against weak rules.
* **Resource & Latency Gate**: Benchmark on CPU with 2-thread cap (`OMP_NUM_THREADS=2`): peak RSS **≤ 350 MB**, end-to-end 100-line batch scoring **≤ 3 seconds**, and verified stability under malformed/oversized fuzz records.

---

## 6. Operational Pipeline (`web-host` → `inference-vps`)

### 6.1 Restricted SSH Log Pull (`web-host` → `inference-vps`)
* Create a dedicated unprivileged account on `web-host` (e.g., `logread`, member of the nginx log group or ACL-granted read-only access on `/var/log/nginx/`).
* Lock its `~/.ssh/authorized_keys` entry to `inference-vps`'s source IP and a restricted `ForceCommand` (e.g., `rrsync -ro /var/log/nginx` or a minimal read-only wrapper script, with `no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty`).
* `log-ai pull` runs `rsync` over SSH into `/opt/hermes/data/log-ai/logs_cache/`, then reads only **newly appended bytes** using stored `(inode, byte_offset)` checkpoints in `state.db` — cleanly handling `logrotate` rollovers without missing or duplicating lines.

### 6.2 Hermes-Driven Periodic Execution, Alerting & Trust Boundary

#### Untrusted-Input Trust Boundary (Prompt Injection, Markup Spoofing & Redaction)
Nginx request paths, query strings, User-Agents, and referrers are **100% attacker-controlled untrusted input** and must **never** be interpreted as instructions by Hermes or rendered raw into Markdown/Telegram:
* **Deterministic Alert & Digest Templates (Default)**: `log-ai` formats both Telegram immediate alerts and daily Markdown reports using **strictly deterministic Python templates**. Hermes does **not** pass raw log content into an LLM to rewrite or interpret alerts — Hermes only executes the scheduled CLI, checks safe numeric/boolean status fields (`has_immediate_alerts`, `alert_count`), and relays the pre-formatted alert file/payload verbatim.
* **Mandatory Sanitization & Redaction Pipeline** (applied before writing any alert, report, or JSON output):
  1. **Credential / Query Parameter Redaction**: Automatically scrub sensitive query keys (`token`, `key`, `api_key`, `apikey`, `auth`, `password`, `passwd`, `secret`, `session`, `jwt`, `access_token`, `sig`) and inline `Basic`/`Bearer` credential strings (`?token=[REDACTED]`) so private URLs/tokens are never leaked into synced reports or Telegram chats.
  2. **Control-Character & Bidi Stripping**: Replace ASCII control bytes (`0x00–0x1F`, `0x7F`), ANSI escape codes, and Unicode bidirectional override characters (e.g., U+202E RLO) with explicit `\xNN` / `\uNNNN` escapes.
  3. **Strict Length Caps**: Cap untrusted display fields (`path` ≤ 160 chars, `user_agent` ≤ 120 chars, `referrer` ≤ 120 chars) with an explicit `...[truncated]` suffix.
  4. **Output Escaping, Delimiting & Link Safety**: Escape Markdown / Telegram formatting metacharacters, neutralize backticks before wrapping untrusted snippets inside fenced code blocks or inline code spans, defang URLs (`hxxp://` or code-fenced), and **disable Telegram link previews** (`disable_web_page_preview` / equivalent) so attacker URLs cannot spoof previews or trigger outbound fetches.
  5. **Strict JSON Schema (Tooling Output)**: Structured JSON outputs enforce a fixed schema that separates trusted machine metadata (`alert_id`, `label`, `reason`, `confidence`, `status`, `window_reqs`) from clearly delimited, pre-sanitized untrusted data fields (`untrusted_sample_path`, `untrusted_ua`), accompanied by pre-rendered `telegram_messages` entries (`{"alert_id", "disable_web_page_preview": true, "text"}`). Log content is never concatenated into Hermes prompts or system/user instructions.

#### CLI Subcommands for Hermes Scheduled Cron Skills
1. **Periodic Poll (every 10–15 minutes)**: `log-ai run --config /opt/hermes/data/log-ai/config.yaml`
   * Pulls new log deltas from `web-host` with bounded binary line reading and logrotate-safe offset tracking.
   * Scores new lines with the INT8 ONNX model in fixed mini-batches and updates `state.db` (applying per-IP/per-class alert cooldowns, e.g., 30 minutes, to prevent Telegram spam during a burst).
   * Updates today's sanitized digest file at `/opt/hermes/data/workspace/log-ai/reports/YYYY-MM-DD.md`.
   * Writes strict-schema JSON to stdout (`status`, `new_lines_analyzed`, `parse_errors`, `has_immediate_alerts`, `alert_count`, `telegram_messages: [...]`).
   * **Hermes behavior**:
     * If `has_immediate_alerts` is `false` → silent no-op (no Telegram message).
     * If `has_immediate_alerts` is `true` → relays each pre-rendered, escaped `telegram_messages` entry verbatim to Telegram with link previews disabled (no LLM re-interpretation of attacker fields).
   * Alternatively, passing `--notify-telegram` delivers `telegram_messages` directly via the Telegram Bot API (`notifier.py`, stdlib `urllib.request`, link previews disabled) using `LOG_AI_TELEGRAM_BOT_TOKEN` and `LOG_AI_TELEGRAM_CHAT_ID` — useful for standalone cron or host `systemd` timer execution.

2. **Daily Digest (e.g., 08:00 local time)**: `log-ai digest --config /opt/hermes/data/log-ai/config.yaml --date yesterday`
   * Finalizes the sanitized `/opt/hermes/data/workspace/log-ai/reports/YYYY-MM-DD.md` (automatically synced to `dev-workstation` via Syncthing).
   * Emits a deterministic plain-text/Markdown executive summary (totals, benign vs. suspicious counts, top attacking IPs, category breakdown, count of immediate alerts — containing only aggregate counts/IPs, no raw attacker strings) for optional daily Telegram posting.

> **Deployment Check (Phase 4):** Before finalizing the `inference-vps` Ansible task, verify whether `hermes-agent`'s container image already includes `openssh-client`, `rsync`, and a compatible Python runtime to run a self-contained venv under `/opt/hermes/data/log-ai/.venv`. If the container lacks `rsync`/`ssh` or glibc compatibility for `onnxruntime`, run the pull+score script via a tiny host `systemd` timer (under the same non-root UID/GID) that writes alert JSON + daily Markdown directly into `/opt/hermes/data/log-ai/` and `/opt/hermes/data/workspace/log-ai/reports/` for Hermes to pick up.

---

## 7. Public Repository Hygiene & Anonymization Policy

Because this repository is intended for **public GitHub**, all tracked files follow strict anonymization rules from commit #1:
* **No Personal Infrastructure Details in Git**: Never commit real domain names, personal hostnames, real IP addresses, usernames, absolute home-directory paths, or links to private infrastructure repositories.
* **Synthetic Placeholders Only**: All docs, examples, and test fixtures use generic host roles (`dev-workstation`, `web-host`, `inference-vps`), RFC 2606 domains (`example.com`), and RFC 5737 documentation IP ranges (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`).
* **Externalized Site Configuration**: Real hostnames, SSH targets, and site-specific benign URL allowlists live strictly in gitignored local files (`config.yaml`, `site_profile.yaml`), with sanitized `*.example.yaml` templates checked into git.
* **Excluded Artifacts**: `.gitignore` blocks `nginx/`, `data/`, `models/`, `*.db`, `*.log`, `*.xz`, `*.onnx`, `config.yaml`, `site_profile.yaml`, `.env`, and SSH keys.
* **Automated Pre-Commit / Test Guardrail**: Support a local gitignored denylist file (`.privacy-denylist`) checked by a lightweight script/test before pushing to catch accidental leaks of private hostnames, domains, or IP addresses.

---

## 8. Repository Layout (`log-ai/`)

```text
log-ai/
├── AGENTS.md                       # Persistent agent instructions & public-repo privacy rules
├── PLAN.md                         # This project plan
├── pyproject.toml                  # Python project & dependencies (minimal runtime + [tfidf]/[train]/[dev] extras)
├── .gitignore                      # Excludes nginx/, data/, models/, *.db, local configs & secrets
├── nginx/                          # Local historical log samples (gitignored)
├── data/                           # Parsed splits, gold audit files & synthetic payloads (gitignored)
├── models/                         # Trained checkpoints & exported INT8 ONNX bundles (gitignored)
├── src/
│   └── log_ai/
│       ├── config.py               # Runtime YAML configuration schema & loader
│       ├── site_profile.py         # Site-specific benign route & domain profile loader
│       ├── parser.py               # Defensive Nginx access/error log parser & normalizer
│       ├── features.py             # Rolling IP-window builder & field-aware token-budgeted formatter
│       ├── labeling.py             # Weak supervision & attack-family/template grouping
│       ├── synthesis.py            # Single-request, adversarial-padding & multi-line session synthesizer
│       ├── dataset.py              # Chronological split builder & Gold audit candidate exporter
│       ├── gold_review.py          # Interactive grouped-template CLI (`log-ai-gold-review`)
│       ├── train_baseline.py       # TF-IDF + LogisticRegression / LightGBM benchmark
│       ├── train_slm.py            # Encoder SLM fine-tuning & threshold calibration
│       ├── export_onnx.py          # HF checkpoint to quantized INT8 ONNX bundle exporter
│       ├── evaluate.py             # Separated Gold/Silver/Synthetic evaluation with 95% CIs
│       ├── benchmark.py            # INT8 ONNX suite evaluation & CPU latency/RSS memory gate runner
│       ├── infer.py                # Lightweight INT8 ONNX runtime inference engine
│       ├── classifier.py           # Decoupled inference backend factory (`onnx` / `tfidf`)
│       ├── state.py                # SQLite cursor (logrotate-safe), IP windows & alert cooldowns
│       ├── puller.py               # Restricted SSH/rsync incremental log fetcher
│       ├── reporter.py             # Sanitizer, redactor, deterministic Telegram & Markdown templates
│       ├── notifier.py             # Stdlib Telegram Bot API notifier (`--notify-telegram`)
│       ├── trends.py               # Daily Markdown digest parser & offline HTML/JSON/CSV trends visualizer
│       ├── privacy.py              # Public-GitHub anonymization & `.privacy-denylist` scanner (`log-ai-privacy-check`)
│       └── cli.py                  # Entrypoint (`log-ai run`, `log-ai digest`, `log-ai score-file`, `log-ai trends`)
├── tests/                          # Unit & integration tests (RFC 5737 IPs & example.com only)
└── deploy/
    ├── config.example.yaml         # Sample runtime configuration (anonymized)
    ├── site_profile.example.yaml   # Sample benign route & domain profile (anonymized)
    ├── hermes-skill/               # Hermes cron skill prompt & instructions
    └── ansible/                    # Generic reference Ansible tasks for web-host & inference-vps
```

---

## 9. Phased Implementation Roadmap

1. **Phase 0 — Repo Bootstrap & Privacy Guardrails (on `dev-workstation`)**
   * Initialize `pyproject.toml`, `.gitignore`, `site_profile.example.yaml`, `pytest` harness, and optional `.privacy-denylist` check.
   * Confirm Python packages (`torch`, `transformers`, `datasets`, `onnxruntime`, `scikit-learn`, `lightgbm`, `pytest`).
2. **Phase 1 — Defensive Parser, Field-Aware Features & Separated Datasets (on `dev-workstation`)**
   * Implement `parser.py` (16 KiB line cap, lossless binary/UTF-8 handling, `PATH`/`QUERY` separation, unparseable fallback, fuzz-tested) and `features.py` (rolling IP window with `reqs`, `err_rate`, `auth_err`, `uniq_paths`; independent per-field token budgets with head+tail preservation, original-length/`trunc` metadata, and omitted-middle anomaly signal) verified against the local historical corpus.
   * Build `labeling.py`: weak-supervision bootstrap (reading benign routes from local `site_profile.yaml`), attack-family/template grouping, single-request synthetic payloads (including padded-boundary adversarial variants), **multi-line synthetic brute-force/burst sessions** (including mixed benign+attack sessions), and hard benign negatives.
   * Produce chronological `train` / `val` / `silver_test` splits, a **100% manually reviewed Real-Traffic Gold Test Set** (~1,000–2,000 stratified real lines from the held-out window), and a **separate Synthetic & Unseen-Family Robustness Suite** (including adversarial padding cases).
3. **Phase 2 — Baseline & INT8 ONNX SLM Training (on `dev-workstation`)**
   * Train TF-IDF classical baseline and record benchmark metrics across all three separated suites.
   * Fine-tune candidate encoder SLM (`DeBERTa-v3-xsmall` / `MiniLM-L6-v2`) with local GPU acceleration, calibrate thresholds, and export quantized INT8 ONNX bundle.
   * Verify all evaluation gates separately on Real Gold, Synthetic/Unseen Robustness (request-level, adversarial-padding, and session/burst-level), and Real Silver — reporting exact class support (n), 95% confidence intervals, CPU latency, and peak RSS ≤ 350 MB.
4. **Phase 3 — Production CLI, Trust-Boundary Sanitization & Local Dry Run (on `dev-workstation`)**
   * Implement `infer.py` (field-aware token budgeting + bounded mini-batches), `state.py` (logrotate-safe checkpoints + per-run spike caps + cooldowns), `puller.py`, `reporter.py` (deterministic templates, query/token redaction, control/bidi stripping, Markdown/Telegram escaping, strict JSON schema), and `cli.py`.
   * Run full end-to-end replay against recent local Nginx log files, inspecting rendered Telegram alerts and daily Markdown digests.
   * Add unit tests (using RFC 5737 IPs and `example.com`) covering padded malicious values beyond every field/line truncation boundary (path, query, UA, and >16 KiB lines), invalid UTF-8/binary probes, prompt-injection & Markdown-spoofing payloads, sensitive query redaction, logrotate inode changes, alert cooldowns, and `200`/`500` severity escalation.
5. **Phase 4 — Deployment (`web-host` + `inference-vps`)**
   * **Hard Pre-Phase 4 Release Gate (Mandatory Before Enabling Live Telegram Alerts):**
     1. Complete 100% manual review of `data/gold_audit_candidates.jsonl` → `data/real_gold_test.parquet`.
     2. Resolve the `0.0463` Immediate-Alert FPR observed on the frozen Phase 3 development ONNX bundle (rebalance padded benign-vs-attack training ratios and/or benchmark a case-sensitive encoder backbone), verifying Immediate-Alert FPR near `0%` and Benign FPR `< 0.2%` on the Real-Traffic Gold Test Set — or temporarily select `model.backend: "tfidf"` (`0.00%` Immediate-Alert FPR baseline) via config swap until the rebalanced ONNX model clears the gate.
   * Prepare generic Ansible reference tasks for `web-host` (read-only `logread` SSH user + `ForceCommand`) and `inference-vps` (deploy CLI + INT8 ONNX bundle + local `config.yaml` / `site_profile.yaml` to `/opt/hermes/data/log-ai/`).
   * Configure Hermes scheduled cron skill to run `log-ai run` every 10–15 minutes and `log-ai digest` daily.
   * Verify live RAM headroom on `inference-vps` and Syncthing delivery of daily reports to `dev-workstation`.
6. **Phase 5 — Tuning & Retraining Loop**
   * Review the first 1–2 weeks of daily digests and Telegram alerts on `dev-workstation`.
   * Feed any false positives or missed patterns back into the local labeled dataset, retrain on `dev-workstation`, and ship updated ONNX weights.
