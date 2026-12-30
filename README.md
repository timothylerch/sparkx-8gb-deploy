# sparkx-8gb-deploy

![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![VRAM: 8 GB class](https://img.shields.io/badge/VRAM-8%20GB%20class-blue.svg)
![Context: 160K](https://img.shields.io/badge/context-160K-informational.svg)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-informational.svg)
![Engine: llama.cpp ≥ v2.36](https://img.shields.io/badge/llama.cpp-%E2%89%A5%20v2.36-informational.svg)

**Production deployment runbook for serving Spark-X2.5-4B on an 8 GB NVIDIA GPU at 160K context, fully VRAM-resident.** Q6_K weights + q8_0 KV cache, verified at 7,629 MiB on an RTX 3070 — plus a 1M-context fallback that keeps KV in host RAM.

## What this is

A self-contained runbook for a real production deploy of Spark-X2.5-4B (`spark2_5` architecture, 4B, 1M native context) with `llama.cpp` on 8 GB-class NVIDIA hardware: the exact config, a systemd unit, a verification ladder, and ongoing monitoring. Every benchmark number in this README was measured on an RTX 3070 (driver 580.x, llama.cpp v2.36.0 CUDA) — the only 8 GB card tested — and the config is expected to transfer to other 8 GB CUDA-12 cards with per-card re-measurement.

It also covers the failure mode that makes a small-VRAM deploy silently wrong: `llama.cpp`'s memory fitter quietly keeping KV/compute in host RAM while `/health` stays green and decode collapses ~4×. The watchdog exists to catch exactly that.

> **Naming:** the repo is `sparkx-8gb-deploy`; the Hermes skill inside `SKILL.md` is `spark-x2-5-8gb-deploy`. Same artifact, two names.

`SKILL.md` is the single source of truth — full runbook, flag-by-flag rationale, benchmark records, and the R&D log. `scripts/` holds three standalone, env-configurable tools with no Hermes dependency.

## Verified production configuration

| Parameter | Value |
|---|---|
| Model | Spark-X2.5-4B Q6_K — `Spark-X2.5-4B-Q6_K.gguf`, **3,379,171,392 bytes**, sha256 prefix `7293e990` |
| Source | `abenzerps/Spark-X2.5-4B-GGUF` on Hugging Face (public, no token) |
| Context | **160K** (`-c 163840`) — 164K+ OOMs at load on 8 GB with these weights |
| KV cache | q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) — ≈9 KiB/token vs 44 for f16 |
| Residency | Fully VRAM-resident — **7,629 MiB measured** (`-ngl 99 --fit off`) |
| Endpoint | `http://127.0.0.1:1235/v1`, model id `spark-160k` |
| Load time | ~60–120 s including mmap warm |

**Why it fits:** Q6_K weights 3.38 GB + q8_0 KV ≈ 9 KiB/token (160K → ~1.44 GB) + FA/CUDA overhead ~1.5–2.3 GB → 7,629 MiB measured on the 3070. If the unit OOMs at load on another card: `-ub 1024` → `-ub 512` first (shrinks the prompt compute buffer); still OOM → `-c 131072`, then `-c 98304`.

**1M-context caveat:** the 1M fallback is *not* a VRAM-resident config. It keeps weights on the GPU (4.35 GB, Q8_0) and moves the entire KV to host RAM (~9.2 GB for the full 1M q8_0 KV; ~20–23 GB of 27 GB system RAM at full load) in exchange for ~13 t/s. See [1M-context fallback](#1m-context-fallback--kv-in-host-ram).

## Hardware compatibility tiers (NVIDIA 8 GB, Linux)

| Tier | Cards | Verdict |
|---|---|---|
| **Ampere / Ada / Hopper-class** | RTX 3060 12G–3090, 4060 Ti 8G, RTX 4000 SFF Ada, A-series | Full recipe — **verified only on the RTX 3070**; same-arch siblings expected to work with per-card re-measurement. FA2 kernels handle q8_0 KV natively. |
| **Turing** | RTX 2070/2080 8G, T4 | Full recipe expected; FA uses the older WMMA kernel path — if q8_0 KV + FA behaves oddly, fall back to f16 KV at 64K (drop `-fa on`/`-ctk`/`-ctv`, `-c 65536`). |
| **Pascal** | GTX 1070/1080/1080 Ti (sm_61) | **Do NOT use this recipe.** No flash-attn ⇒ no q8_0 KV. Use Q8_0 weights + f16 KV: `-c 65536 -ngl 99 --fit off` with `-fa`/`-ctk`/`-ctv` dropped (4.35 + 2.9 GB ≈ fits), or Q6_K + f16 KV at `-c 98304` (tight; 64K is the safe number). |
| **AMD** | RX 7600 etc. | Out of scope; Vulkan/HIP paths exist but are unverified here. |

Decode t/s scales with memory bandwidth (448 GB/s on the 3070 vs 296 on a 2080, 504 on 4070-class; Ada 4060 Ti ≈ 288 GB/s → expect ~65% of the 3070 numbers). Re-derive your own baselines rather than trusting the 3070 figures.

## Requirements

- **Linux with `systemd --user`** (Linux-only by design; the llama-server flags are identical on Windows/macOS but unit files, journald checks, and the takeover script are not)
- **NVIDIA GPU, 8 GB VRAM, driver ≥ 525** (`nvidia-smi` must print a table)
- **`llama.cpp` ≥ v2.36 with CUDA** — `spark2_5` is not in v2.34/stable; `unknown model architecture` is a *runtime-version* error, not a model-file error. Engine used for verification: LM Studio's bundled beta `llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.36.0` (or a `...-cuda-cu12...amd64` tarball from ggml-org/llama.cpp releases)
- **≥ 8 GB system RAM** (27 GB only for the 1M RAM-KV fallback). Watch for a hidden cgroup cap (~5–6 GB) on agent/worker shells — OOM-kills at load while system RAM looks idle; escape with `MemoryMax=infinity`
- **~3.4 GB disk** for the Q6_K GGUF (+4.4 GB if keeping the Q8_0 fallback)
- **`wget`/`curl` and `python3`** (for the needle test)
- **Exclusive-ish GPU access at load time** — close other GPU-heavy processes or preflight with `scripts/gpu_takeover.sh`

## Quick start

### 0. Preflight — clear the GPU (optional)

Copy `scripts/gpu_takeover.sh` wherever you like (`~/.local/bin/` is the convention used below), `chmod +x`, and point the unit's `ExecStartPre=` at it — or skip it entirely on a headless box nothing else touches. It kills non-allowlisted PIDs holding `/dev/nvidia*`, drops page cache, cycles swap, and waits for a free-MiB target. Tunables: `TARGET_FREE_MIB` (default 7500), `TIMEOUT` (default 90 s), `ALLOWLIST_REGEX`. Runs unprivileged when your user can already read `/dev/nvidia*`; full power needs `sudo -n` (NOPASSWD) or root. Idle compositing ~100–300 MiB is survivable; >500 MiB is not. If LM Studio is running: `lms unload --all` first — its node holds ~2–4 GB.

### 1. Get the model

```bash
mkdir -p ~/.lmstudio/models/abenzerps/Spark-X2.5-4B-GGUF
cd ~/.lmstudio/models/abenzerps/Spark-X2.5-4B-GGUF
wget -c https://huggingface.co/abenzerps/Spark-X2.5-4B-GGUF/resolve/main/Spark-X2.5-4B-Q6_K.gguf
stat -c %s Spark-X2.5-4B-Q6_K.gguf   # must equal 3379171392
```

Use resumable `wget -c` / `curl -L -C - --retry 15 --retry-all-errors` on `/resolve/main/<file>.gguf`, then verify sha256 against the `?blobs=true` API manifest or the HEAD `x-linked-etag`. Do **not** deploy through LM Studio's load pipeline — its memory guardrail assumes f16 KV and refuses 160K. `XHToken/Spark-X2.5-4B-GGUF` is the upstream release but hosts **no Q6_K** (the Q6_K URL 404s), so it is not a substitute.

### 2. Install the systemd unit

Write `~/.config/systemd/user/spark160k.service` (adjust the `%h/...` paths to where the engine and script live):

```ini
[Unit]
Description=Spark-X2.5-4B Q6_K - llama-server, 160K ctx, q8_0 KV resident in VRAM
After=network-online.target

[Service]
Type=simple
TimeoutStartSec=300
ExecStartPre=%h/.local/bin/gpu_takeover.sh    # optional preflight; omit on headless boxes
ExecStart=/path/to/llama.cpp-...-2.36.0/llama-server \
  -m %h/.lmstudio/models/abenzerps/Spark-X2.5-4B-GGUF/Spark-X2.5-4B-Q6_K.gguf \
  --alias spark-160k \
  --jinja \
  -c 163840 -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -np 1 -ub 1024 \
  --fit off \
  --reasoning-budget 4000 \
  --host 127.0.0.1 --port 1235
Restart=on-failure
RestartSec=10
MemoryMax=infinity
TimeoutStopSec=30

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now spark160k
loginctl enable-linger $USER   # survive reboot without login
```

### Every flag is load-bearing

| Flag | Why |
|---|---|
| `-c 163840` | 160K window; 164K+ OOMs at load on 8 GB with these weights |
| `-ngl 99` **+ `--fit off`** | **Mandatory as a pair.** Omit `-ngl 99` and llama.cpp's memory fitter silently keeps KV/compute in host RAM — health stays green, decode collapses ~4× (measured 12.1 vs 52.3 t/s @60K, same model+binary). Set `-ngl 99` manually and the fitter must be switched off anyway. |
| `-ctk q8_0 -ctv q8_0 -fa on` | q8_0 KV ≈ halves KV bytes (~9 KiB/token vs 44 f16) — this is what buys 160K instead of 64K. Requires flash-attn. In VRAM it matches f16 at equal depth. |
| `-np 1 -ub 1024` | Single slot; `-ub 2048` at ≥128K ctx crashes on an oversized compute buffer at load. At ≤64K, `-ub 2048` is free and prefill 2–4× faster. |
| `--jinja` | Native chat template. |
| `--reasoning-budget 4000` | Force-terminates CoT rambling; without it long docs return `content:null, finish_reason:length`. |
| `--alias spark-160k` | Clean served id — what users type in `/model`. |
| no `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | Want a hard OOM at load, not a silent RAM spill. (The 1M fallback deliberately sets it.) |

## Verification ladder (cheap → expensive)

1. **Health:**
   ```bash
   curl -s http://127.0.0.1:1235/health   # {"status":"ok"}
   ```
   Load takes ~60–120 s including mmap warm; `systemctl is-active` can transiently read `inactive` right after start — re-poll.
2. **VRAM residency** — record your card's idle number; it becomes the watchdog floor:
   ```bash
   nvidia-smi --query-gpu=memory.used --format=csv,noheader
   ```
   Expect **≈7,629 MiB on the 3070**. Much less than the budget = something spilled; re-check the flag pair.
3. **Termination smoke test:** `17*23` → `391` with `finish_reason: stop`. Fit ≠ usable. `content:null` / `length` ⇒ missing reasoning budget.
4. **Needle test at increasing depth (60K → 120K → 155K):**
   ```bash
   python3 scripts/needle_test.py 1235 spark-160k 60000 120000 155000
   ```
   Plants `ALPHA-4291.` near the end of synthetic filler, greps **both** `content` and `reasoning_content`, and reports the server's own `timings` rates. Read decode from `timings.predicted_per_second`, never from wall-clock warm re-runs: an interleaved request on a busy endpoint busts the prefix cache and measures re-prefill, not decode (measured trap: ~4.5 t/s warm-read fake-out vs the server-reported true rate at the same depth). Payloads stay ≲890 KB because llama-server caps bodies at 1,048,576 B with a **silent HTTP 413** (empty body, <0.1 s). Single-slot servers (`-np 1`) queue — a call blocks until the running generation finishes.

## Measured performance — RTX 3070 baselines

Q6_K + q8_0 KV @ 160K, one slot:

| Depth | Decode |
|---|---|
| short-ctx | **85.0 t/s** |
| 60K | 58.9 t/s |
| 100K | 47.9 t/s |
| 140K | 40.2 t/s |
| prefill | 1700–3500 t/s |

GPU mem-BW util ~91% / ~205 W during decode. **These are baselines to re-measure, not expectations** — decode scales with memory bandwidth, so the ratios should hold on other 8 GB cards even though the absolute numbers are 3070-only.

Diagnostic signature of fitter offload: health `ok`, VRAM MiB nearly normal, but util ~45% / ~128 W during decode. Always watch utilization/power, not just `memory.used`.

## 1M-context fallback — KV in host RAM

For rare whole-book ingestion jobs where ~13 t/s is fine. Same engine, but the **Q8_0 weights** (from `XHToken/Spark-X2.5-4B-GGUF`, 4,375,021,152 B, sha256 `5c2c3c19…`) plus two extra tricks: `-nkvo` (no KV offload → entire KV lives in host RAM, GPU holds weights only) and `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (oversized compute buffers spill to RAM instead of OOM). Hybrid-SWA makes it affordable: 3 of 4 layers ring-buffer a 512-token window, every 4th layer global → **~9.2 GB RAM for the full 1M q8_0 KV** (LM Studio's naive f16 estimate says 48.8–61.6 GB — wrong for hybrid SWA).

```bash
systemd-run --user --collect --unit=sparkq8b \
  -p MemoryMax=infinity \
  -p Environment=GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 \
  <engine>/llama-server -m <model>-Q8_0.gguf \
    --jinja -c 1048576 -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -nkvo -np 1 -ub 1024 -fit off \
    --reasoning-budget 4000 --host 127.0.0.1 --port 1236
```

**Measured 1M footprints (RTX 3070, Q8_0, q8_0 KV, one slot):** weights 4.35 GB VRAM (37/37 layers on GPU); GPU total ~6.5 GB of 8; KV ~9.2 GB host RAM; system RAM ~20–23 GB of 27 at full load. Use a **fresh unit name per attempt** (`--collect` wipes transient units on stop; a stuck failed name: `systemctl --user reset-failed <unit>`). Host RAM holds exactly one 1M-KV server — test quant ladders sequentially, stopping the previous unit first.

Verified: needle recalled from 122K tokens — it surfaced in `reasoning_content` mid-thought while `content` was empty at `max_tokens=2000` (bump the budget: reasoning models think for thousands of tokens before answering); prefill of 122K ≈ 8.8 min (~230 t/s). True 1M-token *requests* can't traverse the 1 MiB HTTP body cap regardless — chunk retrieval client-side.

## Ongoing monitoring

`scripts/spark_watchdog.sh` guards against the silent-offload class of bug. It checks, in severity order:

1. unit `MainPID` alive → CRIT
2. journal `offloaded X/Y to GPU` with X < Y → CRIT (layer spill)
3. journal `exceeds physical memory` / `try_allocate` → CRIT (forced fit)
4. `nvidia-smi` used MiB below floor → CRIT (weights/KV migrated to RAM) — the primary detector
5. `/health` != ok → CRIT
6. unit cgroup swap > 100 MiB → WARN (host RAM pressure)

Journal scans are scoped to the unit's **current run** (`ActiveEnterTimestamp`), so a transient spill from an earlier auto-restarted startup can't false-fire alerts under `Restart=on-failure`. It alerts **only on state change** — silent when healthy; empty stdout means "nothing to report". Run every **10–15 minutes** from cron or a systemd timer.

Configuration via env: `UNIT` (default `spark160k.service`), `PORT` (default `1235`), `MIN_VRAM_MIB` (default `7200` = 7,629 measured minus headroom; on other cards, set ~10% below your measured idle residency), `LOG` / `STATE` (default under `~/.local/state/spark_watchdog/`).

## Using this as an agent skill

The repo doubles as a Hermes skill (`SKILL.md`, frontmatter name `spark-x2-5-8gb-deploy`). Install it in your agent's skill directory (e.g. `~/.hermes/skills/`) or hand `SKILL.md` over directly, then ask for the outcome — deploy Spark-X2.5-4B on an 8 GB-class GPU, replicate this production config elsewhere, diagnose a `llama-server` returning single-digit t/s at long context or refusing windows above 64K, or challenge a serving tool that refuses the model as "won't fit". The scripts are plain bash/python with env-var configuration and no Hermes dependency, so they work standalone.

## Repo layout

| Path | What it is |
|---|---|
| `README.md` | This file — front door, verified numbers, quick start |
| `SKILL.md` | Full runbook (single source of truth): flag rationale, verification ladder, hardware tiers, 1M fallback, R&D record |
| `scripts/gpu_takeover.sh` | Preflight VRAM reclaim: kills non-allowlisted GPU holders, drops page cache, cycles swap, waits for a free-MiB target |
| `scripts/needle_test.py` | Deep-context recall + decode benchmark against a running llama-server |
| `scripts/spark_watchdog.sh` | Silent-offload detector for the running unit |
| `LICENSE` | MIT |

## Troubleshooting

| Symptom | Where to look in `SKILL.md` |
|---|---|
| `unknown model architecture` | Step 0 — engine must be ≥ v2.36 |
| Health green, VRAM looks fine, decode collapses ~4× | Step 2 flag table (`-ngl 99` + `--fit off`); Watchdog section |
| `content: null`, `finish_reason: length` | Step 2 — missing `--reasoning-budget 4000`; read `reasoning_content` first |
| Request fails in <0.1 s with empty body (HTTP 413) | Step 3 — 1 MiB HTTP body cap; keep payloads ≲890 KB |
| OOM at load | Step 0/2 — `-ub 1024` → `-ub 512`, then `-c 131072` → `-c 98304` |
| Serving tool says "won't fit" | "GGUF metadata: check before believing it won't fit" |
| Other edge cases | "Other traps" section |

## License

MIT — see `LICENSE`. The runbook and scripts ship under MIT; the model weights and `llama.cpp` binaries referenced here remain under their own respective licenses.
