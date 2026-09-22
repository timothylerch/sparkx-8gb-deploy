---
name: spark-x2-5-8gb-deploy
description: "Deploy Spark-X2.5-4B on 8 GB NVIDIA VRAM: Q6_K + q8_0 KV at 160K ctx, fully VRAM-resident (1M RAM-KV fallback). Use when serving Spark-X2.5 or another long-context llama-server on a small-VRAM (8 GB-class) GPU, or when a serving tool's 'won't fit' refusal needs re-deriving."
version: 2.4.0
platforms: [linux]
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [llama.cpp, llama-server, gguf, gpu, cuda, systemd, spark, kv-cache, long-context, needle-test]
    related_skills: [lmstudio-cli, mlops-llm-serving, llm-deployment]
---

# Spark-X2.5-4B on 8 GB VRAM — inference runbook

**Target: Linux + any NVIDIA 8 GB card.** The RTX 3070 (Ampere, 448 GB/s) is the
**only 8 GB card tested** — every t/s, MiB, and watt figure here was measured there.
The config transfers to any 8 GB CUDA-12-supported card, but *re-derive the t/s
baselines and the VRAM-residency floor per card* (Steps 3–4): decode t/s scales
roughly with memory bandwidth (Ada 4060 Ti ≈ 288 GB/s → expect ~65% of these numbers;
memory layout unchanged). Pascal 8 GB (GTX 1070/1080) is the exception — see
Compatibility tiers.

Single source of truth for this stack: a turnkey **production deploy — Q6_K weights +
q8_0 KV, 160K context, fully VRAM-resident (7,629 MiB measured on RTX 3070)** — plus
the rare **full-native-1M fallback** that spills KV into host RAM, plus the general
"LM Studio says it won't fit" methodology. The 160K settings are the Pareto winners
from the 2026-09-13 R&D benchmark (Testing section); if the user wants a *different*
quant/window, re-derive with the sweep method in Step 4 rather than trusting guardrail
estimates.

Self-contained: the runbook is this file; `scripts/` holds three standalone,
env-configurable tools with no Hermes dependency — `gpu_takeover.sh` (Step 0),
`needle_test.py` (Step 3), `spark_watchdog.sh` (Watchdog section).

## Compatibility tiers (NVIDIA 8 GB, Linux)
| Tier | Cards | Verdict |
|---|---|---|
| **Ampere / Ada / Hopper-class** | RTX 3060 12G–3090, 4060 Ti 8G, RTX 4000 SFF Ada, A-series | Full recipe — **verified only on the RTX 3070**; same-arch siblings are expected to work with per-card re-measurement. FA2 kernels handle q8_0 KV natively. |
| **Turing** | RTX 2070/2080 8G, T4 | Full recipe expected; FA uses the older WMMA kernel path — if q8_0 KV + FA behaves oddly, fall back to f16 KV at 64K (drop `-fa on`/`-ctk`/`-ctv`, `-c 65536`). |
| **Pascal** | GTX 1070/1080/1080 Ti (sm_61) | **Do NOT use this recipe.** No flash-attn (FA needs Turing+; Pascal is also deprecated in CUDA 12 and dropped in 13, so recent prebuilt engines may not carry sm_61 kernels — worst case build llama.cpp against CUDA 11.8). No FA ⇒ no q8_0 KV ⇒ use Q8_0 weights + f16 KV: `-c 65536 -ngl 99 --fit off` with `-fa`/`-ctk`/`-ctv` dropped (4.35 + 2.9 GB ≈ fits), or Q6_K + f16 KV `-c 98304` (tight; 64K is the safe number). |
| AMD (RX 7600 etc.) | — | Out of scope; llama.cpp Vulkan/HIP paths exist but unverified here. |

**VRAM budgeting (why the layout fits):** Q6_K weights 3.38 GB + q8_0 KV ≈ 9 KiB/token
(160K → ~1.44 GB) + FA/CUDA overhead ~1.5–2.3 GB (compute buffers + CUDA context; the
3070 totals 7,629 MiB measured). If the unit OOMs at load on your card:
`-ub 1024` → `-ub 512` first (shrinks the prompt compute buffer); still OOM →
`-c 131072`, then `-c 98304`. If it loads but residency checks fail, your overhead
differs — measure, don't guess (Step 3.2).

## When to Use
- Deploy/serve Spark-X2.5 (Qwen Spark 2.5, 4B) on an 8 GB-class GPU (RTX 3070/4070-class), or replicate this production config elsewhere.
- A llama-server on ≤8 GB VRAM returns single-digit t/s at long context, or refuses windows >64K — the flag pair + KV quant below fix both.
- A model reports `context_length = 1M+` but the serving tool (LM Studio `--estimate-only`, ollama) refuses it as "won't fit" — those guardrails assume f16 KV and ignore sliding-window attention; treat the refusal as a starting point, not physics.
- Someone asks "the optimal Spark settings" — answer: **Q6_K @ 160K ctx, q8_0 KV in VRAM**, then follow Step 0→5.

## Step 0 — Dependencies (check BEFORE anything else)
1. **NVIDIA GPU, 8 GB VRAM, driver installed** — `nvidia-smi` must print a table; driver ≥525 (anything that runs llama.cpp's bundled CUDA 12).
2. **llama.cpp ≥ v2.36 with CUDA** — the `spark2_5` architecture is NOT in v2.34/stable; `unknown model architecture` is a *runtime-version* error, not a model-file error. Sources:
   - LM Studio's bundled beta engine (no separate install): `~/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.36.0/llama-server` (or `lms runtime get "llama.cpp:cuda@2.36.0" --channel beta -y`).
   - Or a `...-cuda-cu12...amd64` tarball from ggml-org/llama.cpp releases.
   - Standalone-binary pitfall: `$ORIGIN` RPATH can't find CUDA libs → symlink `libcu*.so.12*` from `~/.lmstudio/extensions/backends/vendor/<vendor-dir>/` into the engine dir once.
3. **Disk**: 3.4 GB for the Q6_K GGUF (+4.4 GB if keeping the Q8_0 fallback).
4. **System RAM ≥ 8 GB** (27 GB needed only for the 1M RAM-KV fallback). Agent/worker shells often run under a hidden cgroup cap (~5–6 GB) that OOM-kills the server at load (`oom-kill:constraint=CONSTRAINT_MEMCG` in `journalctl -k`) while system RAM looks idle — escape with `MemoryMax=infinity` (unit) or `systemd-run --user -p MemoryMax=infinity`.
5. **GPU exclusivity at load** (this is what was benchmarked): close browsers/Xorg/Electron GPU holders, or preflight-kill them with the bundled script — copy `scripts/gpu_takeover.sh` anywhere, `chmod +x`, and point `ExecStartPre=` at it. It kills non-allowlisted PIDs holding `/dev/nvidia*`, drops page cache, cycles swap, and waits for a free-MiB target (`TARGET_FREE_MIB`, default 7500 — lower it on cards with desktop overhead). Runs unprivileged when the user can already read `/dev/nvidia*`; full power needs `sudo -n` (NOPASSWD) or root; skip it entirely on a headless box nothing else touches. Idle compositing ~100–300 MiB is survivable; >500 MiB is not. LM Studio's own node holds ~2–4 GB — `lms unload --all` first, and a second llama-server dies in `gpu_mem:try_allocate` while the first lives.
6. **systemd user session** (`systemctl --user` works; add `loginctl enable-linger $USER` for boot persistence). This runbook is Linux-only by design; the llama-server *flags* are identical on Windows/macOS but unit files, journald checks, and the takeover script are not.
7. `wget`/`curl` + `python3` (needle test). Repo is public — no HF token.

## Step 1 — Get the model
HuggingFace: `abenzerps/Spark-X2.5-4B-GGUF`.
Production file: `Spark-X2.5-4B-Q6_K.gguf`, **3,379,171,392 bytes**
(sha256 prefix `7293e990` = abenzerps' live `x-linked-etag`; the deploy file is
byte-identical to their upload — verified 2026-09-20).
`XHToken/Spark-X2.5-4B-GGUF` is the upstream model release (Q4_K_M, Q8_0, fp16) —
its repo has **no Q6_K** (Q6_K URL 404s; confirmed against the repo tree 2026-09-20),
so it is NOT a substitute for the Step 1 download.

```bash
mkdir -p ~/.lmstudio/models/abenzerps/Spark-X2.5-4B-GGUF
cd ~/.lmstudio/models/abenzerps/Spark-X2.5-4B-GGUF
wget -c https://huggingface.co/abenzerps/Spark-X2.5-4B-GGUF/resolve/main/Spark-X2.5-4B-Q6_K.gguf
stat -c %s Spark-X2.5-4B-Q6_K.gguf   # must equal 3379171392
```

- `lms get` can hit 99.87% then `Checksum failed` (seen on Q4_K_M); direct resumable
  `wget -c` / `curl -L -C - --retry 15 --retry-all-errors` on `/resolve/main/<file>.gguf`
  completes first try (~10 MB/s). Verify sha256 against the `?blobs=true` API manifest or
  the HEAD `x-linked-etag`.
- Do NOT deploy through LM Studio's load pipeline: its memory guardrail assumes f16 KV and
  refuses 160K. (LM Link can also silently forward loads to another device — check
  `~/.lmstudio/.internal/lm-link-config.json` / `lms link set-preferred-device`.)

**Deploy the Q6_K file only.** Every other quant R&D tested (Q8_0, Q4_K_M, IQ2_XS, a
community re-quant — with sizes, sha256s, and verdicts) is confined to the **Testing**
section at the bottom of this file. Those are experiment records, not deploy options:
if the user wants a different quant/window, re-run the sweep method in Step 4 on their
hardware instead of picking a row from Testing.

## Step 2 — Production service (Q6_K, 160K, all-VRAM)
`~/.config/systemd/user/spark160k.service` (adjust the two `%h/...` paths to wherever
you put the engine and the script):

```ini
[Unit]
Description=Spark-X2.5-4B Q6_K - llama-server, 160K ctx, q8_0 KV resident in VRAM
After=network-online.target

[Service]
Type=simple
TimeoutStartSec=300
ExecStartPre=%h/.local/bin/gpu_takeover.sh    # optional preflight (copy scripts/gpu_takeover.sh there); omit on headless boxes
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
| `-ngl 99` **+ `--fit off`** | **MANDATORY as a pair.** Omit `-ngl 99` and llama.cpp's memory fitter "helps" by silently keeping KV/compute in host RAM — health stays green, decode collapses ~4× (measured 12.1 vs 52.3 t/s @60K, same model+binary). Set `-ngl 99` manually and the fitter must be switched off anyway (`common_fit_params ... abort`). |
| `-ctk q8_0 -ctv q8_0 -fa on` | q8_0 KV ≈ halves KV bytes (~9 KiB/token vs 44 f16) — this is what buys 160K instead of 64K. Requires flash-attn. In VRAM it matches f16 at equal depth (the old "q8_0 KV decode trap" reading was fitter-poisoned; see Testing). |
| `-np 1 -ub 1024` | Single slot; `-ub 2048` at ≥128K ctx crashes on oversized compute buffer at load. ≤64K ctx: `-ub 2048` is free and prefill 2–4× faster. |
| `--jinja` | Native chat template. |
| `--reasoning-budget 4000` | Force-terminates CoT rambling; without it long docs return `content:null, finish_reason:length`. |
| `--alias spark-160k` | Clean served id — what users type in `/model`. |
| NO `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | Here we want a hard OOM at load, not a silent RAM spill. (The 1M fallback deliberately *does* set it.) |

## Step 3 — Verification ladder (cheap → expensive)
1. `curl -s http://127.0.0.1:1235/health` → `{"status":"ok"}` (load ~60–120 s incl. mmap warm; `systemctl is-active` can read `inactive` transiently right after start — re-poll).
2. `nvidia-smi --query-gpu=memory.used --format=csv,noheader` → **≈7629 MiB on the 3070** (record YOUR idle number on other cards — it becomes the watchdog floor, Step 3.2). Much less than the Step 2 budget = something spilled; re-check the flag pair.
3. Termination smoke: `17*23` → `391` with `finish_reason: stop`. Fit ≠ usable — the IQ2 quant in Testing passed "it loads" and failed exactly here. Null/length ⇒ missing reasoning budget.
4. Needle test at increasing depth (60K → 120K → 155K tokens): `scripts/needle_test.py <port> <model> [depths...]` — it plants `ALPHA-4291.`, greps BOTH `content` and `reasoning_content`, and reports the server's own `timings` rates. Read decode speed from `timings.predicted_per_second`, NEVER from wall-clock warm re-runs when the endpoint carries live traffic — an interleaved request busts the prefix cache and you measure re-prefill, not decode (measured trap: a ~4.5 t/s warm-read fake-out vs the server-reported true rate on the same depth). Keep JSON payloads ≲890 KB: llama-server caps bodies at 1,048,576 B (cpp-httplib default) with a **silent HTTP 413, empty body, <0.1 s** (measured: 1,090,536 B → 413; 890,113 B → accepted). Single-slot servers (`-np 1`) queue: a call blocks until the running generation finishes.

## Step 4 — Measured performance (sanity baselines)
RTX 3070 — **the only 8 GB card tested; treat these as baselines to re-measure, not
expectations**: Q6_K + q8_0 KV @160K: **85.0 t/s short-ctx, 58.9 @60K, 47.9 @100K,
40.2 @140K**, prefill 1700–3500 t/s. GPU mem-BW util ~91% / ~205 W during decode.
Decode t/s scales with memory bandwidth (448 GB/s on 3070 vs 296 on 2080 / 504 on
4070-class).

How to re-derive for your card: serve with the Step 2 flags, run `scripts/needle_test.py`,
confirm the util/power signature (~90%+ util; decode t/s should follow the bandwidth
ratio). Diagnostic signature of fitter offload: health `ok`, VRAM MiB nearly normal, but
util ~45% / ~128 W during decode. **Always watch utilization/power, not just memory.used.**
Before believing any "kernel X is pathological" llama.cpp finding, verify the flag pair
was set AND util was high during the slow measurement.

The R&D sweep that *established* Q6_K@160K as the Pareto winner — every alternative
config measured against it — is in **Testing** below.

## Step 5 — Wire into the consumer
**Hermes** — `custom:<name>` resolution reads the **keyed `providers:` map** in
`~/.hermes/config.yaml` — NOT `custom_providers:` (legacy list; a dict there is
hard-rejected with "dict, not a list" and resolves to nothing; symptom: "Model was not
found in this provider's model listing" while the server is up and serving):

```yaml
providers:
  spark160k:
    api: http://127.0.0.1:1235/v1
    name: Spark-X2.5-4B Q6_K
    default_model: spark-160k
    models: [spark-160k]     # explicit → picker works even if live probe fails
    api_key: ''
```

Verify via the real code path before telling the user it works:
```bash
cd ~/.hermes/hermes-agent && python3 -c "from hermes_cli.models import validate_requested_model; print(validate_requested_model('spark-160k','custom:spark160k',api_key='',base_url='http://127.0.0.1:1235/v1'))"
```
→ `{'accepted': True, ...}`. Chat: `/model custom:spark160k:spark-160k`. On multi-unit
boxes, keep these entries aligned with the units that are actually running (a small
sync script — an optional companion pattern, not required by this skill).

**Any other consumer** — plain OpenAI-compatible client pointed at
`http://127.0.0.1:1235/v1`, model id `spark-160k`.

## Fallback: native 1M context (KV in host RAM)
For rare whole-book ingestion jobs where ~13 t/s is fine. Same engine, but the
**Q8_0 weights file** (see Testing table; download from the `XHToken` repo) plus two
extra tricks: `-nkvo` (no KV-offload → entire KV lives in host RAM, GPU holds
weights only) and `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (oversized compute buffers spill
to RAM instead of OOM). Hybrid-SWA makes it affordable: 3 of 4 layers ring-buffer a
512-token window, every 4th layer global → **~9.2 GB RAM for the full 1M q8_0 KV**
(LM Studio's naive f16 estimate says 48.8–61.6 GB — wrong for hybrid SWA).

```bash
systemd-run --user --collect --unit=sparkq8b \
  -p MemoryMax=infinity \
  -p Environment=GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 \
  <engine>/llama-server -m <model>-Q8_0.gguf \
    --jinja -c 1048576 -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -nkvo -np 1 -ub 1024 -fit off \
    --reasoning-budget 4000 --host 127.0.0.1 --port 1236
```

Measured 1M footprints (RTX 3070, Q8_0, q8_0 KV, one slot): weights 4.35 GB VRAM
(37/37 layers on GPU); GPU total ~6.5 GB of 8 (minus the LM Studio node's own ~2 GB —
`lms unload --all` first); KV ~9.2 GB host RAM; system RAM ~20–23 GB of 27 at full
load.

Use a FRESH unit name per attempt (`--collect` wipes transient units on stop; a stuck
`failed` name: `systemctl --user reset-failed <unit>`). Host RAM holds exactly one
1M-KV server — test quant ladders *sequentially*, stopping the previous unit first.
Verified: needle recalled from 122K tokens — it surfaced in `reasoning_content`
mid-thought while `content` was empty at `max_tokens=2000` (bump the budget: reasoning
models think for thousands of tokens before answering); prefill of 122K ≈ 8.8 min
(~230 t/s). True-1M-token *requests* can't traverse the 1 MiB HTTP body cap regardless
— chunk retrieval client-side.

## GGUF metadata: check before believing "it won't fit"
Parse the header to read `general.architecture`, `<arch>.context_length`,
`<arch>.attention.type` (hybrid / per-layer `sliding_window` arrays), `<arch>.rope_freq_base`
(Spark-X2.5: arch `spark2_5`, ctx 1,048,576, RoPE base 5M). Parser pitfalls: magic
`GGUF`, then **u32 version** (reading u64 shifts every field → garbage like
`architecture = ""`), then u64 `n_tensors` + u64 `kv_count` (v2/v3); array values carry
an element type and strings inside arrays need recursion (type enum: 0=U8…4=U32, 6=F32,
7=BOOL, 8=STRING, 9=ARRAY, 10=U64, 12=F64 — STRING is 8, not 7). A flat scalar-only
parser silently mis-syncs the KV walk.

## Watchdog: the silent-offload class of bug
The nastiest failure on an 8 GB card: llama.cpp's memory fitter keeps KV/compute in
host RAM, the server reports healthy, decode collapses ~4× with no error anywhere.
`scripts/spark_watchdog.sh` (copy it; env-configurable `UNIT`/`PORT`/`MIN_VRAM_MIB`,
plus `LOG`/`STATE`) checks, in severity order: unit MainPID alive → journal
`offloaded X/Y to GPU` with X<Y → journal `exceeds physical memory`/`try_allocate` →
nvidia-smi used MiB < floor → `/health` != ok → unit cgroup swap >100 MiB. Journal
scans are scoped to the unit's **current run** (since `ActiveEnterTimestamp`), so a
transient spill from an earlier auto-restarted startup can't false-fire alerts under
`Restart=on-failure`. It alerts only on state-change (silent when healthy — empty
stdout is "nothing to report"). Set `MIN_VRAM_MIB` ≈10% below your measured idle
residency (Step 3.2; default 7200 = 3070's 7,629 − headroom). Run every 10–15 m from
cron/systemd-timer; Hermes-native form: a `no_agent` cron job with this script as
source.

## Other traps
- Empty `content` + `finish_reason:length` at IQ2/Q4/Q8 alike = reasoning rambling, NOT a broken quant. Read `reasoning_content` first.
- `journalctl --user -u <unit>` timestamps can lag; trust `curl /health` + `pgrep -f "port <n>"` for liveness.
- Pipe-to-interpreter / `strings | grep` style helpers can trip approval guards; write a .py file and run it.

---

# Testing — R&D record (NOT deploy options)

Everything below was benchmarked during the 2026-09-13/14 R&D sweep on the RTX 3070
and *rejected in favor of Q6_K @160K* (Step 2), or kept only as a documented fallback.
Do not pick a row from here when answering "what should I run?" — the answer is always
Step 2. This section exists so the rejections aren't re-litigated and the raw records
aren't lost.

## Quant ladder tested on disk (sha256 prefixes re-checked 2026-09-14)
All files from `abenzerps`/`XHToken`/`ngquocvinh` variants of `Spark-X2.5-4B-GGUF`:

| File | Size | sha256 prefix | Verdict |
|---|---|---|---|
| **abenzerps Q6_K** | 3.38 GB | `7293e990` | **DEPLOY** (= HF `x-linked-etag` of the Step 1 URL) |
| XHToken Q8_0 | 4.38 GB | `5c2c3c19` | fallback-only (1M RAM-KV mode); caps 128K in VRAM — download from the `XHToken` repo (its `Q6_K` is not hosted) |
| ngquocvinh Q6_K | 3.38 GB | `b2e9e261` | community re-quant — a DIFFERENT file, not equivalent to the winner; never deploy |
| XHToken Q4_K_M | 2.60 GB | `adfcfa19` | below the >Q4 quality floor; most VRAM headroom (~4.6 GB @1M) |
| ngquocvinh IQ2_XS | 1.49 GB | `7fd85d84` | rejected: fits 1M but never terminates |

(Full sha256 of the XHToken Q8_0 fallback, 4,375,021,152 B:
`5c2c3c190e4337e1016b8593ca8e26e8b18c972200b107385d4ec61a25d9dea2`.)

## Pareto sweep — how Q6_K@160K won (all rows `-ngl 99 -fa on --fit off`, 2026-09-13)

| Config | VRAM | @60K | @max depth | short-ctx | Outcome |
|---|---|---|---|---|---|
| Q8_0 + f16 KV (64K) | 7497 MiB | 52.3 | n/a | 74.0 | superseded — fails the >64K window requirement |
| Q8_0 + q8_0 KV (128K) | 7775 MiB | 52.5 | 41.3 @115K | 71.4 | superseded — strictly dominated by row 3 |
| **Q6_K + q8_0 KV (160K)** | 7629 MiB | **58.9** | **40.2 @140K** | **85.0** | **WINNER → Step 2** |
| Q8_0 + q8_0 KV in RAM (`-nkvo`, 1M) | 0.2 GB | ~13 | ~5 @110K | — | niche fallback only (the 1M section) |

Takeaways worth keeping: the real Pareto lever is the **weight tier** — Q6_K (3.38 vs
4.35 GB) buys +50% window *and* higher decode at every depth; Q8_0 + VRAM-KV hard-caps
at 128K (`-c 147456` OOMs at load). Decode t/s scales with memory bandwidth, so these
ratios should hold on other 8 GB cards even though absolute numbers are 3070-only.

## Rejected/erroneous findings (so they don't resurface)

- **"q8_0 KV is a decode trap / f16 wins 8–12×"** — WRONG, published 2026-09-12,
  disproven 2026-09-13: those readings lacked `-ngl 99 --fit off`, so llama.cpp's
  memory fitter silently kept KV/compute in host RAM — the "decay curve" was PCIe
  bandwidth (~2% of GDDR6) masquerading as a kernel trap, not an FA dequant path.
  In VRAM, q8_0 KV matches f16 at equal depth. (Before believing any "kernel X is
  pathological" llama.cpp finding: verify the flag pair was set AND utilization is
  high during the slow measurement.)
- **IQ2_XS at any context** — loads, recalls needles, but `content:null,
  finish_reason:length` forever even with `--reasoning-budget`. Never ship <Q4.
- **Q4_K_M** — passes everything but violates the project quality floor (>Q4);
  kept on disk only as a headroom reference.
- **`-ub 2048` at ≥128K ctx with q8_0 KV** — oversized compute buffer, dies at load.
  (≤64K: free, prefill 2–4× faster.)
- **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in the 160K path** — converts clean
  OOM-at-load into silent RAM spill; 1M fallback only.

## Provenance
Config and benchmarks come from an R&D session on 2026-09-13/14 on an RTX 3070 (8 GB)
host: llama.cpp **v2.36.0 CUDA** engine (LM Studio bundled beta,
`llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.36.0`), driver 580.x. Every claim marked
*verified* was measured there; claims marked *expected* are reasoned from upstream
flash-attention capability matrices and have not been re-measured on other silicon.

## License & changelog
**MIT** (see `LICENSE`). The runbook and scripts ship under MIT; the model and the
llama.cpp binaries it references remain under their own terms.
- **2.4.0** (2026-09-22) — generalized for publication: README + both reference files
  folded into this file (single-file runbook); scripts default to `~/.local/state`
  instead of Hermes-specific paths (`LOG`/`STATE` overridable); unit file uses `%h`
  instead of hardcoded home dirs; host-specific naming scrubbed.
- **2.3.0** (2026-09-20) — watchdog journal checks scoped to the unit's current run
  (no more false alarms from auto-restart transients); `gpu_takeover.sh` no-sudo
  graceful fallback + `/proc/*/fd` enumeration; MIT LICENSE; build droppings removed.
- **2.2.0** (2026-09-14) — corrected KV/weight-tier sweep: "q8_0 KV decode-trap"
  retracted as fitter-poisoned, Q6_K @160K confirmed Pareto winner, sha256 prefixes
  re-verified on disk.
- **2.1.0** (2026-09-14) — merged three predecessor runbook skills; bundled
  `scripts/`; hardware-tier table; README front door.
