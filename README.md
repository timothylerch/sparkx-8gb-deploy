# spark-x2-5-8gb-deploy

Production runbook for serving **Spark-X2.5-4B** on an 8 GB NVIDIA GPU: Q6_K weights + q8_0 KV cache, 160K context, fully VRAM-resident — plus a 1M-context RAM-KV fallback. Verified on an RTX 3070; transfers to other 8 GB Ampere/Ada/Turing cards (Pascal needs a different config, see `SKILL.md`).

## Description — what the human does

The human just needs to ask for the outcome, not the recipe:

- Give the skill to the agent — either hand it over directly, or place it in the agent's skill directory (e.g. `~/.hermes/skills/` or wherever the agent's skill loader looks) so it's available to invoke.
- Ask to deploy/serve Spark-X2.5-4B on an 8 GB-class GPU (or "replicate this production config elsewhere").
- Report a symptom — e.g. a `llama-server` returning single-digit t/s at long context, or refusing context windows above 64K — and ask for it to be fixed.
- Push back on a serving tool (LM Studio, ollama) that refuses a model as "won't fit," and ask whether that's actually true.
- Ask "what are the optimal Spark settings?"
- Provide whatever the agent can't get itself: sudo/NOPASSWD if `gpu_takeover.sh` needs to kill other processes' GPU handles, confirmation before anything destructive, and their hardware (GPU model, VRAM, whether it's headless) if it differs from the tested RTX 3070.

Everything else — the config, the install, the verification, and the ongoing health checks — is the agent's job.

See `SKILL.md` for the full runbook, flag-by-flag rationale, and the benchmark data.

## Dependencies

- Linux with `systemd --user` support (this runbook is Linux-only by design)
- NVIDIA GPU, 8 GB VRAM, driver ≥ 525
- `llama.cpp` ≥ v2.36 with CUDA (the `spark2_5` architecture isn't in older releases)
- ≥ 8 GB system RAM (27 GB only if using the 1M-context RAM-KV fallback)
- ~3.4 GB disk for the Q6_K model file
- `wget`/`curl` and `python3` (for the needle test)
- Exclusive-ish access to the GPU at load time (other GPU-heavy processes should be closed or handled via `gpu_takeover.sh`)

## How to Deploy — what the agent does

1. **Check dependencies first** — confirm `nvidia-smi` prints a table, locate or install a CUDA-enabled `llama-server` ≥ v2.36 (the `spark2_5` architecture isn't in older builds), and verify free VRAM/RAM before touching anything else.
2. **Clear the GPU** — close or kill other processes holding `/dev/nvidia*` (optionally via `scripts/gpu_takeover.sh`) so the load isn't contending for VRAM.
3. **Fetch and verify the model** — download `Spark-X2.5-4B-Q6_K.gguf` (3,379,171,392 bytes) from `abenzerps/Spark-X2.5-4B-GGUF` on Hugging Face, using resumable `wget -c`/`curl -C -` (not LM Studio's load pipeline, which wrongly refuses 160K), and check the file size/checksum.
4. **Write and install the systemd unit** — generate `~/.config/systemd/user/spark160k.service` from the template in `SKILL.md` (Step 2), pointing `ExecStart` at the located engine and downloaded model, then run:
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now spark160k
   loginctl enable-linger $USER   # so it survives reboot without login
   ```
5. **Verify, not assume** — poll `/health`, confirm VRAM usage lands near the expected ~7,629 MiB (a low reading means something silently spilled to RAM), run a termination smoke test, and run `scripts/needle_test.py` at increasing context depths to confirm long-context recall and real decode speed.
6. **Re-derive baselines on unfamiliar hardware** — if the GPU isn't the tested RTX 3070, re-run the verification ladder to establish that card's own VRAM-residency floor and t/s numbers rather than trusting the 3070 figures.
7. **Wire up ongoing monitoring** — schedule `scripts/spark_watchdog.sh` every 10–15 minutes (cron or a systemd timer) to catch silent offload-to-RAM regressions after deploy, and report the final endpoint (`http://127.0.0.1:1235/v1`, model id `spark-160k`) back to the human.

Full flag-by-flag explanations, hardware compatibility tiers, the 1M-context fallback, and troubleshooting are in `SKILL.md`.

## License

MIT — see `LICENSE`. The model weights and `llama.cpp` binaries referenced here remain under their own respective licenses.
