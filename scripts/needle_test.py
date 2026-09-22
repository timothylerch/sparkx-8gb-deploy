#!/usr/bin/env python3
"""needle_test.py — deep-context recall + decode benchmark for llama-server (SKILL.md Step 3).

Usage:  python3 needle_test.py <port> <model> [depths...]
  e.g.  python3 needle_test.py 1235 spark-160k 60000 120000 155000

Per depth: bury `ALPHA-4291.` near the end of synthetic filler, ask for it,
report wall time, server-reported prefill/decode rates, and whether the needle
was found in content OR reasoning_content.

Decode speed comes from the server's OWN `timings.predicted_per_second` — do
NOT try to time decode by wall-clock warm re-runs: if the endpoint is shared
with live traffic (Hermes delegation), an interleaved request busts the prefix
cache and your warm number measures re-prefill, not decode (measured trap:
4.5 t/s fake-out vs 45 t/s server-reported on the same depth).

Notes (learned the hard way):
- Single-slot servers (`-np 1`) QUEUE requests: a call blocks until the running
  generation ends — timeouts should be generous.
- Reasoning models ramble: ask for the answer ONLY, budget max_tokens >= 2K,
  and grep BOTH content and reasoning_content before judging a miss.
- llama-server hard-caps request bodies at 1,048,576 B (silent HTTP 413) —
  payloads are kept < 900 KB here.
- Filler token math is approximate (~4 chars/token); trust the server's
  usage.prompt_tokens for the real achieved depth.
"""
import json
import sys
import time
import urllib.request
import urllib.error

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 1235
MODEL = sys.argv[2] if len(sys.argv) > 2 else "spark-160k"
DEPTHS = [int(d) for d in sys.argv[3:]] or [60000, 120000, 155000]
NEEDLE = "The magic serial number is ALPHA-4291."
FILLER = "The quick brown fox jumps over the lazy dog near the river bank. " * 4
TIMEOUT = 1800


def chat(payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.load(r), time.time() - t0


def build_payload(depth):
    unit = len(FILLER)
    n_units = max(int(depth * 4 // unit) - 50, 1)   # needle tail adds ~50 units
    parts = [FILLER for _ in range(n_units)]
    parts.append(NEEDLE + " ")
    text = "".join(parts)
    q = ("\n\nQuestion: What is the magic serial number mentioned in the text "
         "above? Reply with ONLY the serial (e.g. FOO-1234), no reasoning.")
    while True:
        payload = {"model": MODEL,
                   "messages": [{"role": "user", "content": text + q}],
                   "max_tokens": 4000, "temperature": 0}
        if len(json.dumps(payload)) < 900_000:
            return payload
        text = text[: int(len(text) * 0.9)]


for depth in DEPTHS:
    payload = build_payload(depth)
    try:
        resp, wall = chat(payload)
    except urllib.error.HTTPError as e:
        print(f"depth≈{depth}: HTTP {e.code} (payload={len(json.dumps(payload))}B)")
        continue
    ch = resp["choices"][0]
    m = ch["message"]
    hay = (m.get("content") or "") + (m.get("reasoning_content") or "")
    found = "ALPHA-4291" in hay
    u = resp.get("usage", {})
    t = resp.get("timings", {})
    print(f"depth≈{depth} (server prompt_tokens={u.get('prompt_tokens')}): "
          f"wall={wall:.1f}s found={found} finish={ch.get('finish_reason')} | "
          f"prefill={t.get('prompt_per_second', 0):.0f} t/s "
          f"decode={t.get('predicted_per_second', 0):.1f} t/s "
          f"(gen={u.get('completion_tokens')})")
