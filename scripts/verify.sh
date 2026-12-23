#!/usr/bin/env bash
# Quick post-launch verification for NemoChonk-Nano-95B-A7B-Preview.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:30000}"
MODEL="${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

python3 - "${BASE_URL}" "${MODEL}" <<'PY'
import json
import sys
import time
import urllib.request

base, model = sys.argv[1].rstrip("/"), sys.argv[2]

def req_json(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        dt = (time.perf_counter() - t0) * 1000
        body = r.read().decode()
        return r.status, dt, body

# 1. Health & /v1/models
st, dt, _ = req_json("/health")
assert st == 200
print(f"PASS  {dt:6.1f}ms  /health -> {st}")

st, dt, txt = req_json("/v1/models")
models = [m["id"] for m in json.loads(txt)["data"]]
assert model in models, f"Expected {model} in {models}"
print(f"PASS  {dt:6.1f}ms  /v1/models -> {models}")

# 2. reasoning_effort=low + Mistral recommended sampling + prompt-only JSON (no response_format)
st, dt, txt = req_json("/v1/chat/completions", {
    "model": model,
    "messages": [{"role": "user", "content": 'Return valid JSON only: {"status":"ok","sum":4} for 2+2.'}],
    "reasoning_effort": "low",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "max_completion_tokens": 256,
})
d = json.loads(txt)
choice = d["choices"][0]
content = (choice["message"].get("content") or "").strip()
u = d["usage"]
r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
assert choice["finish_reason"] == "stop" and content
print(f"PASS  {dt:6.1f}ms  chat (reasoning_effort=low) -> out={u['completion_tokens']} r_tok={r_tok} content={content[:60]!r}")

# 3. Streaming check
req = urllib.request.Request(
    base + "/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with one word: pong"}],
        "reasoning_effort": "low",
        "stream": True,
        "max_completion_tokens": 64,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
ttft = None
chunks = 0
with urllib.request.urlopen(req, timeout=60) as r:
    for raw in r:
        line = raw.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            chunks += 1
dt = (time.perf_counter() - t0) * 1000
assert chunks > 0
print(f"PASS  {dt:6.1f}ms  stream -> ttft={ttft:.1f}ms chunks={chunks}")
print("ALL CHECKS PASSED")
PY
