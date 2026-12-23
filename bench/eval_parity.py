#!/usr/bin/env python3
"""Four-prompt qualitative sampler (not a parity comparison) for NemoChonk (math, coding, reasoning, logprobs)."""

import json
import sys
import urllib.request

from nemo_http import BASE, MODEL

PROMPTS = [
    (
        "math_gsm",
        "A store sells apples for $1.25 each and oranges for $0.85 each. Maria buys 14 apples and 22 oranges, and pays with a $50 bill. How much change does she receive? Give the exact dollar amount at the end.",
    ),
    (
        "code_algo",
        "Write a Python function `min_window_subarray_sum(nums, target)` that returns the minimal length of a contiguous subarray whose sum is >= target, or 0 if none exists. Keep it concise with O(n) time complexity.",
    ),
    (
        "logic_prime",
        "Find the sum of all prime numbers strictly between 40 and 70. Show each prime and the final sum.",
    ),
    (
        "science_bw",
        "An NVIDIA RTX PRO 6000 Blackwell has 1,792 GB/s memory bandwidth and a model reads 3.8 GB of active weights per decoded token. What is the theoretical memory-bandwidth ceiling in tokens/sec? Show the calculation rounded to 1 decimal place.",
    ),
]

out = []
for tag, prompt in PROMPTS:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 384,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 1,
        }
    ).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
    ch = res["choices"][0]
    msg = ch["message"]
    lps = [t["logprob"] for t in (ch.get("logprobs") or {}).get("content") or []]
    out.append(
        {
            "tag": tag,
            "content": msg.get("content"),
            "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
            "finish_reason": ch.get("finish_reason"),
            "tokens": res["usage"]["completion_tokens"],
            "mean_logprob": round(sum(lps) / max(len(lps), 1), 5) if lps else None,
            "first_20_lps": [round(x, 4) for x in lps[:20]],
        }
    )
    print(
        f"[{tag}] tokens={out[-1]['tokens']} mean_lp={out[-1]['mean_logprob']} content_tail={(msg.get('content') or '')[-120:]!r}"
    )

if len(sys.argv) > 1:
    with open(sys.argv[1], "x") as f:
        json.dump(out, f, indent=2)
    print("Saved:", sys.argv[1])
