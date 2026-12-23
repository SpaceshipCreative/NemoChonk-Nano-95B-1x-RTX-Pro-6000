#!/usr/bin/env python3
"""Cold long-context prefill sweep (65K, 131K, 240K) with approximate /tokenize sizing & cache busting."""

import json
import statistics
import time
from http.client import HTTPException

from nemo_http import (
    cached,
    get_json,
    new_output,
    open_request,
    parse_stream,
    parser,
    save,
)

TARGETS = [65536, 131072, 240000]
REPS = 2
UNIT = "The quick brown fox jumps over the lazy dog while computing matrix multiplications on Blackwell SM120. "


def count_tokens(text):
    return get_json(BASE, "/tokenize", {"model": MODEL, "prompt": text})["count"]


def build_prompt(target, salt):
    # Each UNIT is ~20 tokens; refine with 2 /tokenize calls
    prefix = f"[cold-{salt}] "
    reps = max(1, target // 20)
    txt = prefix + UNIT * reps
    n = count_tokens(txt)
    if abs(n - target) > 256:
        reps = max(1, int(reps * target / max(1, n)))
        txt = prefix + UNIT * reps
        n = count_tokens(txt)
    # Clamp strictly below 262144 - 16
    while n > 262128:
        reps = int(reps * 0.98)
        txt = prefix + UNIT * reps
        n = count_tokens(txt)
    return txt, n


def run_one(prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    with open_request(BASE, "/v1/completions", payload) as response:
        first, usage, _ = parse_stream(response)
    ttft = first - t0
    hit = cached(usage)
    if hit != 0:
        raise ValueError(f"Expected explicit cold cache telemetry; got {hit!r}")
    ptok = usage["prompt_tokens"]
    return {
        "prompt_tokens": ptok,
        "cached": hit,
        "ttft_s": round(ttft, 3),
        "tps": round(ptok / ttft, 1),
    }


def main():
    global BASE, MODEL
    p = parser(__doc__)
    p.add_argument("output", nargs="?", default="bench/results/my_long_prefill.json")
    p.add_argument("--targets", type=int, nargs="+", default=TARGETS)
    p.add_argument("--reps", type=int, default=REPS)
    a = p.parse_args()
    BASE = a.base_url
    MODEL = a.model
    if a.reps < 1 or not all(256 <= n <= 262128 for n in a.targets):
        p.error("use positive repetitions and 256..262128 target tokens")
    out = new_output(a.output)
    # Warmup small prefill
    p_w, _ = build_prompt(4096, f"warm-{time.time_ns()}")
    run_one(p_w)
    results = []
    for target in a.targets:
        reps = []
        for rep in range(a.reps):
            try:
                p, _ = build_prompt(target, f"{target}-{rep}-{time.time_ns()}")
                rec = run_one(p)
                rec["rep"] = rep
                reps.append(rec)
                print(f"PF target={target} rep={rep} {json.dumps(rec)}", flush=True)
            except (HTTPException, OSError, RuntimeError, ValueError) as e:
                print(f"PF target={target} rep={rep} ERROR: {e}", flush=True)
        row = {
            "target": target,
            "reps": reps,
            "ttft_s_med": round(statistics.median(r["ttft_s"] for r in reps), 3)
            if reps
            else None,
            "tps_med": round(statistics.median(r["tps"] for r in reps), 1)
            if reps
            else None,
        }
        results.append(row)
        save(out, results)
    if any(len(r["reps"]) != a.reps for r in results):
        raise SystemExit("Incomplete prefill sweep")
    print(
        "LONG_PREFILL_DONE",
        json.dumps([{k: v for k, v in r.items() if k != "reps"} for r in results]),
        flush=True,
    )


if __name__ == "__main__":
    main()
