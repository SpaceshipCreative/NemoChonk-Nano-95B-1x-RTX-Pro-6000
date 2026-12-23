#!/usr/bin/env python3
"""Run the coding/long-prefill phases against ONE quiet direct vLLM endpoint."""

import concurrent.futures as cf
import contextlib
import hashlib
import json
import statistics
import threading
import time

from nemo_http import (
    cached,
    get_json,
    new_output,
    open_request,
    parse_stream,
    parser,
    save,
)

CODE = "Implement a complete, production-ready async LRU cache with TTL expiration, per-key lock coalescing (singleflight), background sweep, and Prometheus metrics in Python 3.12 with full type annotations and unit tests. Respond directly with clean code and minimal commentary."
UNIT = "The quick brown fox jumps over the lazy dog while computing matrix multiplications on Blackwell SM120. "
PHASES = ["c1a", "c1b", "c1c", "c4", "c16", "c32", "pf65k"]


def workload(tag, case):
    if tag == "pf65k":
        return [f"[cold-{case}] " + UNIT * 3276], 1
    if tag in PHASES[:3]:
        return [f"[run {PHASES.index(tag)}] " + CODE], 512
    n = int(tag[1:])
    return [f"Task #{n}-{i}: " + CODE for i in range(n)], 512


def request(a, prompt, limit, barrier=None):
    payload = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if barrier:
        barrier.wait(30)
    start = time.perf_counter()
    with open_request(a.base_url, "/v1/chat/completions", payload) as response:
        first, usage, chunks = parse_stream(response, prefill=limit == 1)
    stop = time.perf_counter()
    out = usage["completion_tokens"]
    if barrier and (cached(usage) != 0 or out != limit):
        raise ValueError(
            f"Need explicit cold-cache telemetry and {limit} output tokens: {usage}"
        )
    return {
        "timing": "first_delta" if chunks else "done_upper_bound",
        "request_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
        "ttft_ms": (first - start) * 1000,
        "prompt": usage["prompt_tokens"],
        "cached": cached(usage),
        "out": out,
        "decode_tps": (out - 1) / max(1e-8, stop - first),
    }


def spec(a):
    counters = {}
    with open_request(a.base_url, "/metrics") as r:
        for line in r.read().decode().splitlines():
            for name in [
                "num_drafts_total",
                "num_accepted_tokens_total",
                "num_draft_tokens_total",
            ]:
                if line.startswith("vllm:spec_decode_" + name + "{"):
                    counters[name] = counters.get(name, 0) + float(line.split()[-1])
    return counters


def phase(a, tag):
    prompts, limit = workload(tag, a.case)
    n = len(prompts)
    before = spec(a)
    barrier = threading.Barrier(n)
    marker = contextlib.nullcontext()
    if a.nvtx:
        import nvtx

        marker = nvtx.annotate("nemo:" + tag)
    with cf.ThreadPoolExecutor(n) as pool, marker:
        begin = time.perf_counter()
        jobs = [pool.submit(request, a, p, limit, barrier) for p in prompts]
        rows = [job.result() for job in jobs]
        wall = time.perf_counter() - begin
    after = spec(a)
    delta = {k: v - before[k] for k, v in after.items() if k in before}
    if any(v < 0 for v in delta.values()):
        raise ValueError("speculative counters reset during phase")
    draft = delta.get("num_draft_tokens_total")
    accept = (
        delta["num_accepted_tokens_total"] / draft
        if draft and "num_accepted_tokens_total" in delta
        else None
    )
    ttft = statistics.median(r["ttft_ms"] for r in rows)
    prompt = sum(r["prompt"] for r in rows)
    out = sum(r["out"] for r in rows)
    return {
        "phase": tag,
        "n": n,
        "wall": wall,
        "ttft_ms_med": ttft,
        "prompt": prompt,
        "out": out,
        "cached": sum(r["cached"] for r in rows),
        "median_dec": statistics.median(r["decode_tps"] for r in rows),
        "spec": delta,
        "tps": out / wall if limit > 1 else prompt * 1000 / ttft,
        "accept_fraction": accept,
        "requests": rows,
    }


def main():
    p = parser(__doc__)
    p.add_argument("output")
    p.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    p.add_argument(
        "--case",
        default="2026122000000000000",
        help="same cold-prefill salt on both clean servers",
    )
    p.add_argument(
        "--nvtx", action="store_true", help="requires nvtx in the client environment"
    )
    a = p.parse_args()
    if len(set(a.phases)) != len(a.phases):
        p.error("duplicate phase")
    if a.model not in [m["id"] for m in get_json(a.base_url, "/v1/models")["data"]]:
        raise ValueError("wrong model")
    path = new_output(a.output)
    data = []
    request(a, "Warmup. " + CODE, 64)
    for tag in a.phases:
        row = phase(a, tag)
        data.append(row)
        save(path, data)
        summary = {k: v for k, v in row.items() if k != "requests"}
        summary["timing"] = row["requests"][0]["timing"]
        print(json.dumps(summary), flush=True)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
