#!/usr/bin/env python3
"""Cold long-context prefill sweep (65K, 131K, 240K) with exact /tokenize sizing & cache busting."""
import json, pathlib, statistics, sys, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:30000"
MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
TARGETS = [65536, 131072, 240000]
REPS = 2
UNIT = "The quick brown fox jumps over the lazy dog while computing matrix multiplications on Blackwell SM120. "


def post_json(path, payload, timeout=240):
    req = urllib.request.Request(
        BASE + path,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:400]}") from e


def count_tokens(text):
    return post_json("/tokenize", {"model": MODEL, "prompt": text})["count"]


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
    req = urllib.request.Request(
        BASE + "/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    usage = None
    with urllib.request.urlopen(req, timeout=240) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            ob = json.loads(line[6:])
            if ob.get("usage"):
                usage = ob["usage"]
            if first is None and ob.get("choices") and ob["choices"][0].get("text") is not None:
                first = time.perf_counter()
    t1 = time.perf_counter()
    ttft = (first or t1) - t0
    ptok = usage["prompt_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert cached == 0, f"Unexpected prefix cache hit: {cached}"
    return dict(prompt_tokens=ptok, cached=cached, ttft_s=round(ttft, 3), tps=round(ptok / ttft, 1))


def main():
    out = pathlib.Path(sys.argv[1])
    assert not out.exists()
    # Warmup small prefill
    p_w, _ = build_prompt(4096, f"warm-{time.time_ns()}")
    run_one(p_w)
    results = []
    for target in TARGETS:
        reps = []
        for rep in range(REPS):
            try:
                p, _ = build_prompt(target, f"{target}-{rep}-{time.time_ns()}")
                rec = run_one(p)
                rec["rep"] = rep
                reps.append(rec)
                print(f"PF target={target} rep={rep} {json.dumps(rec)}", flush=True)
            except Exception as e:
                print(f"PF target={target} rep={rep} ERROR: {e}", flush=True)
        row = dict(
            target=target,
            reps=reps,
            ttft_s_med=round(statistics.median(r["ttft_s"] for r in reps), 3) if reps else None,
            tps_med=round(statistics.median(r["tps"] for r in reps), 1) if reps else None,
        )
        results.append(row)
        out.write_text(json.dumps(results, indent=2))
    print("LONG_PREFILL_DONE", json.dumps([{k: v for k, v in r.items() if k != "reps"} for r in results]), flush=True)


if __name__ == "__main__":
    main()
