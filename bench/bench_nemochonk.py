#!/usr/bin/env python3
"""NemoChonk-Nano-95B-A7B baseline benchmark: latency, prefill, decode.

Measures against a live vLLM OpenAI-compatible endpoint with exact prompt-token
control via /tokenize and SSE streaming for TTFT. Prompts are randomised per
rep so prefix caching cannot flatter the prefill numbers.
"""
import argparse
import json
import os
import random
import statistics
import string
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:30000")
MODEL = os.environ.get("VLLM_MODEL", "mistralai/NemoChonk-Nano-95B-A7B-Preview")

_WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
    "xray", "yankee", "zulu", "orbit", "cobalt", "harbor", "lantern", "meadow",
    "quartz", "ripple", "summit", "timber", "velvet", "willow", "zephyr",
]


def _post(path, payload, timeout=1800):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(path, timeout=60):
    req = urllib.request.Request(BASE + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_prompt(n_tokens, rng, cap=None):
    """Build a filler prompt whose /tokenize length is ~n_tokens."""
    # ~1.3 tokens per word for this vocabulary mix; overshoot then trim by
    # linear search so the token count is close to the target.
    target = max(8, n_tokens)
    if cap is not None:
        target = min(target, cap)
    n_words = int(target / 1.25) + 8
    body = " ".join(rng.choice(_WORDS) for _ in range(n_words))
    text = ("Read the following reference material, then reply.\n\n"
            + body + "\n\nReply with the single word OK.")
    got = count_tokens(text)
    # linear trim
    for _ in range(60):
        if abs(got - target) <= max(2, target * 0.002):
            break
        ratio = target / max(1, got)
        n_words = max(4, int(n_words * ratio))
        body = " ".join(rng.choice(_WORDS) for _ in range(n_words))
        text = ("Read the following reference material, then reply.\n\n"
                + body + "\n\nReply with the single word OK.")
        got = count_tokens(text)
    return text, got


def count_tokens(text):
    r = _post("/tokenize", {"model": MODEL, "prompt": text})
    return r["count"]


def stream_once(prompt, max_tokens, timeout=1800):
    """Run one streaming completion; return (ttft_s, total_s, out_tokens)."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    out_tokens = 0
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {e.code} on prompt_chars={len(prompt)}: {body}") from None
    with resp as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                out_tokens = chunk["usage"].get("completion_tokens", out_tokens)
            for ch in chunk.get("choices") or []:
                piece = ch.get("text") or ""
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    if out_tokens == 0:
        # fall back: approximate from non-usage path
        out_tokens = max_tokens
    return (ttft if ttft is not None else total), total, out_tokens


def bench_latency(args, rng, results):
    print("\n=== LATENCY / TTFT / DECODE (c1) ===", flush=True)
    rows = []
    for in_len in args.lat_in:
        for out_len in args.lat_out:
            ttfts, tpots, totals = [], [], []
            cap = args.max_model_len - out_len - 8
            real_in = min(in_len, cap)
            for i in range(args.reps):
                # fresh prompt per rep -> no prefix-cache hits
                p, real_in = make_prompt(in_len, rng, cap=cap)
                try:
                    ttft, total, n_out = stream_once(p, out_len)
                except Exception as e:  # noqa: BLE001
                    print(f"  FAIL in~{in_len} out={out_len} rep{i}: {e}", flush=True)
                    continue
                tpots.append((total - ttft) / max(1, n_out - 1) if n_out > 1 else 0.0)
                ttfts.append(ttft)
                totals.append(total)
                print(f"  in~{real_in:>7} out={out_len:<4} rep{i}: "
                      f"ttft={ttft*1000:8.1f}ms total={total:7.2f}s "
                      f"decode={(n_out-1)/max(1e-9,(total-ttft)):7.2f} tok/s",
                      flush=True)
            if not ttfts:
                rows.append({"input_tokens": real_in, "output_tokens": out_len,
                             "error": "all reps failed"})
                continue
            row = {
                "input_tokens": real_in,
                "output_tokens": out_len,
                "ttft_ms_median": round(statistics.median(ttfts) * 1000, 2),
                "ttft_ms_min": round(min(ttfts) * 1000, 2),
                "prefill_tps_median": round(real_in / statistics.median(ttfts), 1),
                "tpot_ms_median": round(statistics.median(tpots) * 1000, 3),
                "decode_tps_median": round(1.0 / statistics.median(tpots), 2) if statistics.median(tpots) else None,
                "total_s_median": round(statistics.median(totals), 3),
            }
            rows.append(row)
            print(f"  -> {row}", flush=True)
    results["latency"] = rows


def bench_prefill(args, rng, results):
    print("\n=== PREFILL THROUGHPUT (max_tokens=1, cold) ===", flush=True)
    rows = []
    for in_len in args.prefill:
        samples = []
        cap = args.max_model_len - 8
        real_in = min(in_len, cap)
        for i in range(args.reps):
            p, real_in = make_prompt(in_len, rng, cap=cap)
            try:
                ttft, total, n_out = stream_once(p, 1)
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL in={in_len} rep{i}: {e}", flush=True)
                continue
            tps = real_in / ttft
            samples.append((ttft, tps))
            print(f"  in={real_in:>7} rep{i}: ttft={ttft*1000:9.1f}ms "
                  f"prefill={tps:9.1f} tok/s", flush=True)
        if not samples:
            rows.append({"input_tokens": real_in, "error": "all reps failed"})
            continue
        med_ttft = statistics.median(s[0] for s in samples)
        rows.append({
            "input_tokens": real_in,
            "ttft_ms_median": round(med_ttft * 1000, 2),
            "ttft_ms_min": round(min(s[0] for s in samples) * 1000, 2),
            "prefill_tps_median": round(real_in / med_ttft, 1),
            "prefill_tps_max": round(real_in / min(s[0] for s in samples), 1),
        })
        print(f"  -> {rows[-1]}", flush=True)
    results["prefill"] = rows


def bench_decode_concurrency(args, rng, results):
    print("\n=== DECODE CONCURRENCY (aggregate) ===", flush=True)
    rows = []
    for conc in args.conc:
        # distinct prompt per worker, fixed small prefill so we measure steady-state decode
        prompts = []
        for _ in range(conc):
            p, real_in = make_prompt(
                args.conc_prompt_len, rng,
                cap=args.max_model_len - args.conc_out_len - 8)
            prompts.append(p)
        out = [None] * conc

        def worker(idx):
            try:
                out[idx] = stream_once(prompts[idx], args.conc_out_len)
            except Exception as e:  # noqa: BLE001
                out[idx] = ("ERR", str(e), 0)

        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        errs = [o for o in out if o and o[0] == "ERR"]
        good = [o for o in out if o and o[0] != "ERR"]
        if errs:
            print(f"  c{conc}: {len(errs)} errors, first={errs[0][1]}", flush=True)
        if not good:
            rows.append({"concurrency": conc, "error": "all failed"})
            continue
        total_out = sum(o[2] for o in good)
        agg = total_out / wall
        # per-request decode-only throughput (exclude prefill)
        per_req = [o[2] / max(1e-9, (o[1] - o[0])) for o in good]
        med_ttft = statistics.median(o[0] for o in good)
        row = {
            "concurrency": conc,
            "ok_requests": len(good),
            "wall_s": round(wall, 3),
            "aggregate_decode_tps": round(agg, 1),
            "per_request_decode_tps_median": round(statistics.median(per_req), 2),
            "ttft_ms_median": round(med_ttft * 1000, 1),
            "total_out_tokens": total_out,
        }
        rows.append(row)
        print(f"  -> {row}", flush=True)
    results["decode_concurrency"] = rows


def spec_metrics():
    """Scrape spec-decode acceptance counters straight from vLLM."""
    try:
        req = urllib.request.Request(BASE + "/metrics", method="GET")
        with urllib.request.urlopen(req, timeout=30) as r:
            text = r.read().decode()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:spec_decode_num_verified_tokens_total",
            "vllm:request_success_total",
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
        ):
            if line.startswith(key + "{") or line.startswith(key + " "):
                try:
                    out[key] = float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
        for pos in ("0", "1", "2"):
            k = f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",model_name="{MODEL}",position="{pos}"}}'
            if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
                if f'position="{pos}"' in line:
                    try:
                        out[f"accepted_pos_{pos}"] = float(line.rsplit(" ", 1)[1])
                    except ValueError:
                        pass
    d = out.get("vllm:spec_decode_num_drafts_total") or 0
    a = out.get("vllm:spec_decode_num_accepted_tokens_total") or 0
    if d:
        out["acceptance_rate"] = round(a / d, 4)
    # implied tokens per forward step
    if d:
        out["mean_accepted_per_draft"] = round(a / d, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lat-in", type=int, nargs="+", default=[128, 1024, 4096])
    ap.add_argument("--lat-out", type=int, nargs="+", default=[128])
    ap.add_argument("--prefill", type=int, nargs="+",
                    default=[4096, 8192, 16384, 32768, 65536, 131072])
    ap.add_argument("--conc", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--conc-prompt-len", type=int, default=512)
    ap.add_argument("--conc-out-len", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="bench/results/out.json")
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    results = {
        "model": MODEL,
        "base": BASE,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": vars(args),
    }
    try:
        results["server_models"] = _get("/v1/models")
    except Exception as e:  # noqa: BLE001
        results["server_models"] = {"error": str(e)}

    which = ["latency", "prefill", "conc"]
    for name in which:
        if name in args.skip:
            continue
    results["spec_metrics_before"] = spec_metrics()

    if "latency" not in args.skip:
        bench_latency(args, rng, results)
    if "prefill" not in args.skip:
        bench_prefill(args, rng, results)
    if "conc" not in args.skip:
        bench_decode_concurrency(args, rng, results)

    results["spec_metrics_after"] = spec_metrics()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWROTE {args.out}", flush=True)

    print("\n=== SUMMARY ===")
    print(json.dumps({
        "latency": results.get("latency"),
        "prefill": results.get("prefill"),
        "decode_concurrency": results.get("decode_concurrency"),
        "spec_metrics_after": results.get("spec_metrics_after"),
    }, indent=2))


if __name__ == "__main__":
    sys.exit(main())
