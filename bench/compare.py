"""Validate two complete probe files before displaying rates; or summarize the archived study."""

import argparse
import json
import math
import statistics
from pathlib import Path

from nemo_bw_probe import PHASES, workload


def rates(rows, *, archived=False):
    if [r["phase"] for r in rows] != PHASES:
        raise ValueError("incomplete or unordered sweep")
    values = []
    for r in rows:
        prompts, limit = workload(r["phase"], "")
        if (
            r["n"] != len(prompts)
            or r["cached"] != 0
            or r["out"] != len(prompts) * limit
            or r["prompt"] <= 0
        ):
            raise ValueError("wrong workload size or cached input")
        if not archived:
            req = r["requests"]
            if (
                len(req) != r["n"]
                or sum(q["prompt"] for q in req) != r["prompt"]
                or any(
                    q["cached"] != 0 or q["out"] != limit or not q["request_sha256"]
                    for q in req
                )
            ):
                raise ValueError("inconsistent request data")
        rate = (
            r["out"] / r["wall"] if limit > 1 else 1000 * r["prompt"] / r["ttft_ms_med"]
        )
        if not math.isfinite(rate) or rate <= 0 or not math.isclose(rate, r["tps"]):
            raise ValueError("inconsistent timing")
        values.append(rate)
    return [statistics.mean(values[:3]), *values[3:]]


def signature(rows):
    return [
        [
            (q["request_sha256"], q["prompt"], q["out"], q["timing"])
            for q in r["requests"]
        ]
        for r in rows
    ]


def compare(a, b):
    base = rates(a)
    candidate = rates(b)
    if signature(a) != signature(b):
        raise ValueError("request fingerprints, timing modes or token counts differ")
    print("pf65k timing:", a[-1]["requests"][0]["timing"])
    print("phase   A tok/s   B tok/s   change")
    for name, x, y in zip(["c1", *PHASES[3:]], base, candidate):
        print(f"{name:6} {x:9.1f} {y:9.1f} {100 * (y / x - 1):+.1f}%")


def study():
    results = Path(__file__).parent / "results"
    data = json.loads((results / "native_study.json").read_text())
    print(
        "stack: c1 c4 c16 c32 prefill (tok/s); c1 median TTFT, mean decode-only rate, draft acceptance"
    )
    stages = {}
    for name, record in data["runs"].items():
        rows = record["phases"]
        v = rates(rows, archived=True)
        stages[name] = v
        if name != "unified2_zplane":
            key = "bf16_v1" if name == "native" else name
            counters = json.loads((results / f"raw_{key}_counters.json").read_text())
            if [(c["phase"], c["throughput"]) for c in counters] != [
                (r["phase"], r["tps"]) for r in rows
            ]:
                raise ValueError(f"{name}: archive mismatch")
        c1 = rows[:3]
        ttft = statistics.median(r["ttft_ms_med"] for r in c1)
        decode = statistics.mean(r["median_dec"] for r in c1)
        accepted = sum(r["spec"]["num_accepted_tokens_total"] for r in c1)
        proposed = sum(r["spec"]["num_draft_tokens_total"] for r in c1)
        print(
            name,
            *(f"{x:.1f}" for x in v),
            f"; {ttft:.1f} ms, {decode:.1f} tok/s, {accepted / proposed:.1%}",
        )
    print(
        "Unified3 vs native (c1, c4, c16, c32, prefill):",
        *(
            f"{100 * (b / a - 1):+.1f}%"
            for a, b in zip(stages["native"], stages["unified3"])
        ),
    )
    w = data["weights"]
    print(
        f"Changed in stock reconstruction: {w['changed_bits_positions'] / w['elements']:.2%}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--study", action="store_true")
    a = p.parse_args()
    if a.study and not a.files:
        study()
    elif not a.study and len(a.files) == 2:
        compare(*(json.loads(f.read_text()) for f in a.files))
    else:
        p.error("use --study or A.json B.json")
