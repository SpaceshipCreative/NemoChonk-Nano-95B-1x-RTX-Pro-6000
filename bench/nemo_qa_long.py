#!/usr/bin/env python3
"""Two deterministic ledgers and a tool call. Requires only the HTTP API."""

import json
import random
import time

from nemo_http import cached, get_json, new_output, parser
from nemo_http import save as save_json

p = parser(__doc__)
p.add_argument("--out", default="bench/results/my_longqa.json")
a = p.parse_args()
dest = new_output(a.out)
model = a.model


def send(prompt, **opts):
    payload = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        top_p=1.0,
        min_p=0.005,
        reasoning_effort="low",
        max_tokens=2048,
        seed=42,
        **opts,
    )
    t = time.monotonic()
    obj = get_json(a.base_url, "/v1/chat/completions", payload)
    ch = obj["choices"][0]
    us = obj["usage"]
    return ch["message"], {
        "input": us["prompt_tokens"],
        "out": us["completion_tokens"],
        "cached": cached(us),
        "end": ch["finish_reason"],
        "elapsed": round(time.monotonic() - t, 3),
    }


rows = []


def save(kind, ok, stats, detail):
    row = dict(test=kind, ok=ok, **stats, detail=detail)
    print(row, flush=True)
    rows.append(row)
    save_json(dest, rows)


for n in [1700, 5600]:
    r = random.Random(n + 788)
    titles = [
        "ash",
        "gum",
        "oak",
        "beech",
        "hazel",
        "spruce",
        "linden",
        "pear",
        "maple",
    ]
    entries = []
    keys = {}
    for i in range(n):
        key = f"{r.choice(titles)}-{100000 + i}"
        code = f"{r.choice(titles)}-{r.randrange(100000, 999999)}"
        entries.append(f"Depot {key} assigned container {code}.")
        keys[i] = (key, code)
    indices = [n // 19, n // 2, n - 57]
    wanted = [keys[i][0] for i in indices]
    ans = [keys[i][1] for i in indices]
    pre = f"Audit batch {n}. You are given a ledger of depot and container assignments. Use only this ledger to answer the question below.\n"
    question = (
        "\nReturn only a compact JSON array of the three assigned container identifiers for these depots in exactly this order: "
        + ", ".join(wanted)
        + ". Do not include any markdown."
    )
    msg, stats = send(pre + "\n".join(entries) + question)
    text = (msg.get("content") or "").strip()
    try:
        ok = stats["end"] == "stop" and json.loads(text) == ans
    except ValueError:
        ok = False
    save(f"ledger-{n}", ok, stats, {"actual": text[:128], "expected": ans})
tool = {
    "type": "function",
    "function": {
        "name": "lookup_shipment",
        "description": "Find a shipment by depot and number.",
        "parameters": {
            "type": "object",
            "properties": {
                "depot": {"type": "string"},
                "shipment": {"type": "integer"},
            },
            "required": ["depot", "shipment"],
            "additionalProperties": False,
        },
    },
}
msg, stats = send(
    "Use the lookup_shipment tool exactly once to check shipment 470119 for depot maple-381. Do not invent the result.",
    tools=[tool],
    tool_choice="auto",
)
calls = msg.get("tool_calls") or []
fn = calls[0]["function"] if calls else {}
args = fn.get("arguments", "{}")
try:
    ok = (
        stats["end"] == "tool_calls"
        and len(calls) == 1
        and fn.get("name") == "lookup_shipment"
        and json.loads(args) == {"depot": "maple-381", "shipment": 470119}
    )
except (ValueError, TypeError):
    ok = False
save("tool", ok, stats, fn)

print("long QA + tool", sum(r["ok"] for r in rows), "/", len(rows), flush=True)
if not all(r["ok"] for r in rows):
    raise SystemExit(1)
