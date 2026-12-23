#!/usr/bin/env python3
"""Two greedy passes on a public fixture. Compare generated IDs, never echoed prompts."""

import hashlib
import json
from pathlib import Path

from nemo_http import cached, get_json, new_output, parser, save

PROMPTS = [
    "Sunlight reaches Earth in about eight minutes. Seasons arise from",
    "Pour préparer le départ du train, le chef de gare a vérifié le quai.",
    'def square_even(xs):\n    """Return the squares of even elements."""\n    return',
    "The first ten prime numbers in ascending order are 2, 3, 5,",
    "Translate English to Spanish: Good morning, I am reading a book. Spanish:",
    "SQL: select the distinct colors in a table named paint. SELECT",
    "To convert a temperature from Celsius to Fahrenheit, first",
    "Two freight trains leave different stations at noon. If both trains",
    "The inventory contains five orange boxes and two green boxes. Total:",
    "Suppose that every blue widget has a serial number. If this widget is blue,",
]


def run(a, prompt):
    body = {
        "model": a.model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 16,
        "seed": 42,
        "echo": False,
        "return_token_ids": True,
    }
    reply = get_json(a.base_url, "/v1/completions", body)
    choice = reply["choices"][0]
    usage = reply["usage"]
    ids = choice["token_ids"]
    if (
        choice["finish_reason"] not in ("stop", "length")
        or not isinstance(ids, list)
        or not 0 < len(ids) <= 16
        or len(ids) != usage["completion_tokens"]
        or any(type(i) != int for i in ids)
    ):
        raise ValueError("incomplete or inconsistent generated IDs")
    return {
        "request_sha256": hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest(),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": len(ids),
        "cached_tokens": cached(usage),
        "token_ids": ids,
    }


def compare(x, y):
    if len(x) != len(PROMPTS) or [
        (r["request_sha256"], r["prompt_tokens"]) for r in x
    ] != [(r["request_sha256"], r["prompt_tokens"]) for r in y]:
        raise ValueError("fixture or request configuration mismatch")
    return {
        "streams": len(x),
        "different": [
            i
            for i, (left, right) in enumerate(zip(x, y))
            if left["token_ids"] != right["token_ids"]
        ],
    }


def main():
    p = parser(__doc__)
    p.add_argument("output")
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="exit nonzero for any self or paired mismatch",
    )
    a = p.parse_args()
    ref = json.loads(a.reference.read_text()) if a.reference else None
    path = new_output(a.output)
    passes = [[run(a, s) for s in PROMPTS] for _ in range(2)]
    checks = {"repeat": compare(*passes)}
    if ref is not None:
        checks["reference_repeat"] = compare(*ref["passes"])
        checks["paired"] = compare(ref["passes"][0], passes[0])
    counts = [sum(r["completion_tokens"] for r in rows) for rows in passes]
    save(path, {"passes": passes, "checks": checks, "generated_tokens": counts})
    print(json.dumps({"checks": checks, "generated_tokens": counts}))
    if a.strict and any(r["different"] for r in checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
