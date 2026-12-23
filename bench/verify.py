"""Check a running server, optionally including sub-page prefix reuse."""

import json
import secrets
import time

from nemo_http import cached, get_json, open_request, parse_stream, parser


def check_json(choice, expected):
    if (
        choice["finish_reason"] != "stop"
        or json.loads(choice["message"]["content"]) != expected
    ):
        raise ValueError("wrong or truncated JSON answer")


def verify_cache(base, model):
    # New early salt avoids counting matches against a previous invocation.
    code = secrets.token_hex(4)
    prefix = (
        f"Batch {secrets.token_hex(8)}. The unique ledger key is {code}. "
        + "This ledger is read-only. Numbers on the cover are not keys. " * 25
    )

    def ask(suffix):
        return get_json(
            base,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prefix + suffix}],
                "reasoning_effort": "low",
                "temperature": 0,
                "max_tokens": 512,
            },
        )

    first = ask("Give this ledger a one-word title.")["usage"]
    second = ask(
        "Return just the exact unique ledger key from the beginning, without punctuation."
    )
    usage = second["usage"]
    hit = cached(usage)
    if not (
        64 <= first["prompt_tokens"] < 1408
        and usage["prompt_tokens"] < 1408
        and cached(first) == 0
        and hit
        and 0 < hit < 1408
    ):
        raise ValueError(
            f"Expected a new short prefix then a sub-page hit; got {first}, {usage}"
        )
    if (
        second["choices"][0]["finish_reason"] != "stop"
        or (second["choices"][0]["message"].get("content") or "").strip() != code
    ):
        raise ValueError("incorrect ledger key after reuse")
    print(f"PASS  shared prefix: {hit}/{usage['prompt_tokens']} cached; key recovered")


def main():
    p = parser(__doc__)
    p.add_argument("--cache", action="store_true")
    a = p.parse_args()
    with open_request(a.base_url, "/health") as response:
        if response.status != 200:
            raise ValueError("health failed")
    if a.model not in [m["id"] for m in get_json(a.base_url, "/v1/models")["data"]]:
        raise ValueError("wrong served model")
    print("PASS  /health and /v1/models")
    payload = {
        "model": a.model,
        "reasoning_effort": "low",
        "temperature": 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
        "max_completion_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": 'Output only the JSON object {"status":"ok","sum":4} for 2+2. No Markdown.',
            }
        ],
    }
    path = "/v1/chat/completions"
    obj = get_json(a.base_url, path, payload)
    check_json(obj["choices"][0], {"status": "ok", "sum": 4})
    print("PASS  prompt-only JSON with low effort")
    payload.update(
        messages=[{"role": "user", "content": "Reply with one word: pong"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    start = time.perf_counter()
    with open_request(a.base_url, path, payload) as r:
        first, usage, n = parse_stream(r)
    print(
        f"PASS  streaming: {(first - start) * 1000:.1f} ms to first delta; {n} deltas, {usage['completion_tokens']} tokens, DONE"
    )
    if a.cache:
        verify_cache(a.base_url, a.model)


if __name__ == "__main__":
    main()
