"""Shared stdlib client for the direct vLLM HTTP endpoint."""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.getenv("BASE_URL", "http://127.0.0.1:30000").rstrip("/")
MODEL = os.getenv("MODEL", "mistralai/NemoChonk-Nano-95B-A7B-Preview")


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--base-url", default=BASE, help="server root, without /v1")
    p.add_argument("--model", default=MODEL)
    return p


def new_output(name):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    return path


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def open_request(base, path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        return urllib.request.urlopen(req, timeout=240)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{path} HTTP {exc.code}: {exc.read(300)!r}") from exc


def get_json(base, path, payload=None):
    with open_request(base, path, payload) as response:
        obj = json.load(response)
    if obj.get("error"):
        raise ValueError(obj["error"])
    return obj


def cached(usage):
    # Missing telemetry is not evidence of a miss.
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


def parse_stream(lines, *, prefill=False):
    """First nonempty delta, final usage and DONE. Reject partial/error streams."""
    first = usage = None
    chunks = 0
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        if obj.get("error") or obj.get("object") == "error":
            raise ValueError(f"SSE error: {obj}")
        for choice in obj.get("choices") or []:
            if choice.get("finish_reason") in ("error", "abort"):
                raise ValueError("stream aborted")
            delta = choice.get("delta") or {}
            if choice.get("text") or any(
                delta.get(k) for k in ("content", "reasoning", "reasoning_content")
            ):
                first = first or time.perf_counter()
                chunks += 1
        usage = obj.get("usage") or usage
    else:
        raise ValueError("stream ended without [DONE]")
    # Mistral may consume the only output token as a reasoning delimiter.
    # Only the one-token prefill probe may use DONE as a TTFT upper bound.
    if prefill and first is None and usage and usage.get("completion_tokens") == 1:
        first = time.perf_counter()
    if (
        first is None
        or not usage
        or usage.get("completion_tokens", 0) <= 0
        or usage.get("prompt_tokens", 0) <= 0
    ):
        raise ValueError("missing streamed text or final usage")
    return first, usage, chunks
