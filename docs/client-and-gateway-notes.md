# Client, Gateway, and Structured-Output Notes for NemoChonk-Nano-95B-A7B-Preview

Production lessons observed when serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` behind LLM gateways (e.g. Bifrost) and agent/memory frameworks (e.g. Hindsight).

---

## 1. Reasoning Effort (`reasoning_effort`, NOT `chat_template_kwargs`)

NemoChonk-Nano-95B-A7B-Preview uses Mistral's v15 `tekken.json` tokenizer (`--tokenizer-mode mistral`).

- **Supported levels:** `"low"`, `"high"`, `"max"` (**default is `"high"`** when omitted). There is **no `"none"`** level — `mistral_common` raises `ValueError` if `"none"` is passed.
- **Wire encoding:** `mistral_common` injects `[MODEL_SETTINGS]{"reasoning_effort": "<level>"}[/MODEL_SETTINGS]` into the prompt automatically when vLLM receives the **top-level OpenAI field** `"reasoning_effort": "low"`.
- **Do NOT use `chat_template_kwargs`:**
  1. `mistral_common` does not use Jinja `chat_template_kwargs` (passing `chat_template_kwargs` triggers warnings or errors on the Mistral tokenizer path).
  2. LLM proxies with `compat.should_drop_params: true` (including Bifrost's default compat config) silently strip `chat_template_kwargs` before forwarding to vLLM. If a client relies on `chat_template_kwargs={"reasoning_effort": "low"}`, every request silently falls back to `high` effort — routinely burning 8,000–16,384 thinking tokens (~60–120 s per call at ~160 tok/s)!
- **Verified fix:** Always pass top-level `"reasoning_effort": "low"` (or `"high"` / `"max"`). Bifrost forwards top-level `reasoning_effort` cleanly (logged as `"reasoning": {"effort": "low"}`).

### Measured Impact (Real Multi-Fact Structured Extraction & Consolidation Prompts)

| Workload | Omitted / Stripped (`high` default) | Top-Level `reasoning_effort="low"` |
|---|---:|---:|
| Structured fact extraction (~4K prompt) | `31–39 s` (`~3,700–4,000` out tok) | **`9–13 s`** (`~1,100–1,400` out tok) |
| Multi-memory consolidation (~10.5K prompt) | `98–120 s` (frequently hits `16,384` cap / timeout) | **`21–42 s`** (`~4,700–6,800` out tok) |
| Short dedup / classification (~500 prompt) | `5–15 s` | **`0.9–2.4 s`** (`19–124` r_tok) |

---

## 2. Recommended Sampling Parameters

Per the official Mistral 5 Nano Preview / NemoChonk model card:

```json
{
  "temperature": 1.0,
  "top_p": 1.0,
  "min_p": 0.005,
  "reasoning_effort": "low"
}
```

Legacy settings like `temperature=0.7, top_p=0.95` from older models increased thinking length by ~50% on identical prompts in A/B replays (`40.2 s` / `7,366` r_tok at `0.7/0.95` vs `26.7 s` / `4,730` r_tok at `1.0/1.0/min_p=0.005`).

---

## 3. Known vLLM Issue: `response_format: {"type": "json_object"}` + MTP Speculative Decoding

In `vllm==0.36.0rc1.dev386+gca8a384c5` with `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`, combining xgrammar structured outputs (`response_format: {"type": "json_object"}`) with MTP speculative decoding can intermittently fail with `HTTP 500`:

```
ValueError: Structured output grammar rejected tokens [...]
```

### Workaround

Include the JSON schema directly in the prompt and omit `response_format: {"type": "json_object"}`. NemoChonk follows prompt-specified JSON schemas reliably without grammar forcing.

---

## 4. Hindsight + Bifrost Reference Configuration

When connecting [Hindsight](https://github.com/vectorize-io/hindsight) (`HINDSIGHT_API_LLM_PROVIDER=openai`) to NemoChonk through Bifrost:

```bash
HINDSIGHT_API_LLM_PROVIDER=openai
HINDSIGHT_API_LLM_MODEL=nemochonk-vllm/mistralai/NemoChonk-Nano-95B-A7B-Preview
HINDSIGHT_API_LLM_REASONING_EFFORT=low
HINDSIGHT_API_LLM_TEMPERATURE=1.0
HINDSIGHT_API_LLM_EXTRA_BODY='{"top_p":1.0,"min_p":0.005}'
HINDSIGHT_API_RETAIN_LLM_EXTRA_BODY='{"top_p":1.0,"min_p":0.005}'
# Disables response_format={"type":"json_object"} on the openai-compatible provider
# while keeping the full JSON schema in the prompt (avoids xgrammar + MTP 500s).
# Note: HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT only applies to LiteLLM, not provider=openai.
HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE=false
```

### Bifrost Gateway Tips

- Set `network_config.max_retries: 0` on local GPU/LAN providers (default `2` adds retry backoff on transient local errors).
- Keep `client_config.log_retention_days` bounded (e.g., `30` instead of `365`) so SQLite `logs.db` stays compact when content logging is enabled.
- Remember that `compat.should_drop_params: true` silently strips `chat_template_kwargs` — always configure clients to emit top-level `reasoning_effort`.
