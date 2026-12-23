# Validating a NemoChonk build

Start in the repository root. The HTTP scripts use the Python standard library. They expect a direct vLLM server, not a gateway that rewrites the requests or strips usage details. They do not start or retire servers. The weight audits and CUDA microbenchmarks run separately inside the indicated images.

## Verify the serving path

```bash
./scripts/verify.sh --cache
docker logs nemochonk-vllm 2>&1 | grep -E 'unquantized|MarlinExperts|nemo_opt3|KV cache size|block size'
```

`verify.sh` checks health, the model ID, an exact JSON answer using low effort, then a streamed response. A role-only frame is not a token. An error frame, missing usage or missing `[DONE]` fails the check. Use `--base-url http://127.0.0.1:30000 --model MODEL_ID` for a custom endpoint. The optional cache check uses a fresh random ledger key, two short prompts with an identical prefix and different questions, and verifies both cache telemetry and the recovered key.

**Why 64 tokens?** The hybrid GDP state in this run required a physical attention block of 1,408 tokens. Many system prompts are shorter. `--prefix-match-unit 64` and `--enable-mamba-shared-prefix-checkpoint` let the engine reuse shorter aligned prefixes without changing the physical page size. The launcher also enables `--enable-prompt-tokens-details` and `--enable-force-include-usage`. Check `usage.prompt_tokens_details.cached_tokens`: expect zero for the first request and a positive value on the second. Missing is not zero. Keep the model, system text, tool schema and their ordering stable; even a changing timestamp near the beginning can prevent reuse.

Look for these signals after warmup and representative traffic. The numbers are from one production boot, not minimum requirements:

| Log signal | Interpretation |
|---|---|
| `unquantized [w=bfloat16]` | 433 target and 12 draft linears in the backend summaries |
| `MarlinExperts [w=mxfp4, a=none]` | 28 target and one draft expert block. Marlin layout and fallback are expected. |
| `[nemo_opt3] SM120 MXFP4 MoE GEMV active` | The direct repacked-weight path fired for a supported shape (`M=1..8`). |
| `SM120 CCCL lm_head active` | One or two rows. |
| `SM120 Split-2 lm_head active`, `Split-4`, `Split-8` | Split-N cuBLAS path for selected shapes from 4 to 128 rows, excluding 12. |
| `SM120 ll_bf16 linear active` | The shape-gated CuTe-DSL path fired. |
| `GPU KV cache size: 2,268,115 tokens` | Capacity on the reference boot, not how much KV is in use. |

First-use messages prove dispatch for a shape, not every call. If one is absent, check which shapes were exercised, the image, environment switches and shared-library paths. A good health check alone cannot prove activation. The [dispatch code](../patches/06_unified3/nemo_opt3.py) shows the guards and fallbacks.

## Profiling findings

[Historical phase summary](../bench/results/native_study.json) contains aggregate request counts, timings, speculative counter deltas, reported capacity where available, and the previous precision checks. It omits machine identifiers, private paths and prompts. Recompute with `python3 bench/compare.py --study`; this also checks the four primary throughput series against the original profiler JSONs linked below.

| Phase bundle | c1 mean output tok/s | c1 mean decode-only tok/s | Median TTFT | MTP acceptance | Mean active-phase DRAM |
|---|---:|---:|---:|---:|---:|
| [Native loader](../bench/results/raw_bf16_v1_counters.json) | 111.8 | 113.7 | 84.4 ms | 32.7% | 56.4% |
| [Unified1](../bench/results/raw_unified1_counters.json) | 124.5 | 126.9 | 84.3 ms | 35.8% | 59.8% |
| [Unified2, no Z-Plane](../bench/results/raw_unified2_counters.json) | 154.5 | 158.2 | 83.2 ms | 42.7% | 67.7% |
| [Unified3 v3.1](../bench/results/raw_unified3_counters.json) | 159.5 | 166.7 | 144.2 ms | 43.6% | 70.5% |

- **Unified1:** the largest prefill step (+40.3% on the 65K probe) combined TP1 overlap, fused clamped ReLU² with intermediate BF16 rounding, native BF16 gating and the [four-head DSA scorer](../patches/04_unified1/nemo_index4.py). DeepGEMM used a 32-head padded layout for four real heads. The custom scorer reads the four real heads while preserving FP8 inputs, FP32 operation order, pairwise reduction, per-key scales and signed-zero behavior. It requires SM120, an active four-head call, contiguous compatible tensors, at least 64 query rows and width ≥16,384. Other cases fall back. Equal scores do not guarantee deterministic tie-breaking in downstream top-k. There is no isolated 240K speedup claim for this kernel.
- **Unified2:** the largest c1 step (+30.0 tok/s, +24.1%). The [MTP residual fix](../patches/05_unified2/install_unified2.py) clones the shortcut before in-place work can overwrite the value the draft path needs. Better draft predictions can retire more output tokens per target verification. The bundle also introduced single-graph draft metadata and native SM120 GDP decode. These measurements do not separate the three effects.
- **Unified3:** small-M expert GEMV, head scheduling and selected BF16 linears improved sustained throughput, but did not minimize short-prompt TTFT. Hardware E2M1 unpack converts packed values in registers; it does not requantize the source or imply every operation uses native FP4 tensor-core arithmetic. The kernels reuse Marlin storage, not a duplicate full weight buffer, and allocate scratch space.

Acceptance here is the sum of accepted draft tokens divided by proposed draft tokens across c1a/b/c, not accepted tokens per forward pass. DRAM is the arithmetic mean of the three `active_phase.dram` profiler fields, not whole-run GPU utilization. The historical HTTP probe used the first visible delta, falling back to stream completion when the single prefill token was hidden. Its archive does not distinguish those timing modes. The new probe records them.

### Zero-Plane tradeoff

These two historical runs compare **Unified2**, not a U3 toggle experiment. The on run used `wqkv_gate` sites up to four rows and the head up to eight rows. Capacity is the engine estimate at startup.

| Unified2 | c1 tok/s | c16 tok/s | KV memory | KV tokens |
|---|---:|---:|---:|---:|
| Off | 154.5 | 1,087.9 | 15.94 GiB | 2,223,791 |
| On | 164.8 | 1,061.2 | 12.52 GiB | 1,427,228 |

The c1 lift came with **35.8% less estimated KV capacity**. The default keeps both switches off. `VLLM_MOET_ZPLANE_BF16=1` requests linears **and** the head. `VLLM_MOET_ZPLANE_LMHEAD=1` requests only the head if the global flag is off. The launcher accepts the old `VLLM_MOET_ZPLANE_BF16_HEAD` spelling as a fallback. To isolate the head on Unified3, disable the competing Opt3 route with `NEMO_SM120_LMHEAD_OPT=0` and confirm dispatch; setting an environment flag is not proof that a kernel ran.

## Matched stock vs optimized run

Use a **dedicated test window**. Do not load two copies on the same GPU. Build both targets from the same unmodified base. Turning off the optimized switches does **not** undo the native loader patch.

```bash
TARGET=stock ./scripts/build.sh
./scripts/build.sh
export MODEL_DIR=/opt/models/NemoChonk-Preview
export CACHE_DIR="$HOME/.cache/nemochonk-ab"
export BASE_URL=http://127.0.0.1:30000
export MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
docker image inspect --format '{{.Id}}' nemochonk-vllm:sm120-stock nemochonk-vllm:sm120-unified3
```

Keep the 280 W cap, co-resident services, driver, checkpoint revision, tokenizer, server arguments, sampler, warmup and client environment fixed. Record both image IDs and launch logs. Use the same host for client and server. Run the following **separately**, each on a fresh server with no other inference requests. The probe checks `/metrics` for server-wide draft deltas; unrelated traffic invalidates those counters and timings. The HTTP probe cannot verify your hardware or which image you started.

```bash
# A: pinned stock wheel, no recipe patches
CONTAINER_NAME=nemo-test-stock IMAGE=nemochonk-vllm:sm120-stock ./scripts/serve.sh
python3 bench/nemo_bw_probe.py bench/results/my_stock.json
```

Retire **only the test instance** and check the GPU is available before B. The launcher never removes existing containers. For example, after saving its logs, `docker update --restart=no nemo-test-stock` then `docker stop nemo-test-stock`. Use fresh names on repeated runs.

```bash
# B: same request sequence against the optimized build
CONTAINER_NAME=nemo-test-u3 IMAGE=nemochonk-vllm:sm120-unified3 ./scripts/serve.sh
python3 bench/nemo_bw_probe.py bench/results/my_u3.json
python3 bench/compare.py bench/results/my_stock.json bench/results/my_u3.json
```

Retire `nemo-test-u3` the same way. Both sides use the same brief warmup, coding prompts, seed 42, temperature zero, request order and deterministic prefill salt. `--case` can change the salt; use the same value on both sides. `--nvtx` adds client phase markers if the optional `nvtx` module is installed. Repeat complete pairs, alternating order and using fresh filenames, before drawing a general conclusion. This protocol is for **new runs**; it does not retroactively match the historical stock results.

The comparison rejects partial phase sets, missing cold-cache evidence, differing request fingerprints, mismatched timing modes or token counts, and inconsistent rates. Request hashes cover the body, not the engine configuration. Throughput is output tokens divided by batch wall time, including TTFT. Decode-only speed excludes the first token. The prefill phase divides input tokens by first-delta time; if the only token is a hidden delimiter, `done_upper_bound` uses time to `[DONE]` as a conservative latency bound. `--phases c1a pf65k` is a smoke probe, not a complete pair. Do not combine `bench_nemochonk.py` (legacy random-text baseline) or `long_prefill_ab.py` (separate uncached completions sweep) with this comparison.

## Weight audits

These scripts target the pinned model and vLLM source. Run them on an idle host with the checkpoint mounted read-only. The CPU reconstruction needs the **stock** version of `quantize_weight_to_mxfp8`; the final image intentionally blocks that function. The native check requires the **final** image. Never use `python -O` for these assertions.

```bash
docker run --rm --network none -v "$MODEL_DIR:/model:ro" -v "$PWD/bench:/bench:ro" \
  --entrypoint python3 nemochonk-vllm:sm120-stock /bench/nemo_native_audit.py

docker run --rm --network none --gpus all -v "$MODEL_DIR:/model:ro" -v "$PWD/bench:/bench:ro" \
  --entrypoint python3 nemochonk-vllm:sm120-unified3 /bench/nemo_bf16_check.py
```

[Stock audit](../bench/nemo_native_audit.py): count element positions whose BF16 bit patterns differ after applying and reversing the stock MXFP8 conversion. This is not a count of individual flipped bits. [Native check](../bench/nemo_bf16_check.py): test loader passthrough, paired tensor round trips and one BF16 linear. `--cpu-only` skips GPU verification. The historical aggregate values are in `weights` and `bf16_check` in the archived study. Neither experiment measures accuracy.

## Output parity

The historical check hashed returned token strings including the prompts (`echo=True`, temperature 0, 16 new tokens per request, ten prompts). The first log probability was omitted. The historical logs contain these controls:

| Comparison | Matching stream hashes | Different FP32 log-probability positions / 4,810 |
|---|---:|---:|
| Native repeat | 10/10 | 4,501 |
| Native vs Unified3, first pass | 10/10 | 4,699 |
| Unified3 repeat | 9/10 | 4,467 |

Use [the new public ten-prompt fixture](../bench/nemo_exact.py) for future checks, not as a reconstruction of those original prompts. It requests only generated token IDs (`echo=False`), validates counts against usage, reports cache telemetry and compares two passes per server. Run once per configuration. For a native-weight reference use a loader-only build, **not** stock MXFP8 conversion. An ordinary stock/final comparison is also possible but tests a different question.

```bash
# Reference endpoint first
python3 bench/nemo_exact.py bench/results/my_reference.json
# After switching to the candidate endpoint
python3 bench/nemo_exact.py bench/results/my_candidate.json --reference bench/results/my_reference.json
```

**Public fixture smoke test:** on the running Unified3 service, two passes of 160 generated tokens each matched on **7/10** prompts. Indices 7, 8 and 9 differed; every request reported zero cached tokens. This was a self-repeat under live traffic, not a stock comparison. Different prompts and a different comparison method mean the historical 9/10 and this 7/10 are not a trend.

Mismatches are reported as zero-based prompt indices. `--strict` exits nonzero on any self-repeat or paired mismatch after saving the report. Otherwise differences are observations, not failures of the HTTP protocol. `eval_parity.py` remains a four-task qualitative sampler; it is not this comparator.

## Opt3 microbenchmarks

Use the final image on an **idle** SM120 with at least 6.5 GiB free, not a production GPU carrying a model. The scripts use the installed `nemo_opt3` dispatchers and production shared library. They compare CUDA graph replay times and report numerical differences, not application-level speedups or a proof of bitwise identity. The BF16 test uses generated matrices at supported sizes. The MoE test loads layer 34 from the checkpoint. These are ports of the original lab tools; retest timings on your target hardware.

```bash
(
  set -e
  for test in bench_opt3_bf16.py bench_opt3_moe_v3.py; do
    docker run --rm --gpus all --ipc=host \
      -v "$MODEL_DIR:/model:ro" -v "$PWD/bench:/bench:ro" \
      --entrypoint python3 nemochonk-vllm:sm120-unified3 "/bench/$test"
  done
)
```

To check the comparison, parsing and launcher behavior locally without Docker or a GPU, run `python3 -m unittest discover -s tests -v`.
