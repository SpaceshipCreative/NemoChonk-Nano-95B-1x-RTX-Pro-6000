# NemoChonk-Nano-95B on 1× RTX PRO 6000 Blackwell (`sm_120a`)

Reproducible Docker build, custom Blackwell `sm_120a` CUDA/Triton kernels, sequential SHA256-locked vLLM patches, benchmarks, and production serving recipe for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano Preview — 95.2B total / 6.7B active MoE + hybrid GDP/Sparse-MQA + MTP-3) on a single **96 GiB NVIDIA RTX PRO 6000 Blackwell Max-Q (280 W power cap)**.

**Zero extra weight quantization:** every layer runs on **100% native checkpoint weights** — native `bfloat16` dense/attention/router/`lm_head` weights and native packed `mxfp4` routed experts (`MarlinExperts` layout, zero extra VRAM) — with **`10/10` identical greedy token streams across 4,810 tokens** vs the unmodified raw BF16+MXFP4 reference.

---

## Measured Results (280 W Max-Q Cap, Native BF16 + MXFP4 Weights)

Hardware: 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, 96 GiB GDDR7, power-capped to `280 W`, `--gpu-memory-utilization 0.82` leaving ~15 GiB VRAM free for co-resident embed/rerank/decision containers; `15.93 GiB` FP8 DS-MLA KV cache = **2,268,115 tokens**, `8.65×` concurrency at `262,144` context).

### Decode & Prefill Throughput Progression

| Stack | `c1` Decode (tok/s) | `c4` Decode (tok/s) | `c16` Decode (tok/s) | `c32` Decode (tok/s) | `65K` Prefill (tok/s / TTFT) | `131K` Prefill (tok/s / TTFT) | `240K` Prefill (tok/s / TTFT) | Active DRAM (`c1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock upstream vLLM `ca8a384c5` (`baseline_stock.json`) | `107.1` | `256.2` | `685.9` | `950.9` | `8,213` (`7.97 s`) | `7,715` (`16.96 s`) | `6,910` (`34.67 s`) | — |
| Native BF16 + MXFP4 (`raw-bf16-v1`, unoptimized) | `111.8` | `359.0` | `896.7` | `1,324.7` | `7,884` | — | — | `56.6%` |
| `raw-unified1` (overlap + `fused_act` + `index4` + `gate_bf16`) | `124.5` | `378.6` | `920.1` | `1,389.3` | `12,733` (`5.15 s`) | `12,161` (`10.78 s`) | `11,035` (`21.76 s`) | `59.9%` |
| `raw-unified2` (+ SM120 GDP + Draft Meta + PR #75718) | `154.5` | `412.4` | `1,087.9` | `1,631.2` | `11,532` (`5.76 s`) | `12,210` (`10.74 s`) | `11,095` (`21.64 s`) | `67.8%` |
| **`raw-unified3` (production v3.1 + Opt3 `sm_120a` kernels)** | **`159.5`** (`153.5–166.9`) | **`427.2`** | **`1,101.5`** | **`1,684.0`** | **`12,566`** (`5.22 s`) | **`11,989`** (`10.93 s`) | **`10,944`** (`21.94 s`) | **`70.5%`** (p90 **`83%`**) |
| **Gain vs stock upstream `ca8a384c5`** | **`1.49×`** (`+49%`) | **`1.67×`** (`+67%`) | **`1.61×`** (`+61%`) | **`1.77×`** (`+77%`) | **`1.53×`** (`+53%`) | **`1.55×`** (`+55%`) | **`1.58×`** (`+58%`) | — |

### Parity, Quality & Thermal Verification (`raw-unified3`)

- **Greedy exactness vs unmodified raw BF16+MXFP4 reference:** `10/10` identical token streams (`token_streams_different = 0` across `4,810` generated tokens).
- **Long-context needle QA & tool calling (`bench/results/raw_unified3_longqa.json`):**
  - `ledger-1700` (`24,070` input tokens): **PASS** (`5.47 s`)
  - `ledger-5600` (`79,025` input tokens): **PASS** (`7.07 s`)
  - Native Mistral tool calling (`lookup_shipment`): **PASS** (`0.37 s`)
- **Thermals at 280 W cap (`bench/results/raw_unified3_power.json`):** `63.4 °C` (`c1`) → `69.3 °C` (`c32`) → `71.5 °C` (`65K` prefill), **`0` thermal throttling samples** across the entire sweep (`SM 1,459–1,888 MHz`, `MEM 13,365 MHz`).
- **Memory footprint (`--gpu-memory-utilization 0.82`):** `60.15 GiB` model weights (61.02 GiB total consumed), `0.97 GiB` peak activations, `0.59 GiB` CUDA graphs, `15.93 GiB` FP8 DS-MLA KV cache (`2,268,115` tokens).

---

## Kernel & Patch Architecture

All optimizations are opt-in via environment variables (default `0` in code, enabled in `scripts/serve.sh`), preserve native checkpoint weights, and are applied via SHA256-locked installers during `docker build`.

### Custom `sm_120a` C/CUDA Kernels (`kernels/`)

| Component | Files | What It Does |
|---|---|---|
| **Opt3 MXFP4 MoE GEMV + CCCL `lm_head`** | `kernels/opt3/sm120_opt3_kernels.cu`, `patches/06_unified3/nemo_opt3.py` | 1. **`sm120_mxfp4_moe_forward_c`** (`M <= 8`): native Blackwell `sm_120a` hardware FP4 unpack (`cvt.rn.f16x2.e2m1x2`), reads Marlin's in-memory repacked weights/scales directly (zero extra VRAM), fuses bit-exact `clamped_relu2(16)` inside W1, uses streaming `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` loads + 12-CTA deterministic FP32→BF16 reduce (`aa_diff == 0`).<br>2. **`sm120_bf16_gemv_k3072_c/_f32_c`** (`M in {1, 2}`): CCCL 3.2 `cub::WarpReduce<float>` single-pass BF16 `lm_head [262144, 3072]` GEMV (**`1,598.4 GB/s` / `95.51%` NCU DRAM**), plus zero-copy Split-N `lm_head` for `M in 4..128` supporting NemoChonk's `float32` head output.<br>3. **`NEMO_SM120_LL_BF16_LINEAR=1`**: routes non-overlapped winning BF16 linear shapes (`(3072,768)`, `(3072,1536)`, `(4864,3072)`, `(3072,4096)`, `(12288,3072)`) to CuTe-DSL SM120 `ll_bf16_gemm` with pre-capture warmup. |
| **SM120 Fused Rank-3 Householder GDP** | `kernels/gdp/nemochonk_gdp_sm120.cu`, `nemochonk_gdp_sm120.py` | Drop-in `sm_120a` FP32-state replacement for `flashinfer.cake_gdp.cake_gated_delta_product_mtp`, plus small-N BF16/FP32 gate GEMVs (`w_decay_beta`, `wk_weights_proj`). |
| **SM120 Zero-Plane 12+4 BF16 Compression** *(opt-in)* | `kernels/zplane/zplane_bf16_sm120.cu`, `kernels/vmm_l2/vmm_comp_alloc_sm120.c` | Bit-exact 12+4 BF16 / 24+8 FP32 kernels backed by a zero-dependency CUDA VMM `CU_MEM_ALLOCATION_COMP_GENERIC=1` allocator for Blackwell L2-ROP lossless compression. Included & wired, left OFF by default in `serve.sh` (`VLLM_MOET_ZPLANE_BF16=0`) because Opt3 wins across `c4–c32` and `65K` prefill (toggle to `1` if benchmarking pure `c1`). |

### Sequential Native-Weight vLLM Patches (`patches/`)

1. **`01_native_bf16/retain_bf16.py`:** Disables `mxfp8_linears` conversion so all 433 dense/attention/router/`lm_head` layers load natively in `bfloat16` while the 28 main + 1 MTP routed MoE layers remain packed `mxfp4` (`MarlinExperts`).
2. **`02_fullgraph/` + `03_combo_narrow/`:** Opt-in TP=1 side-stream overlap of `shared_experts` with routed MoE inside CUDA-graph capture, restricted to batch sizes `(1, 2, 4, 8)` with same-stream guard.
3. **`04_unified1/`:**
   - `NEMO_TP1_FUSED_ACT=1` (`nemo_fused.py`): int64-safe Triton kernel for bit-exact mid-round BF16 `clamped_relu2(16)` across all `M` (prefill + decode).
   - `NEMO_SM120_INDEX4=1` (`nemo_index4.py`): bit-exact 4-head DSA prefill indexer scorer reading only the 4 real indexer heads instead of DeepGEMM's 32-head zero-padded tensor (`0` mismatches across `239,797,248` FP32 scores; cuts 240K prefill from `34.7 s → 21.9 s`).
   - `NEMO_TP1_DOWN_OVERLAP=1`: overlaps `routed_expert_down_proj` + `shared_experts` on the side stream with router logits on the main stream (`M in {1, 2, 4, 8}`).
   - `NEMO_SM120_GATE_BF16=1`: keeps router `GateLinear` weights in native BF16 on SM120 for `ll_bf16` / FP32 accumulation.
4. **`05_unified2/`:**
   - `NEMO_MTP_PR75718=1`: `shortcut_in = residual.clone()` fix in `mtp.py`.
   - `VLLM_MOET_SPARSE_MQA_DRAFT_META=1`: unbroken single-graph MTP drafting metadata in `sparse_mqa.py`.
   - `VLLM_MOET_GDP_SM120=1`: wires `kernels/gdp` into `gdp.py` and `indexer.py`.
5. **`06_unified3/`:** Installs `nemo_opt3.py` into `vllm/model_executor/layers/` with module-level cached flags and pre-graph warmup hooks in `moe.py`, `logits_processor.py`, `linear.py`, and `kernel_warmup.py`.

---

## Quick Start

### Prerequisites

- NVIDIA RTX PRO 6000 Blackwell (`sm_120` / `sm_120a`, 96 GiB VRAM), CUDA 13.x driver, Docker with NVIDIA Container Toolkit.
- Local checkpoint of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (default mount: `/opt/models/NemoChonk-Preview`).

### 1. Build the Image

Everything compiles from source inside Docker (no prebuilt `.so` binaries checked into git):

```bash
./scripts/build.sh
# Default tag: nemochonk-vllm:sm120-unified3
```

If you already have a local `nemochonk-vllm:ca8a384c5` base image (vLLM `0.36.0rc1.dev386+gca8a384c5` + `mistral-common[image]>=2.0.0rc1`), skip the pip layer with:

```bash
VLLM_BASE=nemochonk-vllm:ca8a384c5 ./scripts/build.sh
```

### 2. Launch the Optimized Server

```bash
MODEL_DIR=/opt/models/NemoChonk-Preview \
CACHE_DIR=/opt/nemochonk/cache \
HOST=127.0.0.1 PORT=30000 \
./scripts/serve.sh
```

Dedicated single-model GPU? Raise `GPU_MEMORY_UTILIZATION=0.90` for even larger KV cache headroom.

### 3. Verify & Benchmark

```bash
# Quick health, reasoning_effort=low, prompt-only JSON, and streaming smoke test
./scripts/verify.sh

# Full latency / prefill / concurrency sweep
python3 bench/bench_nemochonk.py --out bench/results/my_run.json

# Uncached 65K / 131K / 240K prefill TTFT sweep
python3 bench/long_prefill_ab.py

# 24K & 79K ledger needle QA + tool calling
python3 bench/nemo_qa_long.py

# 4-task reasoning/code/math/science parity check
python3 bench/eval_parity.py
```

---

## Critical Serving & Client Notes (Read Before Deploying!)

Full details and gateway/Hindsight configs are in **[`docs/client-and-gateway-notes.md`](docs/client-and-gateway-notes.md)** — the three highest-impact takeaways:

1. **Pass top-level `reasoning_effort`, NEVER `chat_template_kwargs`:**
   - NemoChonk's Mistral v15 `tekken.json` tokenizer accepts `"reasoning_effort": "low" | "high" | "max"` (**default `"high"`**, no `"none"`).
   - Gateways with `compat.should_drop_params: true` (including Bifrost's default) silently strip `chat_template_kwargs`, causing every request to fall back to `high` effort (60–120 s per structured call). Switching to top-level `"reasoning_effort": "low"` cut live Hindsight+Bifrost latency from **13.1 s → 5.5 s** overall (**60.8 s → 21.4 s** on NemoChonk chat calls).
2. **Use Mistral's recommended sampling parameters:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005` (old `0.7 / 0.95` defaults increased thinking length ~50% on identical prompts).
3. **Avoid `response_format: {"type": "json_object"}` with MTP enabled:** In vLLM `ca8a384c5`, xgrammar structured outputs can intermittently collide with MTP speculative tokens (`HTTP 500: Structured output grammar rejected tokens`). Put the JSON schema in the prompt instead (for Hindsight with `provider=openai`, set `HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE=false`).

---

## Runtime Environment Flags

All kernel/patch flags default to `0` in the image and are enabled by `scripts/serve.sh`:

| Variable | Default in `serve.sh` | Purpose |
|---|---:|---|
| `NEMO_TP1_GRAPH_OVERLAP` | `1` | TP=1 CUDA-graph overlap of `shared_experts` and routed MoE (`M in 1,2,4,8`) |
| `NEMO_TP1_DOWN_OVERLAP` | `1` | Overlap `routed_expert_down_proj` + `shared_experts` on side stream |
| `NEMO_TP1_FUSED_DECODE` | `1` | Fused decode activation path |
| `NEMO_TP1_FUSED_ACT` | `1` | Int64-safe bit-exact clamped ReLU² Triton kernel for all `M` |
| `NEMO_SM120_INDEX4` | `1` | Bit-exact 4-head SM120 DSA prefill indexer scorer |
| `NEMO_SM120_GATE_BF16` | `1` | Native BF16 router `GateLinear` with SM120 `ll_bf16` / FP32 accumulation |
| `NEMO_MTP_PR75718` | `1` | MTP `residual.clone()` correctness fix |
| `VLLM_MOET_SPARSE_MQA_DRAFT_META` | `1` | Unbroken single-graph MTP drafting metadata |
| `VLLM_MOET_GDP_SM120` | `1` | Native `sm_120a` Fused Rank-3 Householder GDP decode kernel |
| `NEMO_SM120_MXFP4_GEMV` | `1` | `sm_120a` hardware-E2M1 Marlin-layout MXFP4 MoE GEMV (`M <= 8`) |
| `NEMO_SM120_LMHEAD_OPT` | `1` | CCCL `WarpReduce` BF16 `lm_head` GEMV (`M in 1..2`) + zero-copy Split-N (`M in 4..128`) |
| `NEMO_SM120_LL_BF16_LINEAR` | `1` | CuTe-DSL SM120 `ll_bf16_gemm` on non-overlapped winning shapes |
| `VLLM_MOET_ZPLANE_BF16` | `0` | Optional Zero-Plane 12+4 VMM-compressed BF16 linear (off in `unified3`) |
| `VLLM_MOET_ZPLANE_BF16_HEAD` | `0` | Optional Zero-Plane 12+4 `lm_head` (off in `unified3`) |

---

## Repository Layout

```text
├── Dockerfile                       # Unified source build (vLLM ca8a384c5 + 4 SM120a libs + 6 patch stages)
├── scripts/
│   ├── build.sh                     # Build Docker image (supports VLLM_BASE reuse)
│   ├── serve.sh                     # Production container launcher (parameterized, zero hardcoded IPs)
│   └── verify.sh                    # Post-launch health / reasoning_effort / JSON / streaming smoke check
├── kernels/
│   ├── opt3/                        # sm120_opt3_kernels.cu (MXFP4 MoE GEMV + CCCL lm_head GEMV)
│   ├── gdp/                         # nemochonk_gdp_sm120.cu/.py + test_gdp_sm120.py
│   ├── zplane/                      # Opt-in Zero-Plane 12+4 BF16/FP32 CUDA kernels + vLLM patcher
│   └── vmm_l2/                      # Zero-dependency CUDA VMM COMP_GENERIC=1 allocator
├── patches/                         # Sequential SHA256-locked native-weight vLLM patches (01..06)
├── bench/                           # Benchmark, parity, needle-QA, microbench scripts & JSON results
└── docs/
    └── client-and-gateway-notes.md  # Mistral v15 reasoning_effort, sampling, Bifrost, MTP+xgrammar, Hindsight
```

## License

Apache 2.0 (see `LICENSE`).
