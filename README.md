# NemoChonk Nano 95B on one RTX PRO 6000 Blackwell

Run [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) with vLLM on a single **96 GiB RTX PRO 6000 Blackwell Max-Q**. This recipe combines a native-weight loader, six patch stages and custom SM120a kernels for the hybrid GDP / sparse-MQA model. The tested configuration uses MTP-3, a 262,144-token context and a 280 W board power limit.

**No additional weight quantization.** Dense linears and the output head retain their checkpoint BF16 weights; routed experts retain packed MXFP4 weights and scales. The FP8 KV cache is a separate choice. This is a statement about stored weights, not a promise of identical outputs.

[Quick start](#quick-start) · [Measurement and validation guide](docs/validation.md) · [Kernel details](#kernel--patch-architecture) · [Client and gateway notes](docs/client-and-gateway-notes.md)

## Performance at 280 W

**159.5 tok/s** for one coding request, **1,684.0 tok/s aggregate** at 32 concurrent requests. Compared with the **native-weight baseline** (loader change, before our speed optimizations) on the same workload, the final stack delivered **42.7% more c1 throughput** and **50.8% higher 65K prefill throughput**. These are historical measurements of whole configurations, not isolated kernel gains or speedups over stock vLLM.

| Phase (tok/s) | Native BF16 + MXFP4 | Unified1 | Unified2, no Z-Plane | Unified3 v3.1 | vs native |
|---|---:|---:|---:|---:|---:|
| c1 output | 111.8 | 124.5 | 154.5 | **159.5** | **+42.7%** |
| c4 aggregate | 359.0 | 378.6 | 412.4 | **427.2** | **+19.0%** |
| c16 aggregate | 896.7 | 920.1 | 1,087.9 | **1,101.5** | **+22.8%** |
| c32 aggregate | 1,324.7 | 1,389.3 | 1,631.2 | **1,684.0** | **+27.1%** |
| 65,547-token prefill | 7,884.1 | 11,058.1 | 11,134.5 | **11,891.7** | **+50.8%** |

The chat probe used a 73-token prompt at c1 and 74 tokens per request at c4–c32, with 512 output tokens each. Output throughput includes time to first token (TTFT). c1 is the mean of three requests; other concurrency levels are one synchronized burst each. Prefill is the uncached prompt token count divided by first-token time (bounded by stream completion if the single output token was hidden). [Phase data](bench/results/native_study.json) · [Recompute the table](bench/compare.py) with `python3 bench/compare.py --study`.

**Latency tradeoff:** median short-prompt c1 TTFT rose from **84.4 to 144.2 ms** while mean post-first-token decode improved from **113.7 to 166.7 tok/s**. Three runs do not establish the cause. The biggest c1 jump came in Unified2 as draft acceptance rose from 35.8% to 42.7%. [What changed at each stage](docs/validation.md#profiling-findings).

**Stock is a different experiment.** The [upstream ca8a384c5 run](bench/results/baseline_stock.json) measured 107.1 tok/s at c1 and 950.9 at c32 using random text completions (~512 in, 256 out). Its prefill corpus also differed. Do not compute a speedup against those numbers. Use the [matched A/B protocol](docs/validation.md#matched-stock-vs-optimized-run) for a new comparison.

### Long context and serving envelope

The [separate cold-prefill sweep](bench/results/raw_unified3_long_prefill.json) used `/v1/completions`, repeated text and two uncached requests per size. Each column reports its own median. The 240K row measures speed, not retrieval accuracy.

| Input tokens | TTFT | Prompt tok/s |
|---:|---:|---:|
| 65,538 | 5.216 s | 12,566.3 |
| 131,078 | 10.933 s | 11,989.2 |
| 240,018 | 21.941 s | 10,944.2 |

- [Ledger retrieval and tool calling](bench/results/raw_unified3_longqa.json): correct ordered identifiers at 24,070 and 79,025 input tokens; one correct `lookup_shipment` call. These are functional checks, not a quality benchmark.
- **Memory:** model loading 60.15 GiB, CUDA graphs 0.59 GiB, KV cache 15.93 GiB (2,268,115 tokens, estimated 8.65× at full context). `--max-num-seqs 32` is a scheduling limit, not 32 simultaneous full-length contexts.
- [Telemetry](bench/results/raw_unified3_power.json): 0 thermal-throttling samples out of 325. Power limiting did occur. The launcher **does not** set the board limit.

## Native checkpoint precision

Stock vLLM at this pin converts selected BF16 tensors to MXFP8 using `.qscale_weight` sidecars. [Stage 1](patches/01_native_bf16/retain_bf16.py) skips only those conversion sidecars, retains the distinct expert `.weight_scale` tensors and rejects dense conversion. The expert kernel reads the Marlin layout directly, unpacking E2M1 in registers rather than storing another quantized copy. It still needs temporary workspace.

| Historical check | Observation |
|---|---:|
| BF16 tensors with conversion sidecars | 112 |
| Values changed after stock MXFP8 conversion and reconstruction | 1,228,185,085 / 1,305,477,120 (94.08%) |
| Values bit-preserved in the native loader CPU → GPU → CPU round trip | 1,305,477,120 / 1,305,477,120 |

The percentages apply to **this subset**, not all parameters or an accuracy score. [Run the audits](docs/validation.md#weight-audits).

**Greedy output is not guaranteed deterministic.** The original first paired pass matched 10/10 returned token-stream hashes. A Unified3 self-repeat matched 9/10. The 4,810 log-probability positions included echoed prompts, **not** 4,810 generated tokens. The generation budget was at most 160 new tokens per pass. [Historical controls and a new generation-only test](docs/validation.md#output-parity).

## Quick start

Requires Docker, NVIDIA Container Toolkit, a compatible CUDA 13.2 driver, an SM120 GPU, Python 3.10+ and `curl` on the host. Tested with driver `620.73.04`, PyTorch `2.14.0+cu132`, vLLM `0.36.0rc1.dev386+gca8a384c5`, `mistral-common==2.0.0rc1`. The wheel and tokenizer dependency are pinned; this is not a lockfile for every transitive dependency.

1. Obtain the [checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) under its own terms. The tested Hugging Face revision is `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Set `MODEL_DIR` to the local directory containing `params.json`, `tekken.json`, `consolidated.safetensors.index.json` and its shards.
2. From the repository root, build and launch on a GPU with enough free memory:

```bash
./scripts/build.sh
export MODEL_DIR=/opt/models/NemoChonk-Preview
CACHE_DIR="$HOME/.cache/nemochonk" ./scripts/serve.sh
./scripts/verify.sh --cache
```

The default tag is `nemochonk-vllm:sm120-unified3`. To reuse a matching unpatched base, set `VLLM_BASE=nemochonk-vllm:ca8a384c5` for the build only. BuildKit can skip the unused pip stage. Legacy Docker may still execute it.

The launcher defaults to **127.0.0.1:30000**, checks the image and checkpoint files, and refuses to stop or overwrite a same-name container. Manage existing services explicitly. There is no API authentication: expose a private IPv4 address with `HOST` only behind appropriate access controls. Set `BASE_URL` (server root without `/v1`) and `MODEL` for the HTTP checks when overriding `HOST`, `PORT` or `SERVED_MODEL_NAME`. `GPU_MEMORY_UTILIZATION=0.82` is a budget, not a guarantee of free VRAM for other services.

3. Check the [kernel activation messages and prefix cache](docs/validation.md#verify-the-serving-path). For optional longer tests, use fresh output paths. Run benchmarks on an otherwise idle server.

```bash
python3 bench/nemo_qa_long.py --out bench/results/my_longqa.json
python3 bench/long_prefill_ab.py bench/results/my_long_prefill.json
python3 bench/nemo_exact.py bench/results/my_greedy.json
python3 bench/nemo_bw_probe.py bench/results/my_probe.json
```

For latency-sensitive chat, send top-level `"reasoning_effort": "low"` (`high` is the model default; `max` is also supported). Low effort does not turn thinking off. The model card recommends `temperature=1.0`, `top_p=1.0`, `min_p=0.005`; greedy verification is intentionally different. With this MTP build, grammar-constrained JSON can fail. Prompt for JSON and validate it on the client. See [gateway and Hindsight settings](docs/client-and-gateway-notes.md).

## Kernel & Patch Architecture

The native loader is installed at build time. Stage 1 checks exact source matches; subsequent patches also use SHA256 guards. Runtime switches select fast paths, not a stock loader.

### Custom `sm_120a` C/CUDA Kernels (`kernels/`)

| Component | Files | What It Does |
|---|---|---|
| **Opt3 MXFP4 MoE GEMV + CCCL `lm_head`** | `kernels/opt3/sm120_opt3_kernels.cu`, `patches/06_unified3/nemo_opt3.py` | 1. **`sm120_mxfp4_moe_forward_c`** (`M <= 8`): native Blackwell `sm_120a` hardware FP4 unpack (`cvt.rn.f16x2.e2m1x2`), reads Marlin's in-memory repacked weights/scales directly (no duplicate weight buffer), fuses bit-exact `clamped_relu2(16)` inside W1, uses streaming `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` loads + 12-CTA deterministic FP32→BF16 reduce (`aa_diff == 0`).<br>2. **`sm120_bf16_gemv_k3072_c/_f32_c`** (`M in {1, 2}`): CCCL 3.2 `cub::WarpReduce<float>` single-pass BF16 `lm_head [262144, 3072]` GEMV (**`1,598.4 GB/s` / `95.51%` NCU DRAM**), plus zero-copy Split-N `lm_head` for `M in 4..128, except 12` supporting NemoChonk's `float32` head output.<br>3. **`NEMO_SM120_LL_BF16_LINEAR=1`**: routes non-overlapped winning BF16 linear shapes (`(3072,768)`, `(3072,1536)`, `(4864,3072)`, `(3072,4096)`, `(12288,3072)`) to CuTe-DSL SM120 `ll_bf16_gemm` with pre-capture warmup. |
| **SM120 Fused Rank-3 Householder GDP** | `kernels/gdp/nemochonk_gdp_sm120.cu`, `nemochonk_gdp_sm120.py` | Drop-in `sm_120a` FP32-state replacement for `flashinfer.cake_gdp.cake_gated_delta_product_mtp`, plus small-N BF16/FP32 gate GEMVs (`w_decay_beta`, `wk_weights_proj`). |
| **SM120 Zero-Plane 12+4 BF16 Compression** *(opt-in)* | `kernels/zplane/zplane_bf16_sm120.cu`, `kernels/vmm_l2/vmm_comp_alloc_sm120.c` | Bit-exact 12+4 BF16 / 24+8 FP32 kernels backed by a zero-dependency CUDA VMM `CU_MEM_ALLOCATION_COMP_GENERIC=1` allocator for Blackwell L2-ROP lossless compression. Included & wired, left OFF by default in `serve.sh` (`VLLM_MOET_ZPLANE_BF16=0`) to preserve KV capacity; see the [Unified2 tradeoff](docs/validation.md#zero-plane-tradeoff). |

### Sequential Native-Weight vLLM Patches (`patches/`)

1. **`01_native_bf16/retain_bf16.py`:** Disables `mxfp8_linears` conversion so dense weights load natively in `bfloat16` (433 target and 12 draft linears in the backend logs) while the 28 main + 1 MTP routed MoE layers remain packed `mxfp4` (`MarlinExperts`).
2. **`02_fullgraph/` + `03_combo_narrow/`:** Opt-in TP=1 side-stream overlap of `shared_experts` with routed MoE inside CUDA-graph capture, restricted to batch sizes `(1, 2, 4, 8)` with same-stream guard.
3. **`04_unified1/`:**
   - `NEMO_TP1_FUSED_ACT=1` (`nemo_fused.py`): int64-safe Triton kernel for bit-exact mid-round BF16 `clamped_relu2(16)` across all `M` (prefill + decode).
   - `NEMO_SM120_INDEX4=1` (`nemo_index4.py`): bit-exact 4-head DSA prefill indexer scorer reading only the 4 real indexer heads instead of DeepGEMM's 32-head zero-padded tensor (`0` mismatches across `239,797,248` FP32 scores in the scorer test, not a top-k determinism guarantee).
   - `NEMO_TP1_DOWN_OVERLAP=1`: overlaps `routed_expert_down_proj` + `shared_experts` on the side stream with router logits on the main stream (`M in {1, 2, 4, 8}`).
   - `NEMO_SM120_GATE_BF16=1`: keeps router `GateLinear` weights in native BF16 on SM120 for `ll_bf16` / FP32 accumulation.
4. **`05_unified2/`:**
   - `NEMO_MTP_PR75718=1`: `shortcut_in = residual.clone()` fix in `mtp.py`.
   - `VLLM_MOET_SPARSE_MQA_DRAFT_META=1`: unbroken single-graph MTP drafting metadata in `sparse_mqa.py`.
   - `VLLM_MOET_GDP_SM120=1`: wires `kernels/gdp` into `gdp.py` and `indexer.py`.
5. **`06_unified3/`:** Installs `nemo_opt3.py` into `vllm/model_executor/layers/` with module-level cached flags and pre-graph warmup hooks in `moe.py`, `logits_processor.py`, `linear.py`, and `kernel_warmup.py`.

---

## Runtime Environment Flags

The following defaults are set by `scripts/serve.sh` at startup:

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
| `NEMO_SM120_LMHEAD_OPT` | `1` | CCCL `WarpReduce` BF16 `lm_head` GEMV (`M in 1..2`) + zero-copy Split-N (`M in 4..128, except 12`) |
| `NEMO_SM120_LL_BF16_LINEAR` | `1` | CuTe-DSL SM120 `ll_bf16_gemm` on non-overlapped winning shapes |
| `VLLM_MOET_ZPLANE_BF16` | `0` | Optional Zero-Plane 12+4 VMM-compressed BF16 linears **and head** |
| `VLLM_MOET_ZPLANE_LMHEAD` | `0` | Request Zero-Plane for the head alone; disable Opt3 head when isolating this path |

---

## License

[Apache 2.0](LICENSE) for the recipe. The model weights are distributed separately under their own terms.
