# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 Opt3 runtime optimizations for NemoChonk-Nano-95B-A7B-Preview (v3.1).

All gates default to OFF ("0") so stock behavior is 100% unchanged unless explicitly opted in:
  - NEMO_SM120_MXFP4_GEMV=1      : Hardware-E2M1 Marlin-layout MXFP4 MoE GEMV (m <= 8, 0 extra VRAM)
  - NEMO_SM120_LMHEAD_OPT=1      : CCCL K=3072 BF16->BF16/FP32 GEMV (m in 1..2) + zero-copy Split-N
                                   (m in 4..128, handles NemoChonk's head_dtype=float32!)
  - NEMO_SM120_LL_BF16_LINEAR=1  : CuTe-DSL SM120 ll_bf16_gemm strictly gated to non-overlapped winning shapes

Flags are cached as module-level booleans (zero per-call os.environ overhead); call refresh_flags()
in tests that toggle env vars at runtime.
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import torch

logger = logging.getLogger(__name__)

_LIB: ctypes.CDLL | None | bool = None
_MOE_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_LOGGED_FIRES: set[str] = set()

_DEFAULT_SO = "/opt/vllm-moet/nemochonk_sm120/opt3/libsm120_opt3.so"

# Module-level cached flags (zero per-call os.environ overhead on 433 linears/chunk!)
MXFP4_GEMV_ON: bool = os.environ.get("NEMO_SM120_MXFP4_GEMV", "0") == "1"
LMHEAD_OPT_ON: bool = os.environ.get("NEMO_SM120_LMHEAD_OPT", "0") == "1"
LL_BF16_LINEAR_ON: bool = os.environ.get("NEMO_SM120_LL_BF16_LINEAR", "0") == "1"


def refresh_flags() -> None:
    global MXFP4_GEMV_ON, LMHEAD_OPT_ON, LL_BF16_LINEAR_ON
    MXFP4_GEMV_ON = os.environ.get("NEMO_SM120_MXFP4_GEMV", "0") == "1"
    LMHEAD_OPT_ON = os.environ.get("NEMO_SM120_LMHEAD_OPT", "0") == "1"
    LL_BF16_LINEAR_ON = os.environ.get("NEMO_SM120_LL_BF16_LINEAR", "0") == "1"


# Measured winning shapes for CuTe-DSL SM120 ll_bf16_gemm: (N, K) -> (min_m, max_m)
# Excludes shared_experts.w1 (4096, 3072) and routed_down (768, 3072) which run on the MoE
# side stream and contend with SM120 MXFP4 MoE on the main stream (verified by smoke_u3).
_LL_BF16_WIN_SHAPES: dict[tuple[int, int], tuple[int, int]] = {
    (3072, 768):   (1, 4),  # routed_expert_up_proj (28x, post-MoE)
    (3072, 1536):  (1, 8),  # gdp.wo (32x, non-overlapped)
    (4864, 3072):  (1, 4),  # mqa.qkv (8x, non-overlapped)
    (3072, 4096):  (1, 2),  # mqa.o (8x) & shared.w2 (m<=2 only)
    (12288, 3072): (2, 4),  # dense_ffn.w1 (4x, non-overlapped)
}

_LL_BF16_FN = None
_LL_BF16_CHECKED = False


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_FIRES:
        _LOGGED_FIRES.add(tag)
        logger.info(msg, *args)


def _load_lib() -> ctypes.CDLL | None:
    global _LIB
    if _LIB is not None:
        return _LIB if _LIB is not False else None
    so_path = os.environ.get("NEMO_SM120_OPT3_SO", _DEFAULT_SO)
    if not Path(so_path).is_file():
        _LIB = False
        return None
    try:
        lib = ctypes.CDLL(so_path)
        lib.sm120_mxfp4_moe_forward_c.argtypes = (
            [ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        lib.sm120_mxfp4_moe_forward_c.restype = None
        lib.sm120_bf16_gemv_k3072_c.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        lib.sm120_bf16_gemv_k3072_c.restype = None
        lib.sm120_bf16_gemv_k3072_f32_c.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        lib.sm120_bf16_gemv_k3072_f32_c.restype = None
        _LIB = lib
        return lib
    except Exception:
        _LIB = False
        return None


def mxfp4_gemv_enabled() -> bool:
    return MXFP4_GEMV_ON


def lmhead_opt_enabled() -> bool:
    return LMHEAD_OPT_ON


def ll_bf16_linear_enabled() -> bool:
    return LL_BF16_LINEAR_ON


def ensure_moe_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _MOE_SCRATCH.get(idx)
    if bufs is None:
        mid = torch.empty((80, 4096), dtype=torch.bfloat16, device=device)
        part = torch.empty((160, 768), dtype=torch.float32, device=device)
        bufs = (mid, part)
        _MOE_SCRATCH[idx] = bufs
    return bufs


def try_mxfp4_moe_forward(
    experts_runner,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
) -> torch.Tensor | None:
    """Fast SM120a hardware-E2M1 Marlin-layout MoE GEMV for M in 1..8 (TP=1, native MXFP4)."""
    if not MXFP4_GEMV_ON:
        return None
    if routed_input.ndim != 2:
        return None
    m, k = routed_input.shape
    if m < 1 or m > 8 or k != 768:
        return None
    if routed_input.dtype != torch.bfloat16 or not routed_input.is_cuda:
        return None
    if router_logits.ndim != 2 or router_logits.shape != (m, 512):
        return None

    re_mod = getattr(experts_runner, "routed_experts", None)
    router = getattr(experts_runner, "router", None)
    if re_mod is None or router is None:
        return None
    if getattr(experts_runner, "tp_size", 1) != 1 or getattr(experts_runner, "ep_size", 1) != 1:
        return None
    w13 = getattr(re_mod, "w13_weight", None)
    s13 = getattr(re_mod, "w13_weight_scale", None)
    w2 = getattr(re_mod, "w2_weight", None)
    s2 = getattr(re_mod, "w2_weight_scale", None)
    if w13 is None or s13 is None or w2 is None or s2 is None:
        return None
    if (
        getattr(re_mod, "w13_bias", None) is not None
        or getattr(re_mod, "w2_bias", None) is not None
    ):
        return None
    if (
        w13.shape != (512, 48, 8192)
        or w13.dtype != torch.int32
        or s13.shape != (512, 24, 4096)
        or s13.element_size() != 1
        or w2.shape != (512, 256, 1536)
        or w2.dtype != torch.int32
        or s2.shape != (512, 128, 768)
        or s2.element_size() != 1
    ):
        return None

    lib = _load_lib()
    if lib is None:
        return None

    idx = routed_input.device.index
    if idx not in _MOE_SCRATCH:
        if torch.cuda.is_current_stream_capturing():
            return None
        ensure_moe_scratch(routed_input.device)
    mid_buf, part_buf = _MOE_SCRATCH[idx]

    topk_weights, topk_ids = router.select_experts(
        hidden_states=routed_input, router_logits=router_logits
    )
    if topk_ids.shape != (m, 10) or topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        return None
    if not routed_input.is_contiguous():
        routed_input = routed_input.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    out = torch.empty((m, 768), dtype=torch.bfloat16, device=routed_input.device)
    stream = torch.cuda.current_stream(routed_input.device).cuda_stream
    lib.sm120_mxfp4_moe_forward_c(
        routed_input.data_ptr(),
        w13.data_ptr(),
        s13.data_ptr(),
        w2.data_ptr(),
        s2.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        mid_buf.data_ptr(),
        part_buf.data_ptr(),
        out.data_ptr(),
        m,
        10,
        stream,
    )
    _log_once("mxfp4_moe", "[nemo_opt3] SM120 MXFP4 MoE GEMV active (first M=%d)", m)
    return out


def try_lmhead_opt(
    lp,
    lm_head,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Fast SM120 lm_head for [262144, 3072] BF16 -> BF16 or FP32 (NemoChonk head_dtype=float32!).
      - M in {1, 2}  : CCCL K=3072 single-pass BF16->BF16/FP32 GEMV (95.5% NCU DRAM, ~1,008 us)
      - M in 4..128  : Zero-copy Split-N torch.mm schedule eliminating the M=16..96 cuBLAS cliff
                       (e.g. M=32: 1,765 -> 1,153 us [-612 us], M=64: 1,952 -> 1,262 us [-690 us]!)
    """
    if not LMHEAD_OPT_ON:
        return None
    if embedding_bias is not None:
        return None
    head_dtype = lp.head_dtype
    if head_dtype not in (None, torch.bfloat16, torch.float32):
        return None
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.shape != (262144, 3072)
        or not weight.is_contiguous()
    ):
        return None
    orig_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, 3072)
    m = flat.shape[0]
    if m < 1 or m > 128 or m == 3 or m == 12:
        return None
    if not flat.is_contiguous():
        flat = flat.contiguous()

    out_dtype = torch.float32 if head_dtype == torch.float32 else torch.bfloat16

    if m in (1, 2):
        lib = _load_lib()
        if lib is None:
            return None
        out = torch.empty((m, 262144), dtype=out_dtype, device=flat.device)
        stream = torch.cuda.current_stream(flat.device).cuda_stream
        if out_dtype == torch.float32:
            lib.sm120_bf16_gemv_k3072_f32_c(
                flat.data_ptr(), weight.data_ptr(), out.data_ptr(), m, 262144, stream
            )
        else:
            lib.sm120_bf16_gemv_k3072_c(
                flat.data_ptr(), weight.data_ptr(), out.data_ptr(), m, 262144, stream
            )
        _log_once("lmhead_cccl", "[nemo_opt3] SM120 CCCL lm_head active (M=%d, out=%s)", m, out_dtype)
        return out.reshape(*orig_shape[:-1], 262144)

    # Zero-copy Split-N cuBLAS schedule tuned on SM120 FP32/BF16 lm_head:
    #   M in 4..7, 25..72  -> s2 (131072 x 2)
    #   M in 13..20, 73..112 -> s4 (65536 x 4)
    #   M in 8..11, 21..24, 113..128 -> s8 (32768 x 8)
    if m <= 7 or (25 <= m <= 72):
        splits = 2
    elif (13 <= m <= 20) or (73 <= m <= 112):
        splits = 4
    else:
        splits = 8

    step = 262144 // splits
    out = torch.empty((m, 262144), dtype=out_dtype, device=flat.device)
    if out_dtype == torch.float32:
        for i in range(splits):
            lo = i * step
            torch.mm(flat, weight[lo:lo + step].t(), out=out[:, lo:lo + step], out_dtype=torch.float32)
    else:
        for i in range(splits):
            lo = i * step
            torch.mm(flat, weight[lo:lo + step].t(), out=out[:, lo:lo + step])
    _log_once(f"lmhead_sp_{splits}", "[nemo_opt3] SM120 Split-%d lm_head active (M=%d, out=%s)", splits, m, out_dtype)
    return out.reshape(*orig_shape[:-1], 262144)


def _get_ll_bf16_fn():
    global _LL_BF16_FN, _LL_BF16_CHECKED
    if _LL_BF16_CHECKED:
        return _LL_BF16_FN
    _LL_BF16_CHECKED = True
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
            is_available,
            ll_bf16_gemm,
        )
        if is_available():
            _LL_BF16_FN = ll_bf16_gemm
    except Exception:
        _LL_BF16_FN = None
    return _LL_BF16_FN


def try_ll_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Dispatch non-overlapped winning small/medium BF16 linears to SM120 CuTe-DSL ll_bf16_gemm."""
    if not LL_BF16_LINEAR_ON:
        return None
    if bias is not None:
        return None
    if x.ndim == 2:
        m = x.shape[0]
        if m > 8:
            return None
        x2d = x
        orig_prefix = None
    else:
        if x.numel() > 8 * x.shape[-1]:
            return None
        x2d = x.reshape(-1, x.shape[-1])
        m = x2d.shape[0]
        if m > 8:
            return None
        orig_prefix = x.shape[:-1]
    if weight.ndim != 2:
        return None
    n, k = weight.shape[0], weight.shape[1]
    bounds = _LL_BF16_WIN_SHAPES.get((n, k))
    if bounds is None or m < bounds[0] or m > bounds[1]:
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    fn = _get_ll_bf16_fn()
    if fn is None:
        return None
    out = fn(x2d, weight, output_dtype=torch.bfloat16)
    _log_once("ll_bf16_lin", "[nemo_opt3] SM120 ll_bf16 linear active (first shape M=%d N=%d K=%d)", m, n, k)
    if orig_prefix is not None:
        return out.reshape(*orig_prefix, n)
    return out


def ll_bf16_extra_warmup_shapes() -> tuple[tuple[int, int], ...]:
    """Return (K, N) tuples for ll_bf16_gemm_kernel.warmup when NEMO_SM120_LL_BF16_LINEAR=1."""
    if not LL_BF16_LINEAR_ON:
        return ()
    return tuple(sorted((k, n) for (n, k) in _LL_BF16_WIN_SHAPES.keys()))
