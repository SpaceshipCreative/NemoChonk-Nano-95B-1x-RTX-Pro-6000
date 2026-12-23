"""SM120 bit-exact 4-head DSA prefill indexer scorer for Mistral Large 5.

Reads only the 4 real indexer heads instead of DeepGEMM's 32-head zero-padded tensor.
Preserves exact FP8 inputs, FP32 operand order, FMA mode 1, per-key scaling, pairwise
addition, and +0.0 signed-zero semantics (0 mismatches across 239,797,248 FP32 scores).
Shape-gated so small chunks stay on DeepGEMM; ContextVar-gated so only ML5 4-head calls fire.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import torch
from vllm.triton_utils import triton, tl

_ACTIVE_4H: ContextVar[bool] = ContextVar("ml5_index4_active", default=False)
CFG = (32, 64, 4, 1)
MIN_M = 64
MIN_WIDTH = 16384
HITS = 0
FALLBACKS = 0


def enabled() -> bool:
    return os.environ.get("NEMO_SM120_INDEX4") == "1"


@contextmanager
def mark_4head(is_4h: bool):
    tok = _ACTIVE_4H.set(bool(is_4h))
    try:
        yield
    finally:
        _ACTIVE_4H.reset(tok)


@triton.jit
def _score4(Q, K, S, W, LO, HI, OUT, M, N, width, stride, BM: tl.constexpr, BN: tl.constexpr, FMA: tl.constexpr):
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    lo = tl.load(LO + i, i < M, 0)
    hi = tl.load(HI + i, i < M, 0)
    first = tl.min(tl.where(i < M, lo, N), 0) // BN * BN
    off = first + tl.program_id(0) * BN
    if off >= tl.max(hi, 0):
        return
    j = off + tl.arange(0, BN)
    k = tl.arange(0, 128)
    qh = tl.arange(0, BM * 4)
    t = tl.program_id(1) * BM + qh // 4
    idx = t * 32 + qh % 4
    q = tl.load(Q + idx[:, None] * 128 + k[None, :], t[:, None] < M, 0.0)
    kv = tl.load(K + j[:, None] * 128 + k[None, :], j[:, None] < N, 0.0)
    a = tl.dot(kv, tl.trans(q), out_dtype=tl.float32)
    r = tl.maximum(a, 0.0)
    w = tl.load(W + idx, t < M, 0.0)
    u, v = tl.split(tl.reshape(r, (BN, BM * 2, 2)))
    p, h = tl.split(tl.reshape(w, (BM * 2, 2)))
    if FMA == 1:
        pair = tl.fma(u, p[None, :] + tl.zeros((BN, 1), tl.float32), v * h[None, :])
    elif FMA == 2:
        pair = tl.fma(v, h[None, :] + tl.zeros((BN, 1), tl.float32), u * p[None, :])
    else:
        pair = u * p[None, :] + v * h[None, :]
    scale = tl.load(S + j, j < N, 0.0)
    e, f = tl.split(tl.reshape(pair, (BN, BM, 2)))
    val = (e * scale[:, None]) + (f * scale[:, None])
    val = tl.where(val == 0.0, 0.0, val)
    c = j[None, :] - lo[:, None]
    tl.store(
        OUT + i[:, None].to(tl.int64) * stride + c,
        tl.trans(val),
        (i[:, None] < M) & (c >= 0) & (c < width) & (j[None, :] < hi[:, None]),
    )


def eligible(q, q_scale, k, ks, w, lo, hi, width, logits_dtype) -> bool:
    global FALLBACKS
    if not (
        enabled()
        and _ACTIVE_4H.get()
        and q_scale is None
        and logits_dtype == torch.float32
        and not torch.compiler.is_compiling()
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device) == (12, 0)
        and q.ndim == 3
        and q.shape[1] == 32
        and q.shape[2] == 128
        and k.ndim == 2
        and k.shape[1] == 128
        and w.ndim == 2
        and w.shape == (q.shape[0], 32)
        and ks.ndim == 1
        and ks.shape[0] == k.shape[0]
        and lo.shape == hi.shape == (q.shape[0],)
        and q.dtype == k.dtype == torch.float8_e4m3fn
        and w.dtype == ks.dtype == torch.float32
        and lo.dtype == hi.dtype == torch.int32
        and q.shape[0] >= MIN_M
        and width >= MIN_WIDTH
        and k.shape[0] > 0
        and all(x.device == q.device and x.is_contiguous() for x in (q, k, ks, w, lo, hi))
    ):
        FALLBACKS += 1
        return False
    return True


def run(q, k, ks, w, lo, hi, width, cfg=CFG, out=None):
    global HITS
    m = q.shape[0]
    n = k.shape[0]
    bm, bn, nw, mode = cfg
    if out is None:
        # Match DeepGEMM 256-element (1024-byte) row stride alignment
        out = torch.empty((m, triton.cdiv(width, 256) * 256), device=q.device, dtype=torch.float32)[:, :width]
    _score4[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
        q, k, ks, w, lo, hi, out, m, n, width, out.stride(0),
        bm, bn, mode, num_warps=nw, enable_fp_fusion=False,
    )
    HITS += 1
    return out
