"""SM120 bit-exact fused routed clamped ReLU^2 activation (int64-safe for all M, decode & prefill).
Preserves vLLM's exact mid-round BF16 point: relu(bf16(16 * tanh(fp32(x) / 16)))^2 -> bf16.
No LUT, no weight conversion, no routing change, no altered accumulation.
"""
import torch
from torch._subclasses.fake_tensor import FakeTensor
from vllm.triton_utils import triton, tl, tldevice
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    ApplyMoEActivationConfig,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm

ACT = MoEActivation.CLAMPED_RELU2_NO_MUL
CFG = ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0)
D = torch.bfloat16
HITS = 0


@triton.jit
def _native_midround_16(x, y, BS: tl.constexpr):
    # Whole blocks only. On ML5 all routed MoE rows have width 4096 (divisible by 128..1024).
    i = tl.program_id(0).to(tl.int64) * BS + tl.arange(0, BS)
    a = tl.load(x + i).to(tl.float32)
    h = (16.0 * tldevice.tanh(a * 0.0625)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, h, tl.PropagateNan.ALL)
    tl.store(y + i, (r * r).to(tl.bfloat16))


def run(y, x, bs=None):
    global HITS
    n = x.numel()
    if not (
        x.is_cuda
        and x.device == y.device
        and x.dtype == y.dtype == D
        and x.ndim == 2
        and x.shape == y.shape
        and x.shape[1] == 4096
        and n > 0
        and x.is_contiguous()
        and y.is_contiguous()
        and not torch.compiler.is_compiling()
        and not isinstance(x, FakeTensor)
        and not isinstance(y, FakeTensor)
    ):
        return False
    if bs is None:
        bs = 128 if n <= 262144 else 1024
    assert bs in (128, 256, 512, 1024) and n % bs == 0
    _native_midround_16[(n // bs,)](x, y, bs, num_warps=4)
    HITS += 1
    return True


def eligible(ex, act, kw):
    return (
        type(ex) is mm.MarlinExperts
        and act == ACT
        and ex.quant_config.use_mxfp4_w4a16
        and not ex.emulate_mxfp8_activations
        and ex.activation_config.activation_clamped_relu2_limit == 16.0
        and kw.get("expert_map") is None
        and kw.get("valid_token_counts") is None
    )


def probe():
    from vllm.models.mistral.mistral_large5.nvidia.mlp import _clamped_relu2

    x = torch.arange(65536, dtype=torch.int32, device="cuda").short().view(D).reshape(16, 4096)
    y = torch.empty_like(x)
    apply_moe_activation(ACT, y, x, activation_config=CFG)

    def compare(y, z):
        a = y.view(torch.int16).flatten()
        b = z.view(torch.int16).flatten()
        ids = (a != b).nonzero().flatten()
        return dict(
            n=a.numel(),
            different=ids.numel(),
            finite_bad=int((x.flatten()[ids].isfinite()).sum()),
            examples=[[i, (int(a[i]) & 65535), (int(b[i]) & 65535)] for i in ids[:5].tolist()],
        )

    res = {"shared_without_mid_round": compare(y, _clamped_relu2(x, 16.0)), "blocks": {}}
    for bs in (128, 256, 512, 1024):
        z = torch.empty_like(x)
        z.view(torch.int16).copy_(~y.view(torch.int16))
        assert run(z, x, bs)
        res["blocks"][bs] = compare(y, z)
    return res
