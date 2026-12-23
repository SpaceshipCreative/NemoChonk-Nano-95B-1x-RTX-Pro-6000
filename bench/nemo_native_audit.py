"""CPU-only comparison of the pinned STOCK vLLM dense loader with the checkpoint."""

import contextlib
import json
import pathlib

import safetensors
import torch
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import MXFP8_VALUE_DTYPE
from vllm.models.mistral.mistral_large5.nvidia.model import quantize_weight_to_mxfp8

if not __debug__:
    raise RuntimeError("This audit requires assertions; do not use python -O")
torch.set_num_threads(6)
root = pathlib.Path("/model")
print(
    "loader dtype",
    MXFP8_VALUE_DTYPE,
    "cpu only",
    not torch.cuda.is_initialized(),
    flush=True,
)
files = sorted(root.glob("*.safetensors"))
assert len(files) == 4
with contextlib.ExitStack() as stack:
    h = [
        stack.enter_context(safetensors.safe_open(str(p), framework="pt", device="cpu"))
        for p in files
    ]
    names = [x.keys() for x in h]
    loc = {k: i for i, shard in enumerate(names) for k in shard}
    assert len(loc) == sum(map(len, names))

    def read(k):
        return h[loc[k]].get_tensor(k)

    e = [k for k in loc if ".experts." in k and k.endswith(".weight")]
    esum = 0
    for key in e:
        a = h[loc[key]].get_slice(key)
        b = h[loc[key + "_scale"]].get_slice(key + "_scale")
        m, n = a.get_shape()
        assert b.get_shape() == [m, n // 16] and a.get_dtype() == b.get_dtype() == "U8"
        esum += m * n * 2
    print(
        "packed expert weights",
        len(e),
        "elements",
        esum,
        "output",
        read("output.weight").dtype,
        list(read("output.weight").shape),
        flush=True,
    )
    rows = []
    for i, k in enumerate(sorted(t for t in loc if t.endswith(".qscale_weight"))):
        key = k.removesuffix("qscale_weight") + "weight"
        w = read(key)
        s = read(k)
        assert w.dtype == torch.bfloat16 and s.dtype == torch.float32
        assert w.shape == (s.shape[0], s.shape[1] * 32)
        bad = 0
        bad_s = 0
        maximum = 0
        for b in range(0, w.shape[0], 512):
            v = w[b : b + 512]
            sc = s[b : b + 512]
            q, exp = quantize_weight_to_mxfp8(v, sc)
            assert q.device.type == "cpu"
            scale = (exp.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
            bad_s += (sc.view(torch.int32) != scale.view(torch.int32)).sum().item()
            back = (
                (q.float().reshape(*sc.shape, 32) * scale.unsqueeze(-1))
                .reshape_as(v)
                .to(torch.bfloat16)
            )
            bad += (v.view(torch.int16) != back.view(torch.int16)).sum().item()
            maximum = max(maximum, (v.float() - back.float()).abs().max().item())
        rows.append(
            {
                "key": key,
                "n": w.numel(),
                "bad": bad,
                "scale_mismatch": bad_s,
                "max_error": maximum,
            }
        )
        if i == 0:
            print("first", rows[0], flush=True)
    print(
        "summary",
        json.dumps(
            {
                "tensors": len(rows),
                "changed_tensors": sum(x["bad"] > 0 for x in rows),
                "elements": sum(x["n"] for x in rows),
                "changed_bits_positions": sum(x["bad"] for x in rows),
                "changed_scales": sum(x["scale_mismatch"] for x in rows),
                "max_error": max(x["max_error"] for x in rows),
            }
        ),
        flush=True,
    )
    assert (
        len(rows) == 112 and len(e) == 29696 and sum(r["n"] for r in rows) == 1305477120
    )
    assert not torch.cuda.is_initialized()
