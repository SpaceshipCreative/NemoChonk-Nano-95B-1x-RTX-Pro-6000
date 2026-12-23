import argparse
import json
from pathlib import Path

import safetensors
import torch
from vllm.models.mistral.mistral_large5.nvidia.model import prepare_ml5_weights
from vllm.transformers_utils.configs.mistral import (
    _remap_general_mistral_args,
    _remap_mistral_large5_args,
    _remap_mistral_sliding_window,
)

if not __debug__:
    raise RuntimeError("This audit requires assertions; do not use python -O")
p = argparse.ArgumentParser(
    description="Verify the native BF16 loader with read-only checkpoint /model."
)
p.add_argument(
    "--cpu-only",
    action="store_true",
    help="check loader passthrough only, skipping GPU round trip",
)
cpu = p.parse_args().cpu_only
cfg = _remap_mistral_large5_args(
    _remap_mistral_sliding_window(
        _remap_general_mistral_args(json.loads(Path("/model/params.json").read_text()))
    )
)
assert cfg["quantization_config"] == {
    "quant_method": "mistral_large5",
    "mxfp8_linears": False,
}
print(
    "Config",
    cfg["quantization_config"],
    "CPU" if cpu else torch.cuda.get_device_name(0),
    flush=True,
)
torch.set_num_threads(3)
root = torch.nn.Module()
test = 0
matched = 0
seen = set()
nscale = 0
ex = 0
nw = 0
dense = 0
for p in sorted(Path("/model").glob("*.safetensors")):
    with safetensors.safe_open(str(p), framework="pt", device="cpu") as f:
        keys = f.keys()
        scales = {k for k in keys if k.endswith(".qscale_weight")}
        nscale += len(scales)

        def gen(names, shard):
            for k in names:
                yield k, shard.get_tensor(k)

        for k, t in prepare_ml5_weights(root, {}, gen(keys, f), lambda k: k):
            assert not k.endswith(".qscale_weight") and k not in seen
            seen.add(k)
            ref = f.get_tensor(k)
            assert (t.shape, t.dtype, t.data_ptr()) == (
                ref.shape,
                ref.dtype,
                ref.data_ptr(),
            )
            if ".experts." in k:
                assert t.dtype == torch.uint8
                ex += 1
            if k.endswith(".weight") and t.dtype == torch.bfloat16:
                nw += 1
                if k.removesuffix("weight") + "qscale_weight" in scales:
                    matched += t.numel()
                    dense += 1
                    if cpu:
                        continue
                    x = t.to("cuda")
                    assert torch.equal(x.cpu().view(torch.int16), ref.view(torch.int16))
                    if test == 0:
                        inp = torch.randn(4, x.shape[1], dtype=x.dtype, device="cuda")
                        a = torch.nn.functional.linear(inp, x)
                        b = torch.nn.functional.linear(inp, ref.cuda())
                        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
                        test += 1
                    del x
assert (
    ex == 59392
    and nscale == 112
    and dense == 112
    and matched == 1305477120
    and (cpu or test)
)
print(
    "Loader passthrough per tensor",
    len(seen),
    "expert U8 + scales",
    ex,
    "BF16 weights",
    nw,
    "retained BF16 scale-paired weights",
    dense,
    "CPU passthrough elements" if cpu else "CPU->GPU->CPU exact elements",
    matched,
    "BF16 layer exact",
    test,
    flush=True,
)
