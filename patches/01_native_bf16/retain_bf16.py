"""Single-checkpoint raw BF16 reference. No change to expert encodings or model code at inference."""
from pathlib import Path
import importlib.util
root=Path(importlib.util.find_spec('vllm').origin).parent
cfg=root/'transformers_utils/configs/mistral.py'
mod=root/'models/mistral/mistral_large5/nvidia/model.py'
def sub(path,old,new):
    src=path.read_text();assert src.count(old)==1,old
    s=src.replace(old,new);compile(s,str(path),'exec');path.write_text(s)
sub(cfg,'"mxfp8_linears": bool(quantization),','"mxfp8_linears": False,  # raw BF16 reference: never requantize dense tensors')
sub(mod,'    pending: dict[str, dict[str, torch.Tensor]] = {}\n    for raw_name, tensor in weights:\n        mapped_name = map_name(raw_name)', '''    if mxfp8_layers:
        raise RuntimeError("Raw checkpoint path: refusing dense conversion to MXFP8")
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for raw_name, tensor in weights:
        # These scale sidecars are only used for the optional MXFP8 conversion.
        # Expert .weight_scale is distinct and absolutely must pass through.
        if raw_name.endswith('.qscale_weight'):
            if tensor.dtype != torch.float32:
                raise RuntimeError(f"Unexpected scale sidecar: {raw_name}")
            continue
        mapped_name = map_name(raw_name)''')
sub(mod,'    m, n = scale.shape\n    assert weight.shape[0] % m == 0','    raise RuntimeError("Blocked dense weight conversion for raw BF16 reference")\n    m, n = scale.shape\n    assert weight.shape[0] % m == 0')
print('NEMO raw BF16 / preserved MXFP4 loader installed; conversion disabled')
