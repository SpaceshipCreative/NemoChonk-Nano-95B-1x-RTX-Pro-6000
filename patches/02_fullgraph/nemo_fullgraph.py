"""One shared side stream, only for single-device FULL decode graph capture.
No change to any operator, data type, reduction, expert ordering or weight loader.
"""
import os
import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config.compilation import CUDAGraphMode, CompilationMode
from vllm.forward_context import is_forward_context_available, get_forward_context

SIZES = (1, 2, 4, 8, 16)
_streams = {}

def setup(cfg, spec):
    if os.getenv('NEMO_TP1_GRAPH_OVERLAP', '0') != '1':
        return None
    pc = cfg.parallel_config
    if (cfg.compilation_config.mode != CompilationMode.NONE or pc.enable_dbo
            or pc.enable_expert_parallel or pc.tensor_parallel_size != 1
            or pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1
            or cfg.lora_config is not None or spec.hidden_size != 3072
            or spec.n_routed_experts != 512 or spec.num_experts_per_tok != 10
            or spec.n_shared_experts != 1 or spec.moe_latent_size != 768
            or spec.moe_intermediate_size != 4096 or not torch.cuda.is_available()):
        return None
    i = torch.cuda.current_device()
    if torch.cuda.get_device_capability(i) != (12, 0):
        return None
    if i not in _streams:
        _streams[i] = torch.cuda.Stream(device=i)
    return _streams[i]

def eligible(stream, ffn, router, down):
    if (not torch.is_inference_mode_enabled() or not is_forward_context_available()
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
            or BreakableCUDAGraphCapture.is_active()
            or not torch.cuda.is_current_stream_capturing()):
        return False
    if (not isinstance(ffn, torch.Tensor) or ffn.ndim != 2 or ffn.shape[0] not in SIZES
            or ffn.shape[1] != 3072 or ffn.device != stream.device):
        return False
    return all(isinstance(x, torch.Tensor) and x.device == ffn.device
               and x.dtype == torch.bfloat16 and x.shape == ffn.shape
               and x.is_contiguous() for x in (ffn, router, down))
