"""Layer 34: production Marlin route vs shipped fused Opt3 route. Mount the checkpoint at /model."""

import json
import os
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import safetensors
import torch
from opt3_timing import compare, preflight
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers import nemo_opt3
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.models.mistral.mistral_large5.nvidia import moe
from vllm.v1.worker.workspace import init_workspace_manager

dev = torch.device("cuda:0")
D = torch.bfloat16


def main():
    preflight()
    torch.set_default_dtype(D)
    os.environ.update(
        NEMO_SM120_MXFP4_GEMV="1",
        NEMO_SM120_GATE_BF16="1",
        NEMO_TP1_FUSED_ACT="1",
        NEMO_TP1_GRAPH_OVERLAP="0",
    )
    nemo_opt3.refresh_flags()
    conf = VllmConfig()
    conf.quant_config = Mxfp4Config()
    conf.kernel_config.moe_backend = "marlin"
    conf.compilation_config.mode = CompilationMode.NONE
    params = json.loads(Path("/model/params.json").read_text())
    m_cfg = params["moe"]
    spec = SimpleNamespace(
        hidden_size=params["dim"],
        moe_latent_size=m_cfg["expert_latent_dim"],
        n_routed_experts=m_cfg["num_experts"],
        n_shared_experts=m_cfg["num_shared_experts"],
        activation_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
        rms_norm_eps=params["norm_eps"],
        num_experts_per_tok=m_cfg["num_experts_per_tok"],
        moe_intermediate_size=m_cfg["expert_hidden_dim"],
        router_bias_space=m_cfg["router_bias_space"],
        routed_scaling_factor=m_cfg["routed_scale"],
        use_load_balancing_bias=m_cfg["use_load_balancing_bias"],
        scoring_func="sigmoid",
    )

    with (
        tempfile.TemporaryDirectory() as tmp,
        set_current_vllm_config(conf),
        torch.inference_mode(),
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=(Path(tmp) / "rendezvous").as_uri(),
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        init_workspace_manager(dev)
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                with torch.device(dev):
                    layer = moe.MistralLatentMoE(
                        vllm_config=conf,
                        config=spec,
                        prefix="model.layers.34.moe",
                        has_shortcut=False,
                        uses_wide_residual=False,
                    ).eval()
                prefix = "layers.34."
                mappings = {
                    "w13_weight": "w1.weight",
                    "w2_weight": "w2.weight",
                    "w13_weight_scale": "w1.weight_scale",
                    "w2_weight_scale": "w2.weight_scale",
                }
                with ExitStack() as stack:
                    by_key = {}
                    for f in sorted(Path("/model").glob("*.safetensors")):
                        sf = stack.enter_context(
                            safetensors.safe_open(str(f), framework="pt", device="cpu")
                        )
                        tensor_names = sf.keys()
                        for k in tensor_names:
                            if k.startswith(prefix):
                                by_key[k] = sf

                    def get(suffix):
                        return by_key[prefix + suffix].get_tensor(prefix + suffix)

                    for name, p in layer.named_parameters():
                        if name.startswith("experts.routed_experts."):
                            k = mappings[name.split(".")[-1]]
                            x = torch.stack(
                                [
                                    get(f"experts.{i}." + k)
                                    for i in range(m_cfg["num_experts"])
                                ]
                            )
                        else:
                            x = get(name)
                        p.copy_(x)
                        del x
                for mod in list(layer.modules()):
                    q = getattr(mod, "quant_method", None)
                    if isinstance(q, QuantizeMethodBase):
                        q.process_weights_after_loading(mod)
                layer.experts.process_weights_after_loading()
                flush_buf = torch.empty(
                    192 * 1024 * 1024, dtype=torch.uint8, device=dev
                )
                for m in (1, 2, 4, 8):
                    g = torch.Generator(device=dev).manual_seed(6000 + m)
                    x = torch.randn((m, 768), generator=g, device=dev, dtype=D) * 0.5
                    rl = torch.randn(
                        (m, 512), generator=g, device=dev, dtype=torch.float32
                    )
                    with set_forward_context(
                        None,
                        conf,
                        num_tokens=m,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    ):
                        compare(
                            f"moe-{m}",
                            partial(layer.experts, x, rl),
                            partial(
                                nemo_opt3.try_mxfp4_moe_forward, layer.experts, x, rl
                            ),
                            flush_buf,
                        )
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
