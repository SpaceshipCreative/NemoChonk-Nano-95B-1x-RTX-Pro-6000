"""Iteration 3: Benchmark W1 WARPS_K={2,4} + Fused 1-warp SM120 Router + W2 on m = 1, 2, 4, 8, 12, 16."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import ctypes, gc, json, os, statistics as st, subprocess, sys, torch, safetensors

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode, CompilationMode
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.models.mistral.mistral_large5.nvidia import moe
from vllm.v1.worker.workspace import init_workspace_manager

dev = torch.device("cuda:0")
D = torch.bfloat16


def bench_cold(fn, flush_buf, warmup=4, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        flush_buf.add_(1)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return round(st.median(ts), 2), round(min(ts), 2)


def main():
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    assert free >= 6.5 * 2**30
    torch.cuda.set_per_process_memory_fraction(5.0 * 2**30 / total)
    torch.set_default_dtype(D)

    so_path = "/tmp/libsm120_mxfp4_moe_v3.so"
    res = subprocess.run([
        "/usr/local/cuda/bin/nvcc", "-shared", "-Xcompiler", "-fPIC",
        "-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a",
        "-lineinfo", "--ptxas-options=-v",
        "/lab/sm120_mxfp4_moe_v3.cu", "-o", so_path,
    ], capture_output=True, text=True)
    print("NVCC_RC", res.returncode, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)
    assert res.returncode == 0
    lib = ctypes.CDLL(so_path)
    lib.sm120_router_c.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    lib.sm120_mxfp4_w1_v3_c.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_void_p]
    lib.sm120_mxfp4_w2_v3_c.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    lib.sm120_mxfp4_reduce_v3_c.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*3 + [ctypes.c_void_p]

    conf = VllmConfig()
    conf.quant_config = Mxfp4Config()
    conf.kernel_config.moe_backend = "marlin"
    conf.compilation_config.mode = CompilationMode.NONE
    os.environ["NEMO_SM120_GATE_BF16"] = "1"
    os.environ["NEMO_TP1_FUSED_ACT"] = "1"
    os.environ["NEMO_TP1_GRAPH_OVERLAP"] = "0"

    params = json.loads(Path("/model/params.json").read_text())
    m_cfg = params["moe"]
    bias_on_logits = 1 if m_cfg["router_bias_space"] == "logit" else 0
    routed_scale = float(m_cfg["routed_scale"])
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

    with set_current_vllm_config(conf), torch.inference_mode():
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method="file:///tmp/opt3_v3.rendezvous",
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        init_workspace_manager(dev)
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                main_s = torch.cuda.current_stream()
                with torch.device(dev):
                    layer = moe.MistralLatentMoE(
                        vllm_config=conf, config=spec, prefix="model.layers.34.moe",
                        has_shortcut=False, uses_wide_residual=False,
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
                        sf = stack.enter_context(safetensors.safe_open(str(f), framework="pt", device="cpu"))
                        for k in sf.keys():
                            if k.startswith(prefix):
                                by_key[k] = sf
                    def get(suffix):
                        return by_key[prefix + suffix].get_tensor(prefix + suffix)
                    for name, p in layer.named_parameters():
                        if name.startswith("experts.routed_experts."):
                            k = mappings[name.split(".")[-1]]
                            x = torch.stack([get(f"experts.{i}." + k) for i in range(m_cfg["num_experts"])])
                        else:
                            x = get(name)
                        p.copy_(x)
                        del x
                for mod in list(layer.modules()):
                    q = getattr(mod, "quant_method", None)
                    if isinstance(q, QuantizeMethodBase):
                        q.process_weights_after_loading(mod)
                layer.experts.process_weights_after_loading()

                re_mod = layer.experts.routed_experts
                w13 = re_mod.w13_weight
                s13 = re_mod.w13_weight_scale.view(torch.uint8)
                w2 = re_mod.w2_weight
                s2 = re_mod.w2_weight_scale.view(torch.uint8)
                router = layer.experts.router
                bias = getattr(layer, "router_biases", None)
                if bias is None:
                    bias = router.custom_routing_function.keywords["router_biases"]
                flush_buf = torch.empty(192 * 1024 * 1024, dtype=torch.uint8, device=dev)

                # Verify bit-exact router parity across 64 tokens including exact ties!
                g_t = torch.Generator(device=dev).manual_seed(999)
                rl_t = torch.randn((64, 512), generator=g_t, device=dev, dtype=torch.float32)
                rl_t[0, 10] = rl_t[0, 20] = 5.0  # tie test
                tw_ref, ti_ref = router.select_experts(hidden_states=torch.empty((64, 768), device=dev, dtype=D), router_logits=rl_t)
                tw_c = torch.empty_like(tw_ref)
                ti_c = torch.empty_like(ti_ref)
                lib.sm120_router_c(rl_t.data_ptr(), bias.data_ptr(), tw_c.data_ptr(), ti_c.data_ptr(), 0, 64, 512, routed_scale, bias_on_logits, main_s.cuda_stream)
                torch.cuda.synchronize()
                id_diff = int((ti_ref != ti_c).sum().item())
                w_max_diff = float((tw_ref - tw_c).abs().max().item())
                print("ROUTER_PARITY", json.dumps(dict(id_diff=id_diff, w_max_diff=w_max_diff, bias_on_logits=bias_on_logits)), flush=True)
                assert id_diff == 0 and w_max_diff < 1e-6

                for m in (1, 2, 4, 8, 12, 16):
                    g = torch.Generator(device=dev).manual_seed(6000 + m)
                    x = torch.randn((m, 768), generator=g, device=dev, dtype=D) * 0.5
                    rl = torch.randn((m, 512), generator=g, device=dev, dtype=torch.float32)

                    # Baseline Marlin
                    with set_forward_context(None, conf, num_tokens=m, cudagraph_runtime_mode=CUDAGraphMode.FULL):
                        for _ in range(3):
                            layer.experts(x, rl)
                        torch.cuda.synchronize()
                        cg_m = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_m, stream=main_s):
                            y_m = layer.experts(x, rl)
                        cg_m.replay()
                        torch.cuda.synchronize()
                    us_m, _ = bench_cold(cg_m.replay, flush_buf)
                    y_ref = y_m.clone()
                    del cg_m, y_m

                    tw_buf = torch.empty((m, 10), dtype=torch.float32, device=dev)
                    ti_buf = torch.empty((m, 10), dtype=torch.int32, device=dev)
                    mid = torch.empty((m * 10, 4096), dtype=D, device=dev)
                    out = torch.empty((m, 768), dtype=D, device=dev)

                    # Time SM120 router alone
                    cg_r = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_r, stream=main_s):
                        lib.sm120_router_c(rl.data_ptr(), bias.data_ptr(), tw_buf.data_ptr(), ti_buf.data_ptr(), 0, m, 512, routed_scale, bias_on_logits, main_s.cuda_stream)
                    cg_r.replay()
                    torch.cuda.synchronize()
                    us_r, _ = bench_cold(cg_r.replay, flush_buf)
                    del cg_r

                    # Time W1 v3 (WARPS_K = 2 vs 4)
                    w1_times = {}
                    for wk1 in (2, 4):
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg, stream=main_s):
                            lib.sm120_mxfp4_w1_v3_c(x.data_ptr(), w13.data_ptr(), s13.data_ptr(), ti_buf.data_ptr(), mid.data_ptr(), m, 10, wk1, main_s.cuda_stream)
                        cg.replay()
                        torch.cuda.synchronize()
                        w1_times[wk1] = bench_cold(cg.replay, flush_buf)[0]
                        del cg
                    best_wk1 = min(w1_times, key=w1_times.get)

                    # Pick best w2 config per m
                    w2_cfgs = [(4, 4), (4, 2), (4, 1)] if m <= 4 else [(4, 1), (4, 2)]
                    best_total = None
                    for wk2, sk2 in w2_cfgs:
                        part = torch.empty((sk2 * m * 10, 768), dtype=torch.float32, device=dev)
                        cg_all = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_all, stream=main_s):
                            lib.sm120_router_c(rl.data_ptr(), bias.data_ptr(), tw_buf.data_ptr(), ti_buf.data_ptr(), 0, m, 512, routed_scale, bias_on_logits, main_s.cuda_stream)
                            lib.sm120_mxfp4_w1_v3_c(x.data_ptr(), w13.data_ptr(), s13.data_ptr(), ti_buf.data_ptr(), mid.data_ptr(), m, 10, best_wk1, main_s.cuda_stream)
                            lib.sm120_mxfp4_w2_v3_c(mid.data_ptr(), w2.data_ptr(), s2.data_ptr(), ti_buf.data_ptr(), tw_buf.data_ptr(), part.data_ptr(), m, 10, wk2, sk2, main_s.cuda_stream)
                            lib.sm120_mxfp4_reduce_v3_c(part.data_ptr(), out.data_ptr(), m, 10, sk2, main_s.cuda_stream)
                        cg_all.replay()
                        torch.cuda.synchronize()
                        us_all, mn_all = bench_cold(cg_all.replay, flush_buf)
                        ma = float((y_ref.float() - out.float()).abs().max().item())
                        cos = float(torch.nn.functional.cosine_similarity(y_ref.float().flatten(), out.float().flatten(), dim=0).item())
                        rec = dict(
                            m=m, marlin_us=us_m, custom_us=us_all, min_us=mn_all,
                            speedup=round(us_m / us_all, 3), saved_us=round(us_m - us_all, 2),
                            router_us=us_r, w1_sweep=w1_times, cfg=f"w1k{best_wk1}_w2k{wk2}_sk{sk2}",
                            max_abs=round(ma, 6), cos=round(cos, 7),
                        )
                        if best_total is None or us_all < best_total["custom_us"]:
                            best_total = rec
                        del cg_all, part
                    active_mb = m * 10 * 3.342336
                    eff_gbps = active_mb / (best_total["custom_us"] * 1e-3)
                    best_total["full_gbps"] = round(eff_gbps, 1)
                    best_total["full_pct_1792"] = round(100.0 * eff_gbps / 1792.0, 1)
                    print("OPT3_V3", json.dumps(best_total), flush=True)
                    del tw_buf, ti_buf, mid, out
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
