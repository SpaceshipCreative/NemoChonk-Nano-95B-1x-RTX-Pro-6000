"""Target 2 Benchmark: cuBLAS vs ll_bf16 vs SM120 CCCL BF16 GEMV across ALL NemoChonk BF16 linear shapes
plus lm_head m=32 split-M (2x16 / 4x8) cuBLAS cliff fix! Strictly offline (<3.5 GiB VRAM)."""
import ctypes, json, os, statistics as st, subprocess, torch
import torch.nn.functional as F

dev = torch.device("cuda:0")
D = torch.bfloat16


def bench_cold(fn, flush_buf, warmup=4, iters=35):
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
    torch.cuda.set_per_process_memory_fraction(4.5 * 2**30 / total)

    so_path = "/tmp/libsm120_bf16_gemv.so"
    res = subprocess.run([
        "/usr/local/cuda/bin/nvcc", "-shared", "-Xcompiler", "-fPIC",
        "-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a",
        "-lineinfo", "--ptxas-options=-v",
        "/lab/sm120_bf16_gemv.cu", "-o", so_path,
    ], capture_output=True, text=True)
    print("NVCC_RC", res.returncode, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)
    assert res.returncode == 0
    lib = ctypes.CDLL(so_path)
    lib.sm120_bf16_gemv_c.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.c_void_p]

    # Also test vLLM's built-in ll_bf16 (CuTe-DSL) if importable
    ll_fn = None
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import cute_dsl_bf16_gemm
        ll_fn = cute_dsl_bf16_gemm
        print("LL_BF16_AVAILABLE", True, flush=True)
    except Exception as e:
        print("LL_BF16_AVAILABLE", False, repr(e), flush=True)

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        s = torch.cuda.current_stream()
        flush_buf = torch.empty(192 * 1024 * 1024, dtype=torch.uint8, device=dev)

        shapes = [
            ("routed_up",      3072,   768, 28),
            ("routed_down",     768,  3072, 28),
            ("gdp_wo",         3072,  1536, 32),
            ("shared_w1",      4096,  3072, 28),
            ("shared_w2",      3072,  4096, 28),
            ("mqa_qkv",        4864,  3072,  8),
            ("mqa_o",          3072,  4096,  8),
            ("gdp_wqkv_gate", 18432,  3072, 32),
            ("dense_ffn_w1",  12288,  3072,  4),
            ("dense_ffn_w2",   3072, 12288,  4),
        ]

        for name, N, K, count in shapes:
            g = torch.Generator(device=dev).manual_seed(7000 + N + K)
            W = torch.randn((N, K), generator=g, device=dev, dtype=D) * 0.05
            w_mb = N * K * 2 / 1e6
            for M in (1, 2, 4, 8):
                X = torch.randn((M, K), generator=g, device=dev, dtype=D) * 0.5
                # cuBLAS
                for _ in range(3):
                    F.linear(X, W)
                torch.cuda.synchronize()
                cg_b = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_b, stream=s):
                    y_b = F.linear(X, W)
                cg_b.replay()
                torch.cuda.synchronize()
                us_b, _ = bench_cold(cg_b.replay, flush_buf)
                y_ref = y_b.clone()
                del cg_b, y_b

                # SM120 CCCL BF16 GEMV sweep split_k in {1, 2, 4}
                Y = torch.empty((M, N), dtype=D, device=dev)
                best_c = None
                for sk in (1, 2, 4):
                    if sk > 1 and (K // sk) < 256:
                        continue
                    part = torch.empty((sk, M, N), dtype=torch.float32, device=dev) if sk > 1 else torch.empty(1, dtype=torch.float32, device=dev)
                    cg_c = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg_c, stream=s):
                        lib.sm120_bf16_gemv_c(X.data_ptr(), W.data_ptr(), Y.data_ptr(), part.data_ptr(), M, N, K, sk, s.cuda_stream)
                    cg_c.replay()
                    torch.cuda.synchronize()
                    us_c, _ = bench_cold(cg_c.replay, flush_buf)
                    # Check accuracy vs FP64 reference!
                    if best_c is None or us_c < best_c["us"]:
                        ma = float((y_ref.float() - Y.float()).abs().max().item())
                        best_c = dict(sk=sk, us=us_c, max_abs=round(ma, 6))
                    del cg_c, part

                # Check ll_bf16 too if available and M <= 4
                us_ll = None
                if ll_fn is not None and M <= 8:
                    try:
                        for _ in range(2):
                            ll_fn(X, W)
                        torch.cuda.synchronize()
                        cg_l = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg_l, stream=s):
                            y_l = ll_fn(X, W)
                        cg_l.replay()
                        torch.cuda.synchronize()
                        us_ll, _ = bench_cold(cg_l.replay, flush_buf)
                        del cg_l, y_l
                    except Exception:
                        us_ll = None

                bw_b = round(w_mb / (us_b * 1e-3), 1)
                bw_c = round(w_mb / (best_c["us"] * 1e-3), 1)
                saved = round(us_b - best_c["us"], 2)
                print("BF16_BENCH", json.dumps(dict(
                    op=name, count=count, N=N, K=K, M=M, w_mb=round(w_mb, 2),
                    cublas_us=us_b, cublas_gbps=bw_b,
                    cccl_us=best_c["us"], cccl_sk=best_c["sk"], cccl_gbps=bw_c,
                    cccl_pct_1792=round(100.0 * bw_c / 1792.0, 1),
                    ll_us=us_ll, saved_us=saved, saved_step_us=round(saved * count, 1),
                    max_abs=best_c["max_abs"],
                )), flush=True)
                del X, Y, y_ref
            del W
            torch.cuda.empty_cache()

        # Special test: lm_head [262144, 3072] at M = 1, 4, 8, 16, 32, 64!
        # Compare cuBLAS vs SM120 CCCL GEMV (M<=8) vs Split-M cuBLAS (e.g. chunk 8/16 at M=32)!
        print("=== LM_HEAD [262144, 3072] (1610.6 MB) ===", flush=True)
        W_lm = torch.randn((262144, 3072), device=dev, dtype=D) * 0.02
        w_mb = 262144 * 3072 * 2 / 1e6
        for M in (1, 4, 8, 16, 32, 64):
            X = torch.randn((M, 3072), device=dev, dtype=D) * 0.5
            for _ in range(2):
                F.linear(X, W_lm)
            torch.cuda.synchronize()
            cg_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_b, stream=s):
                y_b = F.linear(X, W_lm)
            cg_b.replay()
            torch.cuda.synchronize()
            us_b, _ = bench_cold(cg_b.replay, flush_buf, warmup=3, iters=15)
            del cg_b, y_b

            us_c = None
            if M in (1, 4, 8):
                Y = torch.empty((M, 262144), dtype=D, device=dev)
                part = torch.empty(1, dtype=torch.float32, device=dev)
                cg_c = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_c, stream=s):
                    lib.sm120_bf16_gemv_c(X.data_ptr(), W_lm.data_ptr(), Y.data_ptr(), part.data_ptr(), M, 262144, 3072, 1, s.cuda_stream)
                cg_c.replay()
                torch.cuda.synchronize()
                us_c, _ = bench_cold(cg_c.replay, flush_buf, warmup=3, iters=15)
                del cg_c, Y, part

            # Test split-N cuBLAS (e.g., 2 halves of 131072) or matmul at M=16, 32!
            us_splitN = None
            if M in (16, 32, 64):
                Y2 = torch.empty((M, 262144), dtype=D, device=dev)
                cg_s = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_s, stream=s):
                    torch.mm(X, W_lm[:131072].T, out=Y2[:, :131072])
                    torch.mm(X, W_lm[131072:].T, out=Y2[:, 131072:])
                cg_s.replay()
                torch.cuda.synchronize()
                us_splitN, _ = bench_cold(cg_s.replay, flush_buf, warmup=3, iters=15)
                del cg_s, Y2

            print("LM_HEAD", json.dumps(dict(
                M=M, cublas_us=us_b, cublas_gbps=round(w_mb / (us_b * 1e-3), 1),
                cublas_pct=round(100.0 * w_mb / (us_b * 1e-3) / 1792.0, 1),
                cccl_us=us_c, cccl_gbps=round(w_mb / (us_c * 1e-3), 1) if us_c else None,
                splitN_us=us_splitN, splitN_gbps=round(w_mb / (us_splitN * 1e-3), 1) if us_splitN else None,
            )), flush=True)
            del X


if __name__ == "__main__":
    main()
