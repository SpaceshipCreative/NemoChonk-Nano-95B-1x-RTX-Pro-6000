"""Compare captured forward calls using CUDA events, flushing L2 before each timing."""

import json
import statistics as st

import torch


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


def measure(fn, flush_buf):
    for _ in range(3):
        if fn() is None:
            raise RuntimeError("Opt3 declined this shape or the library is unavailable")
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=torch.cuda.current_stream()):
        out = fn()
    if out is None:
        raise RuntimeError("Opt3 declined graph capture")
    cg.replay()
    first = out.clone()
    elapsed, _ = bench_cold(cg.replay, flush_buf)
    if not torch.isfinite(out).all().item():
        raise ValueError("non-finite output")
    return first, elapsed, int((out != first).sum().item())


def compare(label, reference, candidate, flush_buf):
    a, ref_us, ref_changes = measure(reference, flush_buf)
    b, opt_us, opt_changes = measure(candidate, flush_buf)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("incompatible outputs")
    print(
        json.dumps(
            {
                "shape": label,
                "baseline_us": ref_us,
                "opt3_us": opt_us,
                "max_abs": (a.float() - b.float()).abs().max().item(),
                "different": int((a != b).sum().item()),
                "ref_repeat_differences": ref_changes,
                "opt_repeat_differences": opt_changes,
            }
        ),
        flush=True,
    )


def preflight():
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if torch.cuda.get_device_capability() != (12, 0) or free < 6.5 * 2**30:
        raise RuntimeError("Requires an idle SM120 and >=6.5 GiB free")
    torch.cuda.set_per_process_memory_fraction(5.0 * 2**30 / total)
