"""Time the shipped head and linear dispatchers versus cuBLAS, in the final image."""

import os
from functools import partial
from types import SimpleNamespace

import torch
from opt3_timing import compare, preflight
from vllm.model_executor.layers import nemo_opt3


@torch.inference_mode()
def main():
    preflight()
    os.environ.update(NEMO_SM120_LMHEAD_OPT="1", NEMO_SM120_LL_BF16_LINEAR="1")
    nemo_opt3.refresh_flags()
    with torch.cuda.stream(torch.cuda.Stream()):
        flush = torch.empty(192 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(42)

        def random_matrix(m, k):
            return torch.randn(
                (m, k), device="cuda", dtype=torch.bfloat16, generator=gen
            ).mul_(0.05)

        for (n, k), (low, high) in nemo_opt3._LL_BF16_WIN_SHAPES.items():
            weight = random_matrix(n, k)
            for m in sorted({low, high}):
                x = random_matrix(m, k)
                compare(
                    f"linear-{m}x{n}x{k}",
                    partial(torch.nn.functional.linear, x, weight),
                    partial(nemo_opt3.try_ll_bf16_linear, x, weight, None),
                    flush,
                )
        head = SimpleNamespace(weight=random_matrix(262144, 3072))
        for dtype in (torch.float32, torch.bfloat16):
            lp = SimpleNamespace(head_dtype=dtype)
            for m in (1, 2, 4, 8, 16, 32, 64):
                x = random_matrix(m, 3072)

                def reference(x=x, dtype=dtype):
                    if dtype == torch.float32:
                        return torch.mm(x, head.weight.t(), out_dtype=dtype)
                    return torch.mm(x, head.weight.t())

                compare(
                    f"head-{m}-{dtype}",
                    reference,
                    partial(nemo_opt3.try_lmhead_opt, lp, head, x, None),
                    flush,
                )


if __name__ == "__main__":
    main()
