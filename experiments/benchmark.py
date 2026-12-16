import torch
import triton
from vector_add import vector_add_kernel

def benchmark(N, BLOCK_SIZE, num_warps):
    a = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    c = torch.empty_like(a)

    grid = (triton.cdiv(N, BLOCK_SIZE),)

    ms = triton.testing.do_bench(
        lambda: vector_add_kernel[grid](
            a, b, c, N, BLOCK_SIZE,
            num_warps=num_warps
        )
    )

    return ms