import torch
import triton
from fusion import pytorch_baseline, unfused, fused

def benchmark(N, BLOCK_SIZE, num_warps):
    a = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    c = torch.randn(N, device="cuda")

    baseline_ms = triton.testing.do_bench(lambda: pytorch_baseline(a, b, c))
    unfused_ms = triton.testing.do_bench(lambda: unfused(a, b, c, BLOCK_SIZE,num_warps=num_warps))
    fused_ms = triton.testing.do_bench(lambda: fused(a, b, c, BLOCK_SIZE,num_warps=num_warps))

    speedup_unfused = unfused_ms/fused_ms
    speedup_pytorch = baseline_ms/fused_ms

    giga_second = 10 ** 9
    unfused_bandwidth = (32*N)/((unfused_ms/1000) * giga_second)
    fused_bandwidth = (16*N)/((fused_ms/1000) * giga_second)

    return baseline_ms, unfused_ms, fused_ms, speedup_unfused, speedup_pytorch, unfused_bandwidth, fused_bandwidth
    


if __name__ == "__main__":
    Ns = [2**10, 2**16, 2**20, 2**24]
    BLOCK_SIZE = 256
    num_warps = 4

    for n in Ns:
        baseline_ms, unfused_ms, fused_ms, speedup_unfused, speedup_pytorch, unfused_bandwidth, fused_bandwidth = benchmark(n, BLOCK_SIZE, num_warps)
        print(f"N: {n:,} | "
        f"PyTorch: {baseline_ms:.4f} ms | "
        f"Unfused: {unfused_ms:.4f} ms | "
        f"Fused: {fused_ms:.4f} ms | "
        f"Speedup vs Unfused: {speedup_unfused:.2f}x | "
        f"Speedup vs PyTorch: {speedup_pytorch:.2f}x | "
        f"Unfused BW: {unfused_bandwidth:.2f} GB/s | "
        f"Fused BW: {fused_bandwidth:.2f} GB/s")