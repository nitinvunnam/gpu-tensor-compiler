import torch
import triton
from fusion import pytorch_baseline, unfused, fused

def benchmark(a, b, c, N, BLOCK_SIZE, num_warps):
    unfused_ms = triton.testing.do_bench(lambda: unfused(a, b, c, BLOCK_SIZE,num_warps=num_warps))
    fused_ms = triton.testing.do_bench(lambda: fused(a, b, c, BLOCK_SIZE,num_warps=num_warps))

    speedup_unfused = unfused_ms/fused_ms

    giga_second = 10 ** 9
    unfused_bandwidth = (32*N)/((unfused_ms/1000) * giga_second)
    fused_bandwidth = (16*N)/((fused_ms/1000) * giga_second)

    return unfused_ms, fused_ms, speedup_unfused, unfused_bandwidth, fused_bandwidth


def benchmark_pytorch(a,b,c):
    baseline_ms = triton.testing.do_bench(lambda: pytorch_baseline(a, b, c))
    return baseline_ms

if __name__ == "__main__":
    Ns = [2**10, 2**16, 2**20, 2**24]
    block_sizes = [128, 256, 512, 1024, 2048]
    warp_counts = [1, 2, 4, 8]

    for n in Ns:
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        c = torch.randn(n, device="cuda")

        baseline_ms = benchmark_pytorch(a, b, c)

        for bs in block_sizes:
            for warps in warp_counts:
                unfused_ms, fused_ms, speedup_unfused, unfused_bandwidth, fused_bandwidth = benchmark(a, b, c, n, bs, warps)
                print(f"N: {n:,} | "
                f"Block Size: {bs} | "
                f"Warp Count: {warps} | "
                f"PyTorch: {baseline_ms:.4f} ms | "
                f"Unfused: {unfused_ms:.4f} ms | "
                f"Fused: {fused_ms:.4f} ms | "
                f"Speedup vs Unfused: {speedup_unfused:.2f}x | "
                f"Speedup vs PyTorch: {baseline_ms/fused_ms:.2f}x | "
                f"Unfused BW: {unfused_bandwidth:.2f} GB/s | "
                f"Fused BW: {fused_bandwidth:.2f} GB/s")