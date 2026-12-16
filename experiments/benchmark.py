import torch
import triton
from vector_add import vector_add_kernel

def benchmark(N, BLOCK_SIZE, num_warps):
    a = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    c = torch.empty_like(a)

    grid = (triton.cdiv(N, BLOCK_SIZE),)

    ms = triton.testing.do_bench(lambda: vector_add_kernel[grid]( a, b, c, N, BLOCK_SIZE,num_warps=num_warps)
    )

    giga_second = 10 ** 9
    mem_bandwidth = (12*N)/((ms/1000) * giga_second)

    return ms, mem_bandwidth

#ms = triton's built-in benchmarking utility, performs warmup and repeated kernel executions
# use lambda to defer kernel execution so do_bench can launch the kernel repeatedly for warmup and performance measurement
# w/o lambda kerenel would launch immediately before do bench even executes 
#lambda is an anonymous function that takes no arguments and launches your GPU kernel when called

if __name__ == "__main__":
    N = 2**24

    block_sizes = [128, 256, 512, 1024, 2048]
    warp_counts = [1, 2, 4, 8]

    for i in block_sizes:
        for j in warp_counts:
            ms, mem_bandwidth = benchmark(N, i, j)
            print(f"Block: {i}, Warps: {j}, Time: {ms: .4f} ms, Bandwidth: {mem_bandwidth: 2f} GB/s")