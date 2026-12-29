import torch
import triton
import triton.language as tl

@triton.jit
def kernelGroup_0(ptr_0, ptr_1, ptr_3, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    v0 = tl.load(ptr_0 + offsets, mask=mask, other=0)
    v1 = tl.load(ptr_1 + offsets, mask=mask, other=0)
    v3 = v0 * v1
    tl.store(ptr_3 + offsets, v3, mask=mask)

@triton.jit
def kernelGroup_1(ptr_3, ptr_2, ptr_5, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    v3 = tl.load(ptr_3 + offsets, mask=mask, other=0)
    v2 = tl.load(ptr_2 + offsets, mask=mask, other=0)
    v4 = v3 + v2
    v5 = tl.maximum(v4, 0.0) 
    tl.store(ptr_5 + offsets, v5, mask=mask)

@triton.jit
def kernelGroup_2(ptr_3, ptr_6, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    v3 = tl.load(ptr_3 + offsets, mask=mask, other=0)
    v6 = tl.maximum(v3, 0.0) 
    tl.store(ptr_6 + offsets, v6, mask=mask)


def execute(v0, v1, v2):
    BLOCK_SIZE = 256

    N = v0.numel()
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    v3 = torch.empty_like(v0)
    kernelGroup_0[grid](v0, v1, v3, N, BLOCK_SIZE, num_warps=4)

    N = v3.numel()
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    v5 = torch.empty_like(v3)
    kernelGroup_1[grid](v3, v2, v5, N, BLOCK_SIZE, num_warps=4)

    N = v3.numel()
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    v6 = torch.empty_like(v3)
    kernelGroup_2[grid](v3, v6, N, BLOCK_SIZE, num_warps=4)

    return v5, v6
