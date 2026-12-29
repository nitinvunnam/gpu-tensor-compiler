import torch
import triton
import triton.language as tl

@triton.jit
def kernelGroup_0(ptr_0, ptr_1, ptr_2, ptr_5, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    v0 = tl.load(ptr_0 + offsets, mask=mask, other=0)
    v1 = tl.load(ptr_1 + offsets, mask=mask, other=0)
    v2 = tl.load(ptr_2 + offsets, mask=mask, other=0)
    v3 = v0 * v1
    v4 = v3 + v2
    v5 = tl.maximum(v4, 0.0) 
    tl.store(ptr_5 + offsets, v5, mask=mask)


def execute(v0, v1, v2):
    BLOCK_SIZE = 256

    N = v0.numel()
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    v5 = torch.empty_like(v0)
    kernelGroup_0[grid](v0, v1, v2, v5, N, BLOCK_SIZE, num_warps=4)

    return v5
