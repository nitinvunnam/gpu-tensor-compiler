import torch
import triton
import triton.language as tl

def pytorch_baseline(a, b, c):
    t1 = a * b
    t2 = t1 + c
    y = torch.relu(t2)
    return y

@triton.jit
def multiply_kernel(A, B, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    a = tl.load(A+offsets, mask=mask, other=0)
    b = tl.load(B+offsets, mask=mask, other=0)

    c = a * b

    tl.store(C+offsets, c, mask=mask)

@triton.jit
def add_kernel(A, B, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0) 

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    a = tl.load(A + offsets, mask=mask, other=0)
    b = tl.load(B + offsets, mask=mask, other=0)

    c = a + b 

    tl.store(C + offsets, c, mask=mask)


@triton.jit
def relu_kernel(A, B, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    a = tl.load(A+offsets, mask=mask, other=0)

    y = tl.maximum(a, 0.0)
    tl.store(B + offsets, y, mask=mask)


def unfused(a, b, c, BLOCK_SIZE, num_warps):
    N = a.numel()
    t1 = torch.empty_like(a)
    t2 = torch.empty_like(b)
    y = torch.empty_like(c)

    grid = (triton.cdiv(N, BLOCK_SIZE),)

    multiply_kernel[grid](a, b, t1, N, BLOCK_SIZE, num_warps=num_warps)
    add_kernel[grid](t1, c, t2, N, BLOCK_SIZE, num_warps=num_warps)
    relu_kernel[grid](t2, y, N, BLOCK_SIZE, num_warps=num_warps)

    return y

if __name__ == "__main__":
    N = 100003
    a = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    c = torch.randn(N, device="cuda")

    expected = pytorch_baseline(a, b, c)
    actual = unfused(a, b, c, 256, 4)

    torch.testing.assert_close(actual, expected)

    print("Correctness test passed!")
    print("PyTorch:", expected[:5])
    print("Triton:", actual[:5])