import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(A, B, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0) #getting whichever program we are in (equivalent to block in CUDA), 0 specifies dimension (0=x, 1=y, 2=z)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) #same as idx = blockIdx.x * blockDim.x + threadIdx.x, so this is doing whatever 
    #blockIdx we r in multiplied by how big like each block is (btw blocks in triton do not equal block in CUDA meaning) and then we add all 
    #elements in that block 
    #ex: pid = 2, BLOCK_SIZE = 4 offsets = 2 * 4 + (0,1,2,3) so ofsets = [8,9,10,11]

    mask = offsets < N #same thing as i < n so we dont go out of bounds here and mask is a bool either true or false

    a = tl.load(A + offsets, mask=mask, other=0) #load A tensor with offsets needed only if mask is true
    b = tl.load(B + offsets, mask=mask, other=0) #other = 0 means if mask = false return zero instead of accessing memory

    c = a + b #doesnt launch another kernel

    tl.store(C + offsets, c, mask=mask) #store results of C to values of C + offsets only if mask true


def vector_add(a, b, BLOCK_SIZE, num_warps):
    N = a.numel() #get number of elments
    c = torch.empty_like(a) #allocate unitialized tensor w same shape, data type, and devices as "a" (c also allocated on GPU like a)

    BLOCK_SIZE = 256 #choose data tile size so each triton program processes 256 elements
    grid = (triton.cdiv(N, BLOCK_SIZE),) #calculate grid size w/ ceiling division

    vector_add_kernel[grid](a, b, c, N, BLOCK_SIZE, num_warps=4) #launching kernel cuda would be <<grid, 128>> 128 b/c 32 x 4 (# of warps)
    return c

if __name__ == "__main__":
    N = 100003

    a = torch.randn(N, device="cuda") #randn will create tensors w random normally distributed values
    b = torch.randn(N, device="cuda") #device=cuda places tensors on gpu

    expected = a + b
    actual = vector_add(a, b)

    torch.testing.assert_close(actual, expected)

    print("Correctness test passed!")
    print("PyTorch output:", expected[:5])
    print("Triton output:", actual[:5])