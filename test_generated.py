import torch
import triton
from generated_kernels import execute

if __name__ == "__main__":
    N = 1003
    a = torch.randn(N, device="cuda")
    b = torch.randn(N, device="cuda")
    c = torch.randn(N, device="cuda")

    y = execute(a,b,c)
    z = execute(a,b,c)

    expected = torch.relu(a*b+c)
    actual = y
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    print("Generated kernel correctness test passed!")
