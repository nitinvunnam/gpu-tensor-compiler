import torch
from generated_kernels2 import execute

if __name__ == "__main__":
    for N in [1024, 1003]:
        a = torch.randn(N, device="cuda")
        b = torch.randn(N, device="cuda")
        c = torch.randn(N, device="cuda")

        y, z = execute(a, b, c)

        expected_y = torch.relu(a * b + c)
        expected_z = torch.relu(a * b)

        torch.testing.assert_close(y, expected_y, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(z, expected_z, rtol=1e-5, atol=1e-6)

        print(f"Branching graph correctness test passed! N = {N}")