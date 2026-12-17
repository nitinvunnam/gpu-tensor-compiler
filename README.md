# Hardware-Aware GPU Tensor Compiler

A GPU tensor compiler focused on automatic kernel fusion, hardware-aware scheduling, and memory traffic optimization for machine learning workloads.

## Overview

This project explores the intersection of compiler optimization and GPU architecture by translating tensor computation graphs into optimized GPU kernels. The compiler aims to make optimization decisions based on underlying hardware characteristics rather than relying solely on graph-level transformations.

## Project Scope

- **Compiler Infrastructure:** Develop a C++ intermediate representation (IR) for tensor computation graphs, including dependency analysis and optimization passes.
- **Automatic Kernel Fusion:** Combine compatible tensor operations to reduce intermediate memory accesses and kernel launch overhead.
- **Hardware-Aware Cost Model:** Evaluate optimization decisions using memory bandwidth, arithmetic intensity, register pressure, and occupancy.
- **GPU Scheduling:** Optimize block sizes, warp counts, and workload distribution based on hardware constraints.
- **Code Generation:** Automatically generate executable Triton GPU kernels from optimized computation graphs.
- **Performance Evaluation:** Benchmark generated kernels against PyTorch and handwritten GPU implementations using NVIDIA Nsight Compute.

## Tech Stack

| Technology | Purpose |
|---|---|
| C++ | Compiler infrastructure and optimization passes |
| Python | Runtime integration, testing, and benchmarking |
| Triton | GPU code generation and execution |
| PyTorch | Tensor management and correctness validation |
| NVIDIA Nsight Compute | GPU performance profiling |

## Goal

Build a functional GPU compiler that bridges high-level tensor computations and low-level hardware optimization, demonstrating how architecture-aware compiler decisions can improve GPU execution efficiency.

*Currently under active development.*