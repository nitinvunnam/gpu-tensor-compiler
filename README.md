Hardware-Aware GPU Tensor Compiler

A GPU tensor compiler focused on automatic kernel fusion, hardware-aware scheduling, and memory traffic optimization for machine learning workloads.

The goal is to translate tensor computation graphs into optimized GPU kernels while accounting for hardware characteristics such as memory bandwidth, arithmetic intensity, register pressure, and occupancy.

Planned Features

Tensor computation graph and intermediate representation (IR)

Graph analysis and dependency tracking

Automatic kernel fusion

Hardware-aware performance cost model

Block size and warp count optimization

Automatic Triton kernel generation

Performance comparisons against PyTorch and handwritten GPU kernels

Tech Stack

C++: Compiler infrastructure and optimization passes

Python: Runtime integration, testing, and benchmarking

Triton: GPU kernel generation and execution

PyTorch: Tensor operations and correctness validation

NVIDIA Nsight Compute: GPU performance profiling