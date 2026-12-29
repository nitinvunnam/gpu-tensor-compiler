# Hardware-Aware GPU Tensor Compiler

A C++ tensor compiler that automatically performs graph analysis, kernel fusion, and Triton code generation for GPU workloads. The project aims to incorporate GPU architectural characteristics into fusion and kernel scheduling decisions to reduce memory traffic, kernel launch overhead, and execution time.

## Motivation

Tensor computations often consist of multiple operations that execute as separate GPU kernels. This introduces kernel launch overhead and requires intermediate tensors to be materialized in global memory.

For example:

```python
t1 = a * b
t2 = t1 + c
y = torch.relu(t2)
```

Instead of launching three separate kernels, the compiler can combine these operations into a single fused kernel.

| Metric | Unfused | Fused |
|---|---:|---:|
| Kernel launches | 3 | 1 |
| Logical global memory reads | 5N | 3N |
| Logical global memory writes | 3N | N |
| Logical memory traffic (FP32) | 32N bytes | 16N bytes |
| Intermediate tensor allocations | 2 | 0 |

For this computation, fusion eliminates 50% of logical global memory traffic and two kernel launches. Actual DRAM traffic depends on caching and hardware behavior.

## Compiler Architecture

```mermaid
flowchart TD
    A[Tensor computation graph] --> B[Intermediate representation]
    B --> C[Graph analysis]
    C --> D[Kernel fusion]
    D --> E[Automatic Triton code generation]
    E --> F[Generated Python execution function]
    F --> G[Triton JIT compilation]
    G --> H[GPU execution]
```

The compiler implements its own graph IR, analysis passes, fusion algorithm, and source code generation in C++. Triton serves as the backend responsible for lowering generated kernels to GPU machine code.

### 1. Intermediate Representation

The compiler represents tensor computations as a directed acyclic graph (DAG). Each node contains an operation type, unique ID, input dependencies, tensor shape, and name.

```cpp
struct Node {
    int id;
    OpType op;
    std::vector<int> inputs;
    std::vector<std::int64_t> shape;
    std::string name;
};
```

Example graph construction:

```cpp
Graph g;
int a = g.addInput("a", {1024});
int b = g.addInput("b", {1024});
int c = g.addInput("c", {1024});
int t1 = g.addOperation(OpType::Multiply, {a, b}, "t1");
int t2 = g.addOperation(OpType::Add, {t1, c}, "t2");
g.addOperation(OpType::ReLU, {t2}, "y");
```

The IR stores computation metadata rather than actual tensor values. Graph construction validates operation arity, dependency IDs, and matching operand shapes.

### 2. Graph Analysis

Analysis passes extract information used by subsequent optimization and code generation stages.

| Function | Purpose |
|---|---|
| `computeUseCounts()` | Count uses of each node |
| `computeConsumers()` | Identify operations consuming each node |
| `detectOutputs()` | Identify final graph outputs |
| `topologicalOrder()` | Determine a valid dependency order |
| `computeNumElements()` | Calculate tensor element count |
| `computeTensorBytes()` | Calculate FP32 tensor storage requirements |

### 3. Automatic Kernel Fusion

The compiler traverses operations in reverse topological order and greedily absorbs eligible producer operations into fusion groups.

```cpp
struct FusionGroup {
    int id;
    std::vector<int> operations;
    std::vector<int> inputs;
    std::vector<int> outputs;
};
```

The current fusion policy requires supported elementwise operations, matching shapes, a direct dependency, and a producer with exactly one use. Each group records its external inputs and outputs, determining which tensors must be loaded from or stored to global memory.

For a linear graph, Multiply, Add, and ReLU are fused into one kernel. For a branching graph, a shared intermediate is conservatively materialized and reused by downstream groups.

```mermaid
flowchart TD
    A[a] --> M[Kernel 0: Multiply]
    B[b] --> M
    M --> T[Shared intermediate]
    T --> K[Kernel 1: Add + ReLU]
    C[c] --> K
    T --> R[Kernel 2: ReLU]
    K --> Y[y]
    R --> Z[z]
```

### 4. Automatic Triton Code Generation

The code generator translates fusion groups into Triton kernels, automatically emitting kernel signatures, program IDs, offsets, boundary masks, tensor loads, arithmetic operations, and output stores.

Example generated kernel:

```python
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
```

### 5. Automatic Host Execution Generation

The compiler also generates a Python execution function that accepts input tensors, allocates intermediate and output tensors, computes launch grids, launches kernels in dependency order, and returns final graph outputs.

```python
def execute(v0, v1, v2):
    BLOCK_SIZE = 256
    N = v0.numel()
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    v5 = torch.empty_like(v0)
    kernelGroup_0[grid](v0, v1, v2, v5, N, BLOCK_SIZE, num_warps=4)
    return v5
```

Tensor sizes and launch grids are determined independently for each fusion group. The caller does not need to manage individual kernel launches or intermediate tensors.

## Project Structure

```text
gpu-tensor-compiler/
├── compiler/
│   ├── include/
│   │   ├── ir.hpp
│   │   ├── analysis.hpp
│   │   ├── fusion.hpp
│   │   └── codegen.hpp
│   └── src/
│       ├── ir.cpp
│       ├── analysis.cpp
│       ├── fusion.cpp
│       ├── codegen.cpp
│       └── main.cpp
├── experiments/
│   ├── vector_add.py
│   ├── benchmark.py
│   ├── fusion.py
│   └── benchmark_fusion.py
├── generated_kernels.py
├── generated_kernels2.py
├── test_generated.py
├── test_generated2.py
├── CMakeLists.txt
├── .gitignore
└── README.md
```

| File(s) | Purpose |
|---|---|
| `ir.hpp`, `ir.cpp` | Graph representation, node construction, and validation |
| `analysis.hpp`, `analysis.cpp` | Graph dependency and tensor size analysis |
| `fusion.hpp`, `fusion.cpp` | Fusion eligibility, graph partitioning, and group boundary detection |
| `codegen.hpp`, `codegen.cpp` | Triton kernel and Python execution function generation |
| `main.cpp` | Example graphs, compiler tests, and generated source export |
| `vector_add.py` | Initial Triton vector addition experiment |
| `benchmark.py` | Block size and warp count performance sweeps |
| `fusion.py` | Handwritten fused and unfused Triton implementations |
| `benchmark_fusion.py` | Fusion performance and effective bandwidth measurements |
| `generated_kernels.py` | Generated linear graph module |
| `generated_kernels2.py` | Generated branching graph module |
| `test_generated.py` | Linear graph correctness test against PyTorch |
| `test_generated2.py` | Branching graph correctness test against PyTorch |
| `CMakeLists.txt` | C++ build configuration |
| `.gitignore` | Git exclusions |

## Build and Run

### Requirements

- C++17 compiler and CMake
- Python with PyTorch and Triton
- CUDA-capable NVIDIA GPU and compatible drivers

### Build the C++ compiler

```bash
cmake -S . -B build
cmake --build build
```

### Run the compiler

```bash
./build/compiler_test
```

The executable constructs example graphs, performs analysis and fusion, and exports generated Python modules. This stage runs on the CPU.

### Execute and validate generated kernels

```bash
python test_generated.py
python test_generated2.py
```

Triton JIT-compiles the generated kernels as needed and executes them on the GPU. Correctness tests compare results against independent PyTorch reference computations.

The generated branching execution function has passed correctness tests for 1,024 and 1,003 elements, including a non-block-aligned tensor size that exercises boundary masking.

## Hardware-Aware Optimization (Planned)

The current compiler uses conservative greedy fusion and fixed launch configurations (`BLOCK_SIZE = 256`, `num_warps = 4`). The next phase will replace these fixed decisions with hardware-aware optimization.

### Cost Model

The proposed cost model will characterize fusion groups using logical memory traffic, operation count, arithmetic intensity, kernel launch overhead, estimated register pressure, and occupancy.

An initial analytical performance model is:

```text
Estimated time = launch overhead + max(memory bytes / bandwidth,
                                       compute work / throughput)
```

Target GPU characteristics will include memory bandwidth, compute throughput, SM count, register capacity, and resident warp limits. The model will be calibrated against measurements rather than treating theoretical peak performance as achievable performance.

Potential fusion decisions include materializing versus recomputing shared intermediates and splitting large fusion groups when resource pressure outweighs the benefits of fusion.

### Kernel Scheduling

The scheduler will select per-group block sizes and warp counts based on workload characteristics and target GPU resources. Initial candidate configurations come from the manual Triton experiments:

```python
block_sizes = [128, 256, 512, 1024, 2048]
warp_counts = [1, 2, 4, 8]
```

### Performance Evaluation

Planned comparisons include eager PyTorch, unfused Triton, handwritten fused Triton, and `torch.compile`. Nsight Compute profiling will be used to investigate achieved bandwidth, DRAM traffic, register usage, occupancy, and kernel execution time.

## Current Status

- [x] Manual Triton experiments and fusion benchmarks
- [x] C++ tensor graph IR
- [x] Graph analysis passes
- [x] Automatic greedy kernel fusion
- [x] Automatic Triton kernel generation
- [x] Automatic host execution generation
- [x] Generated branching graph GPU correctness tests
- [ ] Hardware-aware cost model
- [ ] Hardware-aware fusion decisions
- [ ] Hardware-aware kernel scheduling
- [ ] End-to-end performance evaluation and profiling

## Current Limitations

The prototype supports contiguous FP32 CUDA tensors and elementwise Add, Multiply, and ReLU operations with matching operand shapes. Broadcasting, reductions, matrix multiplication, explicit graph output selection, and comprehensive runtime input validation are not yet implemented. Fusion is conservative for shared intermediates, and launch configurations are currently fixed.

## Technology Stack

C++17, Python, Triton, PyTorch, CUDA, CMake, Git, and NVIDIA Nsight Compute (planned profiling).
