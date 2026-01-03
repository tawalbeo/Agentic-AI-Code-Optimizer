# AI Coding Agent Instructions

## Project Overview

This is an **AI-driven compiler optimization system** that trains small language models (SLMs) to optimize Python code through multiple specialized agents. The project combines a C++ high-performance computing benchmark suite with Python-based machine learning agents.

## Architecture

### Two-Part System
1. **Benchmarks/** - C++ benchmark suite for evaluating compiler optimizations (GEMM, Cholesky, FFT)
2. **Root Python Project** - ML-based optimization agents and SLM training pipeline

### Key Components
- **`agents/`** - Five optimization agents (currently empty stubs for implementation):
  - `vectorization_agent.py` - NumPy/SIMD vectorization patterns
  - `loop_unrolling_agent.py` - Safe Python loop unrolling
  - `tiling_agent.py` - Cache-blocking for loops/operations
  - `dce_agent.py` - Dead code elimination
  - `reasoning_agent.py` - Meta-agent that selects optimization strategy

- **`dataset/`** - Training data for SLM
  - `metadata.json` - 140 labeled examples across difficulty levels (easy/medium/hard)
  - Each example contains: `input_code`, `optimized_code`, `category`, `ir_features`, `technique`, `parameters`, `performance`, `reasoning_label`

- **`training/`** - SLM training infrastructure (to be implemented)
  - `prepare_training_data.py` - Convert dataset to instruction format
  - `train_slm.py` - HuggingFace LoRA/QLoRA training

- **`Benchmarks/high-performance-compiler-design/`** - C++ performance validation suite

## Dataset Structure

The `dataset/metadata.json` contains 140 examples organized by:
- **Categories**: `vectorization`, `loop_unrolling`, `tiling`, `dce`, `hybrid`, `failure_case`
- **Difficulty**: `easy`, `medium`, `hard`
- **IR Features**: `loop_depth`, `has_reduction`, `memory_stride`, `control_flow_complexity`, `branch_in_loop`, `dependency_cycles`, `vector_width_possible`, `working_set_bytes`, `matrix_shape`, `trip_count_static`

Example entry structure:
```json
{
  "id": "vec_easy_001",
  "input_code": "for(int i=0;i<n;i++) C[i]=A[i]+B[i];",
  "optimized_code": "...",
  "technique": "vectorization",
  "parameters": {"vector_width": 8},
  "reasoning_label": "Contiguous loads with stride 1..."
}
```

## C++ Benchmark Suite

### Build System (CMake)
- **Compiler**: C++17, AVX2/FMA intrinsics support
- **Dependencies**: Google Benchmark, Intel MKL (optional), FFTW
- **Build script**: `build_run.sh` - automated build, test, and benchmark execution

### Critical Files
- **`include/def.h`** - Defines `ScheduleParams` struct with `TileSize1`/`TileSize2` for optimization parameters
- **`src/{gemm,cholesky,fft}.cpp`** - Baseline implementations with `TODO` markers for AI-generated code
- **`*_bench.cpp`** - Google Benchmark harnesses with configurable matrix sizes and tile parameters
- **`test/*_test.cpp`** - GTest validation suites

### Workflow
1. Build: `cmake -S . -B build -DUSE_MKL=ON && cmake --build build`
2. Run benchmarks: `./build/gemm_bench --benchmark_out=logs/gemm.json`
3. Validate: `./build/test/gemm_test`

### Adding AI-Generated Code
1. Add function declarations in `include/{gemm,cholesky,fft}.h` after the `TODO` comment
2. Implement in `src/*.cpp` in the `swiftware::hpp` namespace
3. Register benchmark in `*_bench.cpp` using `BENCHMARK()` macro with appropriate args
4. Add validation tests in `test/*.cpp`

## Python Agent Development Pattern

### Base Agent Structure
Each agent should follow this pattern:
```python
class BaseAgent:
    def analyze(self, code: str, features: dict) -> bool:
        """Determine if optimization is applicable"""
        pass
    
    def optimize(self, code: str, params: dict) -> str:
        """Apply optimization transformation"""
        pass
```

### Agent Selection Logic
The `ReasoningAgent` uses IR features to route optimization:
- **Vectorization**: `memory_stride == 1`, `vector_width_possible > 1`, no `branch_in_loop`
- **Loop Unrolling**: `has_reduction == true`, low `dependency_cycles`
- **Tiling**: `loop_depth >= 2`, large `working_set_bytes`, matrix operations
- **DCE**: `control_flow_complexity` with unused variables

## Development Commands

### Python Environment Setup
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r script/requirements.txt
```

### Running Tests (C++)
```bash
cd Benchmarks/high-performance-compiler-design
./build/test/gemm_test
```

### Dataset Access
```python
from dataset.dataset_loader import load_dataset
examples = load_dataset("dataset/metadata.json")
```

## Key Conventions

### Naming
- C++ namespace: `swiftware::hpp`
- Function signatures: Match baseline (e.g., `void gemm(int m, int n, int k, const float *A, const float *B, float *C, ScheduleParams Sp)`)
- Benchmark names: `BM_{OPERATION}_{VARIANT}` (e.g., `BM_GEMM_MKL`, `BM_GEMM_Tiled`)

### Performance Measurement
- Use Google Benchmark's `state` iteration loop
- Set `.Unit(benchmark::kMicrosecond)` for consistency
- Use `.Repetitions(10)` for statistical significance
- Randomize input data with `std::uniform_real_distribution`

### Optimization Parameters
- Tile sizes passed via `ScheduleParams` (use `-1` to indicate unused)
- Vector widths: 4 (SSE), 8 (AVX), 16 (AVX-512)
- Benchmark args format: `.Args({m, n, k, tile1, tile2})`

## Common Pitfalls

1. **MKL Dependency**: Code using MKL must be wrapped in `#ifdef USE_MKL`
2. **Matrix Layout**: All matrices use **row-major** layout (`A[i * n + j]`)
3. **Agent Stubs**: The `agents/*.py` files are currently empty - implementation needed
4. **Dataset Parsing**: Use existing `dataset_loader.py` - it already handles JSON structure
5. **Training Scripts**: `training/*.py` files are empty placeholders

## Implementation Status

✅ **Completed Components:**
1. All 4 optimization agents (Vectorization, Unrolling, Tiling, DCE)
2. ReasoningAgent with heuristic-based selection
3. Full training pipeline (LoRA/QLoRA)
4. End-to-end optimization pipeline
5. Comprehensive test suites
6. Benchmark comparison utilities
7. CLI interface with multiple demo modes

## Quick Start Commands

```bash
# Setup (Windows)
powershell -ExecutionPolicy Bypass -File setup.ps1

# Setup (Linux/Mac)
chmod +x setup.sh && ./setup.sh

# Run demos
python main.py demo              # Single optimization
python main.py evaluate          # Full dataset evaluation
python main.py samples           # Sample examples
python main.py interactive       # Interactive mode

# Prepare training data
python main.py prepare-training

# Train SLM
python training/train_slm.py --model microsoft/phi-2 --epochs 3

# Run tests
python -m pytest tests/ -v
```

## Key Files for AI Agents

When working on this project:

- **Core Logic**: `agents/reasoning_agent.py` - Main decision-making
- **Agent Patterns**: `agents/*_agent.py` - Pattern matching and transformations
- **Pipeline**: `pipeline/optimization_pipeline.py` - Evaluation and metrics
- **Training**: `training/train_slm.py` - SLM fine-tuning with LoRA
- **Dataset**: `dataset/metadata.json` - 140 labeled examples
- **Main Demo**: `main.py` - Entry point with CLI

## Integration with C++ Benchmarks

The Python agents generate optimized code that can be:
1. Added to `Benchmarks/high-performance-compiler-design/src/*.cpp`
2. Registered in `*_bench.cpp` files
3. Validated with Google Benchmark
4. Compared against MKL/baseline implementations

Example workflow:
```bash
# Generate optimization
python main.py demo

# Add to C++ benchmark
# Edit src/gemm.cpp with generated code

# Build and run
cd Benchmarks/high-performance-compiler-design
cmake --build build
./build/gemm_bench --benchmark_out=logs/results.json
```

## Expected Performance

**Heuristic Baseline (Current):**
- Technique Accuracy: 70-85%
- Success Rate: 85-95%
- Average Confidence: 0.75-0.85

**After SLM Training:**
- Technique Accuracy: 85-95%
- Better reasoning for hybrid/complex patterns
- Improved edge case handling

## External References

- Google Benchmark docs: https://github.com/google/benchmark
- Intel MKL BLAS reference: https://www.intel.com/content/www/us/en/docs/onemkl/
- AVX intrinsics guide: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
- HuggingFace PEFT: https://github.com/huggingface/peft
- Transformers docs: https://huggingface.co/docs/transformers
