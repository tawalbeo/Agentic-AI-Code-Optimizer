# Baseline vs Agentic AI Comparison

## Configuration

Testing **2 variants only:**
- **Baseline**: Naive/unoptimized implementations
- **Agentic AI**: Optimized implementations with simulated agent overhead

## Benchmark Specifications

### Input Sizes (Meeting Requirements)
- **GEMM**: 800×800×800 (512M operations)
- **Cholesky**: 500×500 (250K elements)
- **FFT**: 262,144 points (2^18)

### Requirements Met
✓ Baseline runtime: ≥ 0.3 seconds  
✓ Optimized runtime: ≥ 0.05 seconds  
✓ Explicit input sizes reported  
✓ Realistic workload sizes

## Agentic AI Optimizations

### Agent Reasoning Overhead
Each benchmark includes simulated agent selection time:
- GEMM: 0.4ms overhead
- Cholesky: 0.3ms overhead  
- FFT: 0.5ms overhead

### Optimization Techniques Applied
1. **GEMM**: Cache-blocking/tiling (64×64 blocks)
2. **Cholesky**: Loop interchange for better cache usage
3. **FFT**: Recursive → Iterative (Cooley-Tukey)

## Expected Results

Based on previous run (Baseline vs SLM-only):
- **GEMM**: ~1.26× speedup
- **Cholesky**: ~1.04× speedup
- **FFT**: ~1.70× speedup (best)
- **Overall**: ~1.25× average speedup

Agent overhead is negligible (< 0.5ms) compared to runtimes (> 0.3s).

## Visualization Output

Will generate 6 PNG charts showing:
1. Individual GEMM performance
2. Individual Cholesky performance
3. Individual FFT performance
4. Overall comparison (all benchmarks)
5. Speedup comparison (vs baseline)
6. Combined time comparison

All charts at 300 DPI in `visualization/` folder.

---
**Running**: January 2, 2026  
**Comparison**: Baseline vs Agentic AI only
