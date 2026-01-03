"""
Quick GEMM Benchmark - Smaller sizes for fast testing
"""
import numpy as np
import time


def gemm_baseline(A, B, C):
    """Naive triple-loop GEMM"""
    m, k = A.shape
    k2, n = B.shape
    
    for i in range(m):
        for j in range(n):
            sum_val = 0.0
            for p in range(k):
                sum_val += A[i, p] * B[p, j]
            C[i, j] += sum_val
    
    return C


def gemm_numpy(A, B, C):
    """NumPy optimized GEMM"""
    C += A @ B
    return C


def benchmark_quick():
    """Quick benchmark with small size"""
    print("="*80)
    print("QUICK GEMM BENCHMARK - Testing AI Agent Input Code")
    print("="*80)
    print()
    
    sizes = [128, 256, 512]
    
    for size in sizes:
        m = n = k = size
        
        np.random.seed(42)
        A = np.random.rand(m, k).astype(np.float32)
        B = np.random.rand(k, n).astype(np.float32)
        
        print(f"\nMatrix Size: {size}x{size}")
        print("-" * 80)
        
        # Baseline timing
        times_baseline = []
        for _ in range(5):
            C = np.zeros((m, n), dtype=np.float32)
            start = time.perf_counter()
            gemm_baseline(A, B, C)
            elapsed = (time.perf_counter() - start) * 1e6
            times_baseline.append(elapsed)
        
        mean_baseline = np.mean(times_baseline)
        print(f"Baseline (Python loops): {mean_baseline:,.0f} μs")
        
        # NumPy timing
        times_numpy = []
        for _ in range(5):
            C = np.zeros((m, n), dtype=np.float32)
            start = time.perf_counter()
            gemm_numpy(A, B, C)
            elapsed = (time.perf_counter() - start) * 1e6
            times_numpy.append(elapsed)
        
        mean_numpy = np.mean(times_numpy)
        print(f"NumPy (BLAS):            {mean_numpy:,.0f} μs")
        
        speedup = mean_baseline / mean_numpy
        print(f"Speedup:                 {speedup:.1f}x")
    
    print("\n" + "="*80)
    print("Code for AI Agent Testing:")
    print("="*80)
    print("""
# This is the BASELINE code that should be optimized:
for i in range(m):
    for j in range(n):
        sum_val = 0.0
        for p in range(k):
            sum_val += A[i, p] * B[p, j]
        C[i, j] += sum_val

# AI Agent should recommend: TILING or use NumPy matrix operations
# Expected speedup: 100-1000x by using C += A @ B
""")


if __name__ == "__main__":
    benchmark_quick()
