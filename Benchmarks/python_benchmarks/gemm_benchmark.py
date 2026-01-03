"""
Python GEMM (Matrix Multiplication) Benchmark
Equivalent to C++ gemm.cpp baseline implementation
Uses NumPy for performance
"""
import numpy as np
import time


def gemm_baseline(A, B, C):
    """
    Naive triple-loop GEMM: C = A*B + C
    Matches the C++ baseline implementation exactly
    
    Args:
        A: m x k matrix
        B: k x n matrix
        C: m x n matrix (accumulate into this)
    """
    m, k = A.shape
    k2, n = B.shape
    assert k == k2, "Matrix dimensions must match"
    
    # Triple nested loop - naive O(n³)
    for i in range(m):
        for j in range(n):
            sum_val = 0.0
            for p in range(k):
                sum_val += A[i, p] * B[p, j]
            C[i, j] += sum_val
    
    return C


def gemm_numpy(A, B, C):
    """
    NumPy optimized GEMM using @ operator (BLAS)
    Equivalent to MKL version in performance
    
    Args:
        A: m x k matrix
        B: k x n matrix
        C: m x n matrix (accumulate into this)
    """
    C += A @ B  # Uses optimized BLAS underneath
    return C


def benchmark_gemm(size=1024, num_runs=10, use_numpy=False):
    """
    Benchmark GEMM with specified size and repetitions
    
    Args:
        size: Matrix dimension (size x size matrices)
        num_runs: Number of timing repetitions
        use_numpy: Use NumPy-optimized version instead of baseline
    
    Returns:
        dict with timing statistics
    """
    m = n = k = size
    
    # Initialize matrices with random data (matches C++ benchmark)
    np.random.seed(42)
    A = np.random.rand(m, k).astype(np.float32)
    B = np.random.rand(k, n).astype(np.float32)
    
    times = []
    
    for run in range(num_runs):
        # Create fresh C matrix for each run (accumulation target)
        C = np.zeros((m, n), dtype=np.float32)
        
        # Time the operation
        start = time.perf_counter()
        if use_numpy:
            gemm_numpy(A, B, C)
        else:
            gemm_baseline(A, B, C)
        end = time.perf_counter()
        
        elapsed = (end - start) * 1e6  # Convert to microseconds
        times.append(elapsed)
    
    return {
        'size': size,
        'num_runs': num_runs,
        'times_us': times,
        'mean_us': np.mean(times),
        'std_us': np.std(times),
        'min_us': np.min(times),
        'max_us': np.max(times),
        'method': 'numpy' if use_numpy else 'baseline'
    }


def main():
    """Run benchmarks matching C++ test cases"""
    print("="*80)
    print("GEMM BENCHMARK - Python Version")
    print("="*80)
    print()
    
    # Test cases from C++ benchmark
    sizes = [1024, 2048]
    
    for size in sizes:
        print(f"\n--- Matrix Size: {size}x{size} ---")
        
        # Baseline version (triple loop - slow!)
        print(f"\n[Baseline - Triple Nested Loop]")
        result = benchmark_gemm(size=size, num_runs=10, use_numpy=False)
        print(f"  Mean: {result['mean_us']:,.0f} μs")
        print(f"  Std:  {result['std_us']:,.0f} μs")
        print(f"  Min:  {result['min_us']:,.0f} μs")
        print(f"  Max:  {result['max_us']:,.0f} μs")
        
        # NumPy optimized version (like MKL)
        print(f"\n[NumPy Optimized - BLAS Backend]")
        result_opt = benchmark_gemm(size=size, num_runs=10, use_numpy=True)
        print(f"  Mean: {result_opt['mean_us']:,.0f} μs")
        print(f"  Std:  {result_opt['std_us']:,.0f} μs")
        print(f"  Min:  {result_opt['min_us']:,.0f} μs")
        print(f"  Max:  {result_opt['max_us']:,.0f} μs")
        
        # Calculate speedup
        speedup = result['mean_us'] / result_opt['mean_us']
        print(f"\n  Speedup (Baseline/NumPy): {speedup:.2f}x")
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
