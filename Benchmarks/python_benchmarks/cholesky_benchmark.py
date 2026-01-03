"""
Python Cholesky Factorization Benchmark
Equivalent to C++ cholesky.cpp baseline implementation
Uses NumPy for performance
"""
import numpy as np
import time
from scipy.linalg import cholesky


def generate_spd_matrix(n):
    """
    Generate a symmetric positive-definite matrix
    Matches the C++ generateSPDMatrix function
    
    Args:
        n: Matrix dimension
    
    Returns:
        n x n SPD matrix
    """
    # Method: A = B @ B.T where B is random
    # This guarantees positive definiteness
    B = np.random.rand(n, n).astype(np.float64)
    A = B @ B.T
    
    # Add diagonal dominance for numerical stability
    A += np.eye(n) * n
    
    return A


def cholesky_baseline(A):
    """
    In-place Cholesky decomposition: A = L @ L.T
    Matches the C++ baseline implementation exactly
    
    Args:
        A: n x n symmetric positive-definite matrix (modified in-place)
    
    Returns:
        Lower triangular L (stored in A)
    """
    n = A.shape[0]
    
    # Outer product form - matches C++ code
    for k in range(n):
        # Diagonal element
        A[k, k] = np.sqrt(A[k, k])
        
        # Column below diagonal
        for i in range(k + 1, n):
            A[i, k] /= A[k, k]
        
        # Update remaining submatrix
        for j in range(k + 1, n):
            for i in range(j, n):
                A[i, j] -= A[i, k] * A[j, k]
    
    return A


def cholesky_numpy(A):
    """
    NumPy/SciPy optimized Cholesky using LAPACK
    Equivalent to MKL version
    
    Args:
        A: n x n symmetric positive-definite matrix
    
    Returns:
        Lower triangular L
    """
    # SciPy uses LAPACK dpotrf underneath (same as MKL)
    L = cholesky(A, lower=True)
    return L


def benchmark_cholesky(size=256, num_runs=10, use_numpy=False):
    """
    Benchmark Cholesky decomposition with specified size and repetitions
    
    Args:
        size: Matrix dimension (size x size matrix)
        num_runs: Number of timing repetitions
        use_numpy: Use NumPy/SciPy optimized version instead of baseline
    
    Returns:
        dict with timing statistics
    """
    n = size
    
    # Generate SPD matrix once
    np.random.seed(42)
    A_original = generate_spd_matrix(n)
    
    times = []
    
    for run in range(num_runs):
        # Make a copy for each run (in-place modification)
        A = A_original.copy()
        
        # Time the operation
        start = time.perf_counter()
        if use_numpy:
            L = cholesky_numpy(A)
        else:
            L = cholesky_baseline(A)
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
    print("CHOLESKY FACTORIZATION BENCHMARK - Python Version")
    print("="*80)
    print()
    
    # Test cases from C++ benchmark: 64, 128, 256, 512, 1024
    # (powers of 2 from 64 to 1024)
    sizes = [64, 128, 256, 512, 1024]
    
    for size in sizes:
        print(f"\n--- Matrix Size: {size}x{size} ---")
        
        # Baseline version (triple loop - slow!)
        print(f"\n[Baseline - Triple Nested Loop]")
        result = benchmark_cholesky(size=size, num_runs=10, use_numpy=False)
        print(f"  Mean: {result['mean_us']:,.0f} μs")
        print(f"  Std:  {result['std_us']:,.0f} μs")
        print(f"  Min:  {result['min_us']:,.0f} μs")
        print(f"  Max:  {result['max_us']:,.0f} μs")
        
        # NumPy/SciPy optimized version (LAPACK - like MKL)
        print(f"\n[NumPy/SciPy Optimized - LAPACK Backend]")
        result_opt = benchmark_cholesky(size=size, num_runs=10, use_numpy=True)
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
