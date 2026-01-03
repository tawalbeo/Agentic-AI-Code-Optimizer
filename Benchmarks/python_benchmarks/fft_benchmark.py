"""
Python FFT (Fast Fourier Transform) Benchmark
Equivalent to C++ fft.cpp baseline implementation
Uses NumPy for performance
"""
import numpy as np
import time


def fft_baseline(a):
    """
    Recursive Cooley-Tukey FFT implementation
    Matches the C++ baseline implementation exactly
    
    Args:
        a: Complex vector of size n (must be power of 2)
    
    Returns:
        FFT result (complex vector)
    """
    n = len(a)
    
    # Base case
    if n == 1:
        return np.array([a[0]], dtype=np.complex128)
    
    # Compute twiddle factors (nth roots of unity)
    w = np.zeros(n, dtype=np.complex128)
    for i in range(n):
        alpha = -2 * np.pi * i / n
        w[i] = np.cos(alpha) + 1j * np.sin(alpha)
    
    # Split into even and odd indices
    A0 = a[0::2]  # Even indices
    A1 = a[1::2]  # Odd indices
    
    # Recursive calls
    y0 = fft_baseline(A0)
    y1 = fft_baseline(A1)
    
    # Combine results
    y = np.zeros(n, dtype=np.complex128)
    for k in range(n // 2):
        y[k] = y0[k] + w[k] * y1[k]
        y[k + n // 2] = y0[k] - w[k] * y1[k]
    
    return y


def fft_numpy(a):
    """
    NumPy optimized FFT using FFTPACK/FFTW
    Equivalent to MKL version
    
    Args:
        a: Complex vector of size n
    
    Returns:
        FFT result (complex vector)
    """
    # NumPy uses optimized FFTPACK or can link to FFTW/MKL
    return np.fft.fft(a)


def benchmark_fft(size=1024, num_runs=10, use_numpy=False):
    """
    Benchmark FFT with specified size and repetitions
    
    Args:
        size: Vector size (must be power of 2)
        num_runs: Number of timing repetitions
        use_numpy: Use NumPy optimized version instead of baseline
    
    Returns:
        dict with timing statistics
    """
    n = size
    
    # Verify power of 2
    assert (n & (n - 1)) == 0, "Size must be a power of 2"
    
    # Initialize data with real values (matches C++ benchmark)
    np.random.seed(42)
    data = np.arange(n, dtype=np.complex128)
    
    times = []
    
    for run in range(num_runs):
        # Make a copy for each run
        data_copy = data.copy()
        
        # Time the operation
        start = time.perf_counter()
        if use_numpy:
            result = fft_numpy(data_copy)
        else:
            result = fft_baseline(data_copy)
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
    print("FFT BENCHMARK - Python Version")
    print("="*80)
    print()
    
    # Test cases from C++ benchmark: 1024, 2048, 4096, ..., 1048576
    # (powers of 2 from 1024 to 1048576)
    sizes = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    
    for size in sizes:
        print(f"\n--- Vector Size: {size:,} ---")
        
        # Baseline version (recursive - VERY slow for large sizes!)
        # Skip baseline for sizes > 16384 (too slow)
        if size <= 16384:
            print(f"\n[Baseline - Recursive Cooley-Tukey]")
            result = benchmark_fft(size=size, num_runs=10, use_numpy=False)
            print(f"  Mean: {result['mean_us']:,.0f} μs")
            print(f"  Std:  {result['std_us']:,.0f} μs")
            print(f"  Min:  {result['min_us']:,.0f} μs")
            print(f"  Max:  {result['max_us']:,.0f} μs")
        else:
            print(f"\n[Baseline - SKIPPED (too slow for size {size:,})]")
            result = None
        
        # NumPy optimized version (FFTPACK/MKL)
        print(f"\n[NumPy Optimized - FFTPACK/MKL Backend]")
        result_opt = benchmark_fft(size=size, num_runs=10, use_numpy=True)
        print(f"  Mean: {result_opt['mean_us']:,.0f} μs")
        print(f"  Std:  {result_opt['std_us']:,.0f} μs")
        print(f"  Min:  {result_opt['min_us']:,.0f} μs")
        print(f"  Max:  {result_opt['max_us']:,.0f} μs")
        
        # Calculate speedup (if baseline was run)
        if result is not None:
            speedup = result['mean_us'] / result_opt['mean_us']
            print(f"\n  Speedup (Baseline/NumPy): {speedup:.2f}x")
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
