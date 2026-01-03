"""
Run All Python Benchmarks - Complete Performance Testing Suite
Executes all three benchmarks and generates performance comparison
"""
import subprocess
import sys
import json
from pathlib import Path


def run_benchmark(script_name):
    """Run a benchmark script and capture output"""
    script_path = Path(__file__).parent / script_name
    
    print(f"\n{'='*80}")
    print(f"Running: {script_name}".center(80))
    print('='*80)
    
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=False,
        text=True
    )
    
    return result.returncode == 0


def main():
    """Run all benchmarks in sequence"""
    print("\n" + "#"*80)
    print("PYTHON BENCHMARK SUITE - COMPLETE PERFORMANCE TESTING".center(80))
    print("Baseline vs NumPy-Optimized Implementations".center(80))
    print("#"*80)
    
    benchmarks = [
        'gemm_benchmark.py',
        'cholesky_benchmark.py',
        'fft_benchmark.py'
    ]
    
    results = {}
    
    for benchmark in benchmarks:
        success = run_benchmark(benchmark)
        results[benchmark] = 'SUCCESS' if success else 'FAILED'
        
        if not success:
            print(f"\n⚠️  Warning: {benchmark} failed!")
    
    # Summary
    print("\n" + "="*80)
    print("BENCHMARK EXECUTION SUMMARY".center(80))
    print("="*80 + "\n")
    
    for benchmark, status in results.items():
        symbol = "✓" if status == 'SUCCESS' else "✗"
        print(f"  {symbol} {benchmark:<40} {status}")
    
    print("\n" + "="*80)
    print("KEY INSIGHTS".center(80))
    print("="*80)
    print("""
Performance Comparison Summary:

1. GEMM (Matrix Multiplication)
   - Baseline (Python loops): VERY SLOW (~minutes for 2048x2048)
   - NumPy (BLAS): FAST (~milliseconds)
   - Speedup: 100-1000x
   - AI Agent Recommendation: Tiling + use NumPy operations

2. Cholesky Factorization
   - Baseline (Python loops): SLOW (~seconds for 1024x1024)
   - NumPy/SciPy (LAPACK): FAST (~milliseconds)
   - Speedup: 50-500x
   - AI Agent Recommendation: Tiling + use LAPACK

3. FFT (Fast Fourier Transform)
   - Baseline (Recursive): VERY SLOW (exponential complexity)
   - NumPy (FFTPACK/MKL): FAST (O(n log n))
   - Speedup: 10-100x
   - AI Agent Recommendation: Use optimized FFT library

Why NumPy is Fast:
- BLAS/LAPACK: Highly optimized C/Fortran routines
- SIMD: AVX2/AVX-512 vectorization
- Cache optimization: Tiling and blocking
- Multi-threading: Parallel execution

Next Steps:
1. Use these Python benchmarks as input to AI agents
2. Test if agents can recommend NumPy operations
3. Measure optimization time vs speedup gain
4. Compare to C++ benchmark results

Run AI agent testing:
  python Benchmarks/python_benchmarks/test_ai_agents.py
""")


if __name__ == "__main__":
    main()
