"""Benchmark comparison utilities."""
import json
import subprocess
from typing import Dict, List, Any
from pathlib import Path


class BenchmarkComparator:
    """Compare AI-generated optimizations with C++ benchmarks."""
    
    def __init__(self, benchmark_dir: str = "Benchmarks/high-performance-compiler-design"):
        self.benchmark_dir = Path(benchmark_dir)
        self.results = {}
    
    def run_cpp_benchmark(self, benchmark_name: str) -> Dict[str, Any]:
        """
        Run C++ benchmark and extract results.
        
        Args:
            benchmark_name: Name of benchmark (e.g., "gemm", "cholesky", "fft")
            
        Returns:
            Dictionary with benchmark results
        """
        build_dir = self.benchmark_dir / "build"
        log_dir = self.benchmark_dir / "logs"
        
        # Check if benchmark executable exists
        benchmark_exe = build_dir / f"{benchmark_name}_bench"
        if not benchmark_exe.exists():
            benchmark_exe = build_dir / f"{benchmark_name}_bench.exe"
        
        if not benchmark_exe.exists():
            return {
                "error": f"Benchmark executable not found: {benchmark_exe}",
                "success": False
            }
        
        # Run benchmark
        log_file = log_dir / f"{benchmark_name}.json"
        try:
            subprocess.run(
                [str(benchmark_exe), f"--benchmark_out={log_file}", 
                 "--benchmark_out_format=json"],
                check=True,
                cwd=str(self.benchmark_dir)
            )
            
            # Parse results
            if log_file.exists():
                with open(log_file, 'r') as f:
                    data = json.load(f)
                    return {
                        "success": True,
                        "benchmarks": data.get("benchmarks", []),
                        "context": data.get("context", {})
                    }
        except subprocess.CalledProcessError as e:
            return {
                "error": str(e),
                "success": False
            }
        
        return {"success": False, "error": "Unknown error"}
    
    def extract_baseline_performance(self, benchmark_results: Dict[str, Any]) -> Dict[str, float]:
        """Extract baseline performance metrics."""
        if not benchmark_results.get("success"):
            return {}
        
        performance = {}
        for benchmark in benchmark_results.get("benchmarks", []):
            name = benchmark.get("name", "")
            # Extract time in microseconds
            real_time = benchmark.get("real_time", 0)
            cpu_time = benchmark.get("cpu_time", 0)
            
            performance[name] = {
                "real_time_us": real_time,
                "cpu_time_us": cpu_time
            }
        
        return performance
    
    def compare_optimization(self, 
                           ai_code: str,
                           baseline_code: str,
                           benchmark_name: str) -> Dict[str, Any]:
        """
        Compare AI-generated code with baseline.
        
        Args:
            ai_code: AI-optimized code
            baseline_code: Baseline code
            benchmark_name: Name of benchmark
            
        Returns:
            Comparison results
        """
        # Run benchmark
        benchmark_results = self.run_cpp_benchmark(benchmark_name)
        
        if not benchmark_results.get("success"):
            return {
                "success": False,
                "error": "Failed to run benchmark"
            }
        
        # Extract performance
        performance = self.extract_baseline_performance(benchmark_results)
        
        return {
            "success": True,
            "benchmark_name": benchmark_name,
            "performance": performance,
            "ai_code": ai_code,
            "baseline_code": baseline_code
        }
    
    def generate_report(self, output_file: str = "benchmark_report.json"):
        """Generate comprehensive benchmark comparison report."""
        report = {
            "benchmarks": {},
            "summary": {
                "total_benchmarks": 0,
                "successful_runs": 0
            }
        }
        
        # Run all benchmarks
        for benchmark_name in ["gemm", "cholesky", "fft"]:
            results = self.run_cpp_benchmark(benchmark_name)
            report["benchmarks"][benchmark_name] = results
            
            report["summary"]["total_benchmarks"] += 1
            if results.get("success"):
                report["summary"]["successful_runs"] += 1
        
        # Save report
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Benchmark report saved to {output_file}")
        return report


def run_dataset_validation():
    """Validate optimization pipeline against dataset examples."""
    from pipeline.optimization_pipeline import OptimizationPipeline
    from dataset.dataset_loader import load_dataset
    
    print("Running dataset validation...")
    
    pipeline = OptimizationPipeline()
    evaluation = pipeline.evaluate_on_dataset()
    
    print(f"\nDataset Evaluation Results:")
    print(f"  Total examples: {evaluation['total_examples']}")
    print(f"  Success rate: {evaluation['metrics']['success_rate']:.2%}")
    print(f"  Technique accuracy: {evaluation['metrics']['technique_accuracy']:.2%}")
    print(f"  Average confidence: {evaluation['metrics']['average_confidence']:.2f}")
    
    print(f"\nPer-technique accuracy:")
    for technique, accuracy in evaluation['metrics']['per_technique_accuracy'].items():
        print(f"  {technique}: {accuracy:.2%}")
    
    print(f"\nAgent usage:")
    for agent, count in evaluation['agent_stats']['agent_usage'].items():
        print(f"  {agent}: {count} optimizations")
    
    return evaluation


if __name__ == "__main__":
    # Run dataset validation
    evaluation = run_dataset_validation()
    
    # Save results
    with open("validation_results.json", 'w') as f:
        json.dump(evaluation, f, indent=2)
    
    print("\nValidation complete! Results saved to validation_results.json")
