"""Comprehensive test suite with easy, medium, and hard test cases."""
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents import ReasoningAgent


class ComprehensiveTestSuite:
    """Test suite with categorized difficulty levels."""
    
    def __init__(self):
        self.agent = ReasoningAgent()
        self.results = []
    
    def get_all_tests(self) -> List[Dict[str, Any]]:
        """Get all test cases organized by difficulty."""
        return {
            "easy": self.get_easy_tests(),
            "medium": self.get_medium_tests(),
            "hard": self.get_hard_tests()
        }
    
    def get_easy_tests(self) -> List[Dict[str, Any]]:
        """Easy test cases - clear optimization patterns."""
        return [
            # Vectorization - Easy
            {
                "id": "easy_vec_001",
                "name": "Simple element-wise addition",
                "code": "for(int i=0;i<n;i++) C[i]=A[i]+B[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 8192
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            {
                "id": "easy_vec_002",
                "name": "Element-wise subtraction",
                "code": "for(int i=0;i<n;i++) X[i]=Y[i]-Z[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 12288
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            {
                "id": "easy_vec_003",
                "name": "Scalar multiply",
                "code": "for(int i=0;i<n;i++) D[i]=A[i]*2.0f;",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 8192
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            
            # Loop Unrolling - Easy
            {
                "id": "easy_unroll_001",
                "name": "Simple sum reduction",
                "code": "for(int i=0;i<n;i++) sum+=A[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 4096
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            {
                "id": "easy_unroll_002",
                "name": "Product reduction",
                "code": "for(int i=0;i<n;i++) prod*=A[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 4096
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            {
                "id": "easy_unroll_003",
                "name": "Max finding",
                "code": "for(int i=0;i<n;i++) if(A[i]>max) max=A[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 1, "branch_in_loop": True,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 4096
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            
            # Tiling - Easy
            {
                "id": "easy_tile_001",
                "name": "2D matrix addition (small)",
                "code": "for(int i=0;i<N;i++) for(int j=0;j<N;j++) C[i][j]=A[i][j]+B[i][j];",
                "features": {
                    "loop_depth": 2, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 196608, "matrix_shape": (256, 256)
                },
                "expected_technique": "tiling",
                "expected_agent": "TilingAgent"
            },
            
            # DCE - Easy
            {
                "id": "easy_dce_001",
                "name": "Unused variable",
                "code": "int x=A[0]; int y=A[1]; int z=x+y; int unused=z*5; return z;",
                "features": {
                    "loop_depth": 0, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 1, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 16
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            },
            {
                "id": "easy_dce_002",
                "name": "Dead assignment",
                "code": "int x=10; x=20; x=30; return x;",
                "features": {
                    "loop_depth": 0, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 4
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            }
        ]
    
    def get_medium_tests(self) -> List[Dict[str, Any]]:
        """Medium test cases - some ambiguity or multiple valid approaches."""
        return [
            # Vectorization - Medium
            {
                "id": "med_vec_001",
                "name": "FMA pattern",
                "code": "for(int i=0;i<n;i++) Out[i]=In1[i]*In2[i]+Bias;",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 12288
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            {
                "id": "med_vec_002",
                "name": "SIMD with sqrt",
                "code": "for(int i=0;i<n;i++) R[i]=sqrt(A[i]);",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 8192
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            {
                "id": "med_vec_003",
                "name": "Strided access",
                "code": "for(int i=0;i<n;i++) B[i]=A[i*2];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 2,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 4,
                    "working_set_bytes": 8192
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            
            # Loop Unrolling - Medium
            {
                "id": "med_unroll_001",
                "name": "Dot product",
                "code": "for(int i=0;i<n;i++) result+=A[i]*B[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 2, "vector_width_possible": 1,
                    "working_set_bytes": 8192
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            {
                "id": "med_unroll_002",
                "name": "Weighted sum",
                "code": "for(int i=0;i<n;i++) sum+=A[i]*weights[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 2, "vector_width_possible": 1,
                    "working_set_bytes": 8192
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            {
                "id": "med_unroll_003",
                "name": "Conditional accumulation",
                "code": "for(int i=0;i<n;i++) if(A[i]>threshold) count++;",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 1, "branch_in_loop": True,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 4096
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            
            # Tiling - Medium
            {
                "id": "med_tile_001",
                "name": "Matrix-vector multiply",
                "code": "for(int i=0;i<M;i++) for(int j=0;j<N;j++) Y[i]+=A[i][j]*X[j];",
                "features": {
                    "loop_depth": 2, "has_reduction": True, "memory_stride": 8,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 4,
                    "working_set_bytes": 524288, "matrix_shape": (512, 256)
                },
                "expected_technique": "tiling",
                "expected_agent": "TilingAgent"
            },
            {
                "id": "med_tile_002",
                "name": "2D convolution (3x3)",
                "code": "for(int i=1;i<H-1;i++) for(int j=1;j<W-1;j++) for(int di=-1;di<=1;di++) for(int dj=-1;dj<=1;dj++) Out[i][j]+=In[i+di][j+dj]*kernel[di+1][dj+1];",
                "features": {
                    "loop_depth": 4, "has_reduction": True, "memory_stride": 8,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 1048576, "matrix_shape": (512, 512)
                },
                "expected_technique": "tiling",
                "expected_agent": "TilingAgent"
            },
            
            # DCE - Medium
            {
                "id": "med_dce_001",
                "name": "Multiple unused paths",
                "code": "int a=x+y; int b=a*2; int c=b+z; int unused1=a*5; int unused2=b-3; return c;",
                "features": {
                    "loop_depth": 0, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 2, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 20
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            },
            {
                "id": "med_dce_002",
                "name": "Conditional dead code",
                "code": "if(flag) { int x=10; int y=x*2; } else { int z=20; } return flag;",
                "features": {
                    "loop_depth": 0, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 3, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 12
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            }
        ]
    
    def get_hard_tests(self) -> List[Dict[str, Any]]:
        """Hard test cases - ambiguous, hybrid patterns, or edge cases."""
        return [
            # Vectorization - Hard
            {
                "id": "hard_vec_001",
                "name": "Complex FMA chain",
                "code": "for(int i=0;i<n;i++) D[i]=A[i]*B[i]+C[i]*E[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 20480
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            {
                "id": "hard_vec_002",
                "name": "Vectorization with gather",
                "code": "for(int i=0;i<n;i++) B[i]=A[idx[i]];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": -1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 4,
                    "working_set_bytes": 8192
                },
                "expected_technique": "vectorization",
                "expected_agent": "VectorizationAgent"
            },
            
            # Loop Unrolling - Hard
            {
                "id": "hard_unroll_001",
                "name": "High-dependency reduction",
                "code": "for(int i=0;i<n;i++) { temp=A[i]*B[i]; result+=temp*temp; }",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 3, "vector_width_possible": 1,
                    "working_set_bytes": 8192
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            {
                "id": "hard_unroll_002",
                "name": "Recurrence relation",
                "code": "for(int i=1;i<n;i++) A[i]=A[i-1]*2+B[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 4, "vector_width_possible": 1,
                    "working_set_bytes": 8192
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            },
            
            # Tiling - Hard
            {
                "id": "hard_tile_001",
                "name": "GEMM (large matrices)",
                "code": "for(int i=0;i<M;i++) for(int j=0;j<N;j++) for(int k=0;k<K;k++) C[i][j]+=A[i][k]*B[k][j];",
                "features": {
                    "loop_depth": 3, "has_reduction": True, "memory_stride": 8,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 1,
                    "working_set_bytes": 3145728, "matrix_shape": (1024, 1024)
                },
                "expected_technique": "tiling",
                "expected_agent": "TilingAgent"
            },
            {
                "id": "hard_tile_002",
                "name": "Cholesky decomposition inner loop",
                "code": "for(int i=k+1;i<n;i++) for(int j=k+1;j<n;j++) A[i][j]-=A[i][k]*A[j][k];",
                "features": {
                    "loop_depth": 2, "has_reduction": True, "memory_stride": 8,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 2, "vector_width_possible": 1,
                    "working_set_bytes": 2097152, "matrix_shape": (512, 512)
                },
                "expected_technique": "tiling",
                "expected_agent": "TilingAgent"
            },
            
            # DCE - Hard
            {
                "id": "hard_dce_001",
                "name": "Complex control flow",
                "code": "if(a) { int x=10; if(b) { int y=x+1; } else { int z=x*2; } } int w=5; return w;",
                "features": {
                    "loop_depth": 0, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 5, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 16
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            },
            {
                "id": "hard_dce_002",
                "name": "Dead loop",
                "code": "for(int i=0;i<n;i++) { int temp=A[i]*2; } return B[0];",
                "features": {
                    "loop_depth": 1, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 2, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 1,
                    "working_set_bytes": 4096
                },
                "expected_technique": "dce",
                "expected_agent": "DCEAgent"
            },
            
            # Hybrid/Ambiguous - Hard
            {
                "id": "hard_hybrid_001",
                "name": "Could be vectorization OR tiling",
                "code": "for(int i=0;i<M;i++) for(int j=0;j<N;j++) C[i][j]=A[i][j]*scale;",
                "features": {
                    "loop_depth": 2, "has_reduction": False, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 0, "vector_width_possible": 8,
                    "working_set_bytes": 524288, "matrix_shape": (512, 256)
                },
                "expected_technique": "vectorization",  # or tiling - both valid
                "expected_agent": "VectorizationAgent"  # heuristic prefers vectorization
            },
            {
                "id": "hard_hybrid_002",
                "name": "Small reduction (unroll OR vectorize)",
                "code": "for(int i=0;i<4;i++) sum+=A[i];",
                "features": {
                    "loop_depth": 1, "has_reduction": True, "memory_stride": 1,
                    "control_flow_complexity": 0, "branch_in_loop": False,
                    "dependency_cycles": 1, "vector_width_possible": 4,
                    "working_set_bytes": 16, "trip_count_static": 4
                },
                "expected_technique": "loop_unrolling",
                "expected_agent": "LoopUnrollingAgent"
            }
        ]
    
    def run_test(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single test case and collect metrics."""
        start_time = time.perf_counter()
        
        result = self.agent.optimize(
            test_case["code"],
            test_case["features"]
        )
        
        end_time = time.perf_counter()
        inference_time = (end_time - start_time) * 1000  # Convert to ms
        
        # Check correctness
        agent_correct = result["agent"] == test_case["expected_agent"]
        technique_correct = result["technique"] == test_case["expected_technique"]
        
        return {
            "test_id": test_case["id"],
            "name": test_case["name"],
            "difficulty": test_case["id"].split("_")[0],
            "category": test_case["expected_technique"],
            "expected_agent": test_case["expected_agent"],
            "expected_technique": test_case["expected_technique"],
            "actual_agent": result["agent"],
            "actual_technique": result["technique"],
            "agent_correct": agent_correct,
            "technique_correct": technique_correct,
            "confidence": result["confidence"],
            "inference_time_ms": inference_time,
            "success": result["success"],
            "reason": result["reason"]
        }
    
    def run_all_tests(self):
        """Run all tests and collect results."""
        all_tests = self.get_all_tests()
        
        print("\n" + "="*70)
        print("COMPREHENSIVE TEST SUITE")
        print("="*70)
        
        total_tests = sum(len(tests) for tests in all_tests.values())
        current = 0
        
        for difficulty, tests in all_tests.items():
            print(f"\n--- Running {difficulty.upper()} tests ({len(tests)} tests) ---")
            
            for test_case in tests:
                current += 1
                print(f"[{current}/{total_tests}] {test_case['name']}...", end=" ")
                
                result = self.run_test(test_case)
                self.results.append(result)
                
                status = "✓" if result["technique_correct"] else "✗"
                print(f"{status} ({result['confidence']*100:.0f}% confidence, {result['inference_time_ms']:.2f}ms)")
        
        return self.results
    
    def get_summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        if not self.results:
            return {}
        
        # Overall metrics
        total = len(self.results)
        technique_correct = sum(1 for r in self.results if r["technique_correct"])
        agent_correct = sum(1 for r in self.results if r["agent_correct"])
        
        # By difficulty
        by_difficulty = {}
        for difficulty in ["easy", "med", "hard"]:
            diff_results = [r for r in self.results if r["difficulty"] == difficulty]
            if diff_results:
                by_difficulty[difficulty] = {
                    "total": len(diff_results),
                    "technique_accuracy": sum(1 for r in diff_results if r["technique_correct"]) / len(diff_results),
                    "agent_accuracy": sum(1 for r in diff_results if r["agent_correct"]) / len(diff_results),
                    "avg_confidence": sum(r["confidence"] for r in diff_results) / len(diff_results),
                    "avg_time_ms": sum(r["inference_time_ms"] for r in diff_results) / len(diff_results)
                }
        
        # By category
        by_category = {}
        for category in ["vectorization", "loop_unrolling", "tiling", "dce"]:
            cat_results = [r for r in self.results if r["category"] == category]
            if cat_results:
                by_category[category] = {
                    "total": len(cat_results),
                    "technique_accuracy": sum(1 for r in cat_results if r["technique_correct"]) / len(cat_results),
                    "avg_confidence": sum(r["confidence"] for r in cat_results) / len(cat_results),
                    "avg_time_ms": sum(r["inference_time_ms"] for r in cat_results) / len(cat_results)
                }
        
        return {
            "total_tests": total,
            "technique_accuracy": technique_correct / total,
            "agent_accuracy": agent_correct / total,
            "avg_confidence": sum(r["confidence"] for r in self.results) / total,
            "avg_inference_time_ms": sum(r["inference_time_ms"] for r in self.results) / total,
            "by_difficulty": by_difficulty,
            "by_category": by_category
        }


if __name__ == "__main__":
    import json
    
    suite = ComprehensiveTestSuite()
    results = suite.run_all_tests()
    summary = suite.get_summary()
    
    # Save results
    with open("comprehensive_test_results.json", "w") as f:
        json.dump({
            "results": results,
            "summary": summary
        }, f, indent=2)
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total tests: {summary['total_tests']}")
    print(f"Technique accuracy: {summary['technique_accuracy']*100:.2f}%")
    print(f"Agent accuracy: {summary['agent_accuracy']*100:.2f}%")
    print(f"Average confidence: {summary['avg_confidence']*100:.2f}%")
    print(f"Average inference time: {summary['avg_inference_time_ms']:.2f}ms")
    
    print("\nBy Difficulty:")
    for diff, metrics in summary['by_difficulty'].items():
        print(f"  {diff.upper()}: {metrics['technique_accuracy']*100:.2f}% accuracy, "
              f"{metrics['avg_confidence']*100:.2f}% confidence, "
              f"{metrics['avg_time_ms']:.2f}ms")
    
    print("\nBy Category:")
    for cat, metrics in summary['by_category'].items():
        print(f"  {cat}: {metrics['technique_accuracy']*100:.2f}% accuracy, "
              f"{metrics['avg_confidence']*100:.2f}% confidence")
    
    print(f"\nResults saved to comprehensive_test_results.json")
