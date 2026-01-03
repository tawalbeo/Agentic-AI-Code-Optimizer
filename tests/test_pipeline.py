"""Test suite for optimization pipeline."""
import unittest
from pipeline.optimization_pipeline import OptimizationPipeline


class TestOptimizationPipeline(unittest.TestCase):
    """Test cases for OptimizationPipeline."""
    
    def setUp(self):
        self.pipeline = OptimizationPipeline()
    
    def test_single_optimization(self):
        """Test optimization of single code snippet."""
        code = "for(int i=0;i<n;i++) C[i]=A[i]+B[i];"
        features = {
            "loop_depth": 1,
            "memory_stride": 1,
            "branch_in_loop": False,
            "vector_width_possible": 8,
            "dependency_cycles": 0,
            "working_set_bytes": 8000
        }
        
        result = self.pipeline.optimize_code(code, features)
        
        self.assertTrue(result["success"])
        self.assertIn("agent", result)
        self.assertIn("optimized_code", result)
        self.assertIn("confidence", result)
    
    def test_batch_optimization(self):
        """Test batch optimization."""
        examples = [
            {
                "id": "test_001",
                "input_code": "for(int i=0;i<n;i++) C[i]=A[i]+B[i];",
                "technique": "vectorization",
                "ir_features": {
                    "loop_depth": 1,
                    "memory_stride": 1,
                    "branch_in_loop": False,
                    "vector_width_possible": 8,
                    "dependency_cycles": 0,
                    "working_set_bytes": 8000
                }
            },
            {
                "id": "test_002",
                "input_code": "for(int i=0;i<n;i++) sum+=A[i];",
                "technique": "loop_unrolling",
                "ir_features": {
                    "loop_depth": 1,
                    "has_reduction": True,
                    "dependency_cycles": 1,
                    "working_set_bytes": 4000
                }
            }
        ]
        
        results = self.pipeline.batch_optimize(examples)
        
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertTrue(result["success"])
            self.assertIn("example_id", result)
    
    def test_metrics_calculation(self):
        """Test metrics calculation."""
        results = [
            {
                "success": True,
                "technique": "vectorization",
                "expected_technique": "vectorization",
                "confidence": 0.9
            },
            {
                "success": True,
                "technique": "loop_unrolling",
                "expected_technique": "tiling",
                "confidence": 0.7
            }
        ]
        
        metrics = self.pipeline._calculate_metrics(results)
        
        self.assertEqual(metrics["success_rate"], 1.0)
        self.assertEqual(metrics["technique_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["average_confidence"], 0.8)


if __name__ == "__main__":
    unittest.main()
