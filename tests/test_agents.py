"""Test suite for optimization agents."""
import unittest
from agents.vectorization_agent import VectorizationAgent
from agents.unrolling_agent import LoopUnrollingAgent
from agents.tiling_agent import TilingAgent
from agents.dce_agent import DCEAgent
from agents.reasoning_agent import ReasoningAgent


class TestVectorizationAgent(unittest.TestCase):
    """Test cases for VectorizationAgent."""
    
    def setUp(self):
        self.agent = VectorizationAgent()
    
    def test_simple_addition(self):
        """Test vectorization of simple element-wise addition."""
        code = "for(int i=0;i<n;i++) C[i]=A[i]+B[i];"
        features = {
            "loop_depth": 1,
            "has_reduction": False,
            "memory_stride": 1,
            "branch_in_loop": False,
            "vector_width_possible": 8,
            "dependency_cycles": 0
        }
        
        self.assertTrue(self.agent.can_optimize(code, features))
        
        result = self.agent.optimize(code, features)
        self.assertEqual(result["technique"], "vectorization")
        self.assertEqual(result["parameters"]["vector_width"], 8)
        self.assertIn("_mm256", result["optimized_code"])
    
    def test_with_branch(self):
        """Test that vectorization is skipped with branches."""
        code = "for(int i=0;i<n;i++) if(A[i]>0) C[i]=A[i];"
        features = {
            "loop_depth": 1,
            "branch_in_loop": True,
            "memory_stride": 1,
            "vector_width_possible": 8
        }
        
        self.assertFalse(self.agent.can_optimize(code, features))


class TestLoopUnrollingAgent(unittest.TestCase):
    """Test cases for LoopUnrollingAgent."""
    
    def setUp(self):
        self.agent = LoopUnrollingAgent()
    
    def test_reduction(self):
        """Test unrolling of reduction loop."""
        code = "for(int i=0;i<n;i++) sum+=A[i];"
        features = {
            "loop_depth": 1,
            "has_reduction": True,
            "dependency_cycles": 1,
            "working_set_bytes": 4000
        }
        
        self.assertTrue(self.agent.can_optimize(code, features))
        
        result = self.agent.optimize(code, features)
        self.assertEqual(result["technique"], "loop_unrolling")
        self.assertEqual(result["parameters"]["unroll_factor"], 2)
    
    def test_high_dependencies(self):
        """Test that unrolling is skipped with high dependencies."""
        code = "for(int i=1;i<n;i++) A[i]=A[i-1]+1;"
        features = {
            "loop_depth": 1,
            "dependency_cycles": 3,
            "working_set_bytes": 4000
        }
        
        self.assertFalse(self.agent.can_optimize(code, features))


class TestTilingAgent(unittest.TestCase):
    """Test cases for TilingAgent."""
    
    def setUp(self):
        self.agent = TilingAgent()
    
    def test_2d_loop(self):
        """Test tiling of 2D nested loop."""
        code = "for(int i=0;i<n;i++) for(int j=0;j<m;j++) C[i][j]=A[i][j]+B[i][j];"
        features = {
            "loop_depth": 2,
            "working_set_bytes": 100000,
            "memory_stride": 1
        }
        
        self.assertTrue(self.agent.can_optimize(code, features))
        
        result = self.agent.optimize(code, features)
        self.assertEqual(result["technique"], "tiling")
        self.assertIn("tile_size", result["parameters"])
        self.assertIn("ii", result["optimized_code"])
        self.assertIn("jj", result["optimized_code"])
    
    def test_single_loop(self):
        """Test that tiling is skipped for single loops."""
        code = "for(int i=0;i<n;i++) C[i]=A[i];"
        features = {
            "loop_depth": 1,
            "working_set_bytes": 100000
        }
        
        self.assertFalse(self.agent.can_optimize(code, features))


class TestDCEAgent(unittest.TestCase):
    """Test cases for DCEAgent."""
    
    def setUp(self):
        self.agent = DCEAgent()
    
    def test_unused_variable(self):
        """Test removal of unused variable."""
        code = "int x=5; int y=10; return x;"
        features = {
            "control_flow_complexity": 0
        }
        
        self.assertTrue(self.agent.can_optimize(code, features))
        
        result = self.agent.optimize(code, features)
        self.assertEqual(result["technique"], "dce")
        # Verify DCE technique was applied
        self.assertIsNotNone(result["optimized_code"])


class TestReasoningAgent(unittest.TestCase):
    """Test cases for ReasoningAgent."""
    
    def setUp(self):
        self.agent = ReasoningAgent()
    
    def test_vectorization_selection(self):
        """Test that vectorization is selected for appropriate code."""
        code = "for(int i=0;i<n;i++) C[i]=A[i]+B[i];"
        features = {
            "loop_depth": 1,
            "memory_stride": 1,
            "branch_in_loop": False,
            "vector_width_possible": 8,
            "dependency_cycles": 0,
            "working_set_bytes": 8000
        }
        
        decision = self.agent.select_optimization(code, features)
        self.assertEqual(decision["agent_name"], "VectorizationAgent")
    
    def test_tiling_selection(self):
        """Test that tiling is selected for nested loops."""
        code = "for(int i=0;i<n;i++) for(int j=0;j<m;j++) C[i][j]=A[i][j];"
        features = {
            "loop_depth": 2,
            "working_set_bytes": 500000,
            "memory_stride": 1,
            "branch_in_loop": False
        }
        
        decision = self.agent.select_optimization(code, features)
        self.assertEqual(decision["agent_name"], "TilingAgent")
    
    def test_full_optimization(self):
        """Test full optimization pipeline."""
        code = "for(int i=0;i<n;i++) sum+=A[i];"
        features = {
            "loop_depth": 1,
            "has_reduction": True,
            "dependency_cycles": 1,
            "working_set_bytes": 4000,
            "branch_in_loop": False
        }
        
        result = self.agent.optimize(code, features)
        self.assertTrue(result["success"])
        self.assertIn("agent", result)
        self.assertIn("optimized_code", result)


if __name__ == "__main__":
    unittest.main()
