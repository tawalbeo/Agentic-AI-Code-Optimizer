"""Loop unrolling agent for Python code optimization."""
import re
from typing import Dict, Any
from agents.base_agent import BaseAgent


class LoopUnrollingAgent(BaseAgent):
    """Agent for applying loop unrolling optimizations."""
    
    def __init__(self):
        super().__init__("LoopUnrollingAgent")
    
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """Check if loop unrolling is applicable."""
        # Unrolling works well when:
        # 1. Has reduction or independent operations
        # 2. Low to medium dependency cycles
        # 3. Not too high register pressure (working_set_bytes < 100KB)
        # 4. Simple loop structure
        
        if features.get("loop_depth", 0) == 0:
            return False
        
        # Avoid unrolling with high dependency cycles
        if features.get("dependency_cycles", 0) > 2:
            return False
        
        # Avoid unrolling with high register pressure
        working_set = features.get("working_set_bytes", 0)
        if working_set > 100000:
            return False
        
        # Check for simple loop patterns
        loop_pattern = r'for\s*\(\s*int\s+\w+\s*=\s*\d+\s*;\s*\w+\s*<'
        if re.search(loop_pattern, code):
            return True
        
        return False
    
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Apply loop unrolling optimization."""
        self.optimization_count += 1
        
        # Determine unroll factor based on features
        unroll_factor = self._determine_unroll_factor(features)
        
        optimized = self._apply_unrolling(code, unroll_factor)
        
        return {
            "optimized_code": optimized,
            "technique": "loop_unrolling",
            "parameters": {"unroll_factor": unroll_factor},
            "confidence": 0.75
        }
    
    def _determine_unroll_factor(self, features: Dict[str, Any]) -> int:
        """Determine optimal unroll factor based on features."""
        # Conservative unrolling with high register pressure
        working_set = features.get("working_set_bytes", 0)
        if working_set > 50000:
            return 2
        
        # Limited unrolling with dependencies
        dependency_cycles = features.get("dependency_cycles", 0)
        if dependency_cycles > 0:
            return 2
        
        # More aggressive unrolling for simple cases
        if features.get("has_reduction", False):
            return 4
        
        # Default unroll factor
        return 4
    
    def _apply_unrolling(self, code: str, factor: int) -> str:
        """Apply loop unrolling transformation."""
        
        # Pattern 1: Simple reduction sum += A[i]
        pattern1 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\s*\+=\s*(\w+)\[\1\]\s*;'
        match1 = re.search(pattern1, code)
        if match1:
            idx, n, sum_var, arr = match1.groups()
            unrolled_body = "\n    ".join([f"{sum_var} += {arr}[{idx}+{i}];" for i in range(factor)])
            return f"""for(int {idx}=0; {idx}<{n}; {idx}+={factor}){{
    {unrolled_body}
}}"""
        
        # Pattern 2: Element-wise operation C[i] = A[i] * B[i]
        pattern2 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[\1\]\s*=\s*(\w+)\[\1\]\s*\*\s*(\w+)\[\1\]\s*;'
        match2 = re.search(pattern2, code)
        if match2:
            idx, n, c, a, b = match2.groups()
            unrolled_body = "\n    ".join([
                f"{c}[{idx}+{i}] = {a}[{idx}+{i}] * {b}[{idx}+{i}];" 
                for i in range(factor)
            ])
            return f"""for(int {idx}=0; {idx}<{n}; {idx}+={factor}){{
    {unrolled_body}
}}"""
        
        # Pattern 3: Simple increment A[i] += 1
        pattern3 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[\1\]\s*\+=\s*(\d+)\s*;'
        match3 = re.search(pattern3, code)
        if match3:
            idx, n, arr, val = match3.groups()
            unrolled_body = "\n    ".join([f"{arr}[{idx}+{i}] += {val};" for i in range(factor)])
            return f"""for(int {idx}=0; {idx}<{n}; {idx}+={factor}){{
    {unrolled_body}
}}"""
        
        # Pattern 4: Scalar multiply and add
        pattern4 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[\1\]\s*=\s*(\w+)\[\1\]\s*\*\s*([\w\.]+)\s*;'
        match4 = re.search(pattern4, code)
        if match4:
            idx, n, dst, src, scalar = match4.groups()
            unrolled_body = "\n    ".join([
                f"{dst}[{idx}+{i}] = {src}[{idx}+{i}] * {scalar};" 
                for i in range(factor)
            ])
            return f"""for(int {idx}=0; {idx}<{n}; {idx}+={factor}){{
    {unrolled_body}
}}"""
        
        # If no pattern matched
        return f"// Unrolling suggested (factor={factor})\n{code}"
