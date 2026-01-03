"""Vectorization agent for NumPy/SIMD optimization patterns."""
import re
from typing import Dict, Any
from agents.base_agent import BaseAgent


class VectorizationAgent(BaseAgent):
    """Agent for applying vectorization optimizations."""
    
    def __init__(self):
        super().__init__("VectorizationAgent")
    
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """Check if vectorization is applicable."""
        # Vectorization is good when:
        # 1. Memory stride is 1 (contiguous access)
        # 2. No branches in loop
        # 3. Vector width > 1
        # 4. Loop depth is 1 or simple nested loops
        
        if features.get("branch_in_loop", False):
            return False
        
        if features.get("memory_stride", 0) > 2:
            return False
        
        if features.get("vector_width_possible", 0) <= 1:
            return False
        
        if features.get("dependency_cycles", 0) > 1:
            return False
        
        # Check for simple loop patterns
        loop_pattern = r'for\s*\(\s*int\s+\w+\s*=\s*\d+\s*;\s*\w+\s*<'
        if re.search(loop_pattern, code):
            return True
        
        return False
    
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Apply vectorization optimization."""
        self.optimization_count += 1
        
        vector_width = features.get("vector_width_possible", 8)
        
        # Determine vector width based on architecture
        if vector_width >= 8:
            intrinsic_type = "__m256"
            load_func = "_mm256_loadu_ps"
            store_func = "_mm256_storeu_ps"
            actual_width = 8
        elif vector_width >= 4:
            intrinsic_type = "__m128"
            load_func = "_mm_loadu_ps"
            store_func = "_mm_storeu_ps"
            actual_width = 4
        else:
            # Fallback to no vectorization
            return {
                "optimized_code": code,
                "technique": "vectorization",
                "parameters": {"vector_width": 1},
                "confidence": 0.3
            }
        
        optimized = self._apply_vectorization_pattern(
            code, intrinsic_type, load_func, store_func, actual_width
        )
        
        return {
            "optimized_code": optimized,
            "technique": "vectorization",
            "parameters": {"vector_width": actual_width},
            "confidence": 0.85
        }
    
    def _apply_vectorization_pattern(self, code: str, vec_type: str, 
                                     load_fn: str, store_fn: str, 
                                     width: int) -> str:
        """Apply vectorization transformation patterns."""
        
        # Pattern 1: Simple element-wise addition C[i] = A[i] + B[i]
        pattern1 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[(\1)\]\s*=\s*(\w+)\[\1\]\s*\+\s*(\w+)\[\1\]\s*;'
        match1 = re.search(pattern1, code)
        if match1:
            idx, n, c, _, a, b = match1.groups()
            vectorized = f"""for(int {idx}=0; {idx}<{n}; {idx}+={width}){{
    {vec_type} va = {load_fn}(&{a}[{idx}]);
    {vec_type} vb = {load_fn}(&{b}[{idx}]);
    {vec_type} vc = _mm{'256' if width==8 else ''}_add_ps(va, vb);
    {store_fn}(&{c}[{idx}], vc);
}}"""
            return vectorized
        
        # Pattern 2: Scalar multiplication C[i] = A[i] * scalar
        pattern2 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[\1\]\s*=\s*(\w+)\[\1\]\s*\*\s*([\d\.f]+)\s*;'
        match2 = re.search(pattern2, code)
        if match2:
            idx, n, c, a, scalar = match2.groups()
            set_func = f"_mm{'256' if width==8 else ''}_set1_ps"
            mul_func = f"_mm{'256' if width==8 else ''}_mul_ps"
            vectorized = f"""for(int {idx}=0; {idx}<{n}; {idx}+={width}){{
    {vec_type} va = {load_fn}(&{a}[{idx}]);
    {vec_type} vc = {mul_func}(va, {set_func}({scalar}));
    {store_fn}(&{c}[{idx}], vc);
}}"""
            return vectorized
        
        # Pattern 3: FMA-style C[i] = A[i]*B[i] + D[i]
        pattern3 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*(\w+)\[\1\]\s*=\s*(\w+)\[\1\]\s*\*\s*(\w+)\[\1\]\s*\+\s*(\w+)\[\1\]\s*;'
        match3 = re.search(pattern3, code)
        if match3:
            idx, n, c, a, b, d = match3.groups()
            mul_func = f"_mm{'256' if width==8 else ''}_mul_ps"
            add_func = f"_mm{'256' if width==8 else ''}_add_ps"
            vectorized = f"""for(int {idx}=0; {idx}<{n}; {idx}+={width}){{
    {vec_type} va = {load_fn}(&{a}[{idx}]);
    {vec_type} vb = {load_fn}(&{b}[{idx}]);
    {vec_type} vd = {load_fn}(&{d}[{idx}]);
    {vec_type} temp = {mul_func}(va, vb);
    {vec_type} vc = {add_func}(temp, vd);
    {store_fn}(&{c}[{idx}], vc);
}}"""
            return vectorized
        
        # If no pattern matched, return optimized comment
        return f"// Vectorization suggested (width={width})\n{code}"
