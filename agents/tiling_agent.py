"""Tiling agent for cache-blocking optimizations."""
import re
from typing import Dict, Any
from agents.base_agent import BaseAgent


class TilingAgent(BaseAgent):
    """Agent for applying tiling/cache-blocking optimizations."""
    
    def __init__(self):
        super().__init__("TilingAgent")
    
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """Check if tiling is applicable."""
        # Tiling works well when:
        # 1. Loop depth >= 2 (nested loops)
        # 2. Large working set (cache-unfriendly)
        # 3. Matrix/2D array operations
        
        if features.get("loop_depth", 0) < 2:
            return False
        
        working_set = features.get("working_set_bytes", 0)
        if working_set < 8192:  # Less than 8KB, no need for tiling
            return False
        
        # Check for nested loop patterns
        nested_pattern = r'for\s*\([^)]+\)\s*for\s*\([^)]+\)'
        if re.search(nested_pattern, code):
            return True
        
        return False
    
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Apply tiling optimization."""
        self.optimization_count += 1
        
        # Determine tile size based on working set
        tile_size = self._determine_tile_size(features)
        
        optimized = self._apply_tiling(code, tile_size, features)
        
        return {
            "optimized_code": optimized,
            "technique": "tiling",
            "parameters": {"tile_size": tile_size},
            "confidence": 0.80
        }
    
    def _determine_tile_size(self, features: Dict[str, Any]) -> int:
        """Determine optimal tile size based on features."""
        working_set = features.get("working_set_bytes", 0)
        
        # Large working set needs smaller tiles
        if working_set > 1000000:  # > 1MB
            return 8
        elif working_set > 500000:  # > 500KB
            return 16
        elif working_set > 100000:  # > 100KB
            return 32
        else:
            return 64
    
    def _apply_tiling(self, code: str, tile_size: int, features: Dict[str, Any]) -> str:
        """Apply tiling transformation."""
        
        # Pattern 1: Simple 2D matrix addition C[i][j] = A[i][j] + B[i][j]
        pattern1 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\3\s*<\s*(\w+)\s*;\s*\3\+\+\s*\)\s*(\w+)\[\1\]\[\3\]\s*=\s*(\w+)\[\1\]\[\3\]\s*\+\s*(\w+)\[\1\]\[\3\]\s*;'
        match1 = re.search(pattern1, code)
        if match1:
            i, n, j, m, c, a, b = match1.groups()
            return f"""for(int ii=0; ii<{n}; ii+={tile_size}){{
    for(int jj=0; jj<{m}; jj+={tile_size}){{
        for(int {i}=ii; {i}<ii+{tile_size} && {i}<{n}; {i}++){{
            for(int {j}=jj; {j}<jj+{tile_size} && {j}<{m}; {j}++){{
                {c}[{i}][{j}] = {a}[{i}][{j}] + {b}[{i}][{j}];
            }}
        }}
    }}
}}"""
        
        # Pattern 2: Matrix multiplication-like pattern
        pattern2 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\3\s*<\s*(\w+)\s*;\s*\3\+\+\s*\)\s*(\w+)\[\1\]\[\3\]\s*\+=\s*(\w+)\[\1\]\[(\w+)\]\s*\*\s*(\w+)\[\7\]\[\3\]\s*;'
        match2 = re.search(pattern2, code)
        if match2:
            i, n, j, m, c, a, k, b = match2.groups()
            return f"""for(int ii=0; ii<{n}; ii+={tile_size}){{
    for(int jj=0; jj<{m}; jj+={tile_size}){{
        for(int kk=0; kk<{n}; kk+={tile_size}){{
            for(int {i}=ii; {i}<ii+{tile_size} && {i}<{n}; {i}++){{
                for(int {j}=jj; {j}<jj+{tile_size} && {j}<{m}; {j}++){{
                    float tmp = {c}[{i}][{j}];
                    for(int {k}=kk; {k}<kk+{tile_size} && {k}<{n}; {k}++){{
                        tmp += {a}[{i}][{k}] * {b}[{k}][{j}];
                    }}
                    {c}[{i}][{j}] = tmp;
                }}
            }}
        }}
    }}
}}"""
        
        # Pattern 3: Generic 2D loop with array access
        pattern3 = r'for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(\w+)\s*;\s*\1\+\+\s*\)\s*for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\3\s*<\s*(\w+)\s*;\s*\3\+\+\s*\)\s*(\w+)\[\1\]\[\3\]'
        match3 = re.search(pattern3, code)
        if match3:
            i, n, j, m, arr = match3.groups()
            # Extract the body (everything after the loop header)
            body_start = match3.end()
            body = code[body_start:].split(';')[0] + ';'
            return f"""for(int ii=0; ii<{n}; ii+={tile_size}){{
    for(int jj=0; jj<{m}; jj+={tile_size}){{
        for(int {i}=ii; {i}<ii+{tile_size} && {i}<{n}; {i}++){{
            for(int {j}=jj; {j}<jj+{tile_size} && {j}<{m}; {j}++){{
                {body}
            }}
        }}
    }}
}}"""
        
        # If no pattern matched
        return f"// Tiling suggested (tile_size={tile_size})\n{code}"
