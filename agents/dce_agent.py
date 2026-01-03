"""Dead code elimination agent."""
import re
from typing import Dict, Any, Set
from agents.base_agent import BaseAgent


class DCEAgent(BaseAgent):
    """Agent for dead code elimination."""
    
    def __init__(self):
        super().__init__("DCEAgent")
    
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """Check if dead code elimination is applicable."""
        # DCE is applicable when:
        # 1. Code has variable assignments
        # 2. Control flow complexity suggests unused paths
        
        if features.get("control_flow_complexity", 0) == 0:
            # Still check for simple unused variables
            if re.search(r'int\s+\w+\s*=', code):
                return True
            return False
        
        return True
    
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Apply dead code elimination."""
        self.optimization_count += 1
        
        optimized = self._eliminate_dead_code(code)
        
        # Calculate how much was removed
        lines_before = len(code.strip().split('\n'))
        lines_after = len(optimized.strip().split('\n'))
        
        return {
            "optimized_code": optimized,
            "technique": "dce",
            "parameters": {"lines_removed": lines_before - lines_after},
            "confidence": 0.70
        }
    
    def _eliminate_dead_code(self, code: str) -> str:
        """Eliminate dead code."""
        
        # Step 1: Find all variable assignments and usages
        assignments = {}  # var_name -> list of line numbers where assigned
        usages = {}  # var_name -> list of line numbers where used
        returns = []  # list of returned variables
        
        lines = code.split('\n')
        
        # Parse code to build usage maps
        for line_num, line in enumerate(lines):
            # Check for assignments
            assign_match = re.match(r'\s*(?:int|float|double)\s+(\w+)\s*=', line)
            if assign_match:
                var_name = assign_match.group(1)
                if var_name not in assignments:
                    assignments[var_name] = []
                assignments[var_name].append(line_num)
            
            # Check for reassignments
            reassign_match = re.match(r'\s*(\w+)\s*=', line)
            if reassign_match and not assign_match:
                var_name = reassign_match.group(1)
                if var_name not in assignments:
                    assignments[var_name] = []
                assignments[var_name].append(line_num)
            
            # Check for return statements
            return_match = re.search(r'return\s+(\w+)', line)
            if return_match:
                returns.append(return_match.group(1))
            
            # Check for variable usages (in expressions, not assignments)
            # Look for variables on RHS of expressions
            for var in assignments.keys():
                # Match variable usage in expressions, not in its own assignment
                if re.search(rf'\b{var}\b', line):
                    # Skip if this is the line where the variable is assigned
                    if assign_match and assign_match.group(1) == var:
                        continue
                    if var not in usages:
                        usages[var] = []
                    usages[var].append(line_num)
        
        # Step 2: Identify dead variables (assigned but never used)
        dead_vars = set()
        for var in assignments:
            # Variable is dead if not in usages and not returned
            if var not in usages and var not in returns:
                dead_vars.add(var)
        
        # Step 3: Remove dead variable assignments
        optimized_lines = []
        for line_num, line in enumerate(lines):
            should_keep = True
            
            # Check if this line assigns a dead variable
            for dead_var in dead_vars:
                if re.match(rf'\s*(?:int|float|double)?\s*{dead_var}\s*=', line):
                    should_keep = False
                    break
            
            if should_keep:
                optimized_lines.append(line)
        
        # Step 4: Remove loops with no side effects
        optimized_code = '\n'.join(optimized_lines)
        optimized_code = self._remove_dead_loops(optimized_code, returns)
        
        # Step 5: Remove unreachable code (after return, if(false) blocks)
        optimized_code = self._remove_unreachable_code(optimized_code)
        
        return optimized_code
    
    def _remove_dead_loops(self, code: str, returns: list) -> str:
        """Remove loops that have no observable side effects."""
        # Pattern: loop that doesn't affect return value
        # Look for loops where no variables used in the loop affect returned variables
        
        # Simple heuristic: if a loop computes values but doesn't affect any returned variable
        pattern = r'for\s*\([^)]+\)\s*\{[^}]*\}'
        
        def check_loop_dead(match):
            loop_text = match.group(0)
            # If loop doesn't reference any returned variables, it might be dead
            for ret_var in returns:
                if re.search(rf'\b{ret_var}\b', loop_text):
                    return loop_text  # Keep loop
            # Check if loop has output (writes to arrays that might be returned)
            if re.search(r'\w+\[[^\]]+\]\s*=', loop_text):
                return loop_text  # Keep loop (array write)
            return "// Dead loop removed"
        
        return re.sub(pattern, check_loop_dead, code)
    
    def _remove_unreachable_code(self, code: str) -> str:
        """Remove unreachable code."""
        # Remove if(false) blocks
        code = re.sub(r'if\s*\(\s*false\s*\)\s*\{[^}]*\}', '', code)
        code = re.sub(r'if\s*\(\s*false\s*\)[^;\n]+;', '', code)
        
        # Remove code after return in same block (simple cases)
        lines = code.split('\n')
        optimized_lines = []
        skip_until_brace = False
        
        for line in lines:
            if skip_until_brace:
                if '}' in line:
                    skip_until_brace = False
                    optimized_lines.append(line)
                continue
            
            optimized_lines.append(line)
            if re.search(r'return\s+', line) and '{' not in line:
                skip_until_brace = True
        
        return '\n'.join(optimized_lines)
