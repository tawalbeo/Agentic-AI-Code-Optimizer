"""Production-oriented base agent with realistic constraints."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import ast
import time


class ProductionBaseAgent(ABC):
    """Base agent with context limits and safety checks."""
    
    # Realistic constraints for 2-3B parameter models
    MAX_CONTEXT_TOKENS = 512  # ~400 words of code
    TIMEOUT_SECONDS = 3.0
    MIN_CONFIDENCE_THRESHOLD = 0.6
    
    def __init__(self, name: str):
        self.name = name
        self.optimization_count = 0
        self.skip_count = 0
        self.failure_count = 0
        self.total_inference_time_ms = 0.0
    
    def optimize_with_safety(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optimize with full safety checks and realistic constraints.
        
        Returns:
            Dict with:
                - status: 'success', 'skipped', 'failed', 'timeout'
                - optimized_code: Transformed code (or original if failed)
                - reason: Explanation of decision
                - confidence: 0-1 confidence score
                - inference_time_ms: Time taken for optimization
        """
        start_time = time.time()
        
        try:
            # Step 1: Pre-flight safety checks
            safety_check = self._pre_flight_checks(code, features)
            if not safety_check['safe']:
                self.skip_count += 1
                return {
                    'status': 'skipped',
                    'optimized_code': code,
                    'reason': safety_check['reason'],
                    'confidence': 0.0,
                    'inference_time_ms': 0.0
                }
            
            # Step 2: Extract context (limited to model capacity)
            context = self._extract_context(code, features)
            if len(context) > self.MAX_CONTEXT_TOKENS * 4:  # Rough char estimate
                context = context[:self.MAX_CONTEXT_TOKENS * 4]
            
            # Step 3: Check if agent can handle this code
            if not self.can_optimize(context, features):
                self.skip_count += 1
                return {
                    'status': 'skipped',
                    'optimized_code': code,
                    'reason': f'{self.name} not applicable to this code pattern',
                    'confidence': 0.0,
                    'inference_time_ms': (time.time() - start_time) * 1000
                }
            
            # Step 4: Run optimization with timeout
            result = self._optimize_with_timeout(context, features)
            
            # Step 5: Validate output
            if result['status'] == 'success':
                validation = self._validate_output(code, result['optimized_code'])
                if not validation['valid']:
                    self.failure_count += 1
                    return {
                        'status': 'failed',
                        'optimized_code': code,  # Rollback to original
                        'reason': f"Validation failed: {validation['reason']}",
                        'confidence': 0.0,
                        'inference_time_ms': (time.time() - start_time) * 1000
                    }
            
            inference_time = (time.time() - start_time) * 1000
            self.total_inference_time_ms += inference_time
            
            if result['status'] == 'success':
                self.optimization_count += 1
            else:
                self.failure_count += 1
            
            result['inference_time_ms'] = inference_time
            return result
            
        except TimeoutError:
            self.failure_count += 1
            return {
                'status': 'timeout',
                'optimized_code': code,
                'reason': f'{self.name} exceeded {self.TIMEOUT_SECONDS}s timeout',
                'confidence': 0.0,
                'inference_time_ms': self.TIMEOUT_SECONDS * 1000
            }
        except Exception as e:
            self.failure_count += 1
            return {
                'status': 'failed',
                'optimized_code': code,
                'reason': f'Unexpected error: {str(e)}',
                'confidence': 0.0,
                'inference_time_ms': (time.time() - start_time) * 1000
            }
    
    def _pre_flight_checks(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Run safety checks before attempting optimization."""
        
        # Check 1: Code too short (< 5 lines)
        lines = [l for l in code.split('\n') if l.strip()]
        if len(lines) < 5:
            return {
                'safe': False,
                'reason': 'Code too short (< 5 lines) for meaningful optimization'
            }
        
        # Check 2: Code too complex
        try:
            complexity = self._calculate_complexity(code)
            if complexity > 30:  # Cyclomatic complexity threshold
                return {
                    'safe': False,
                    'reason': f'Code too complex (complexity={complexity}) for 2B model'
                }
        except:
            pass  # Complexity calculation failed, continue
        
        # Check 3: Feature confidence too low
        avg_confidence = self._get_avg_feature_confidence(features)
        if avg_confidence < 0.5:
            return {
                'safe': False,
                'reason': f'Feature confidence too low ({avg_confidence:.2f})'
            }
        
        # Check 4: Syntax check
        if not self._is_valid_python(code):
            return {
                'safe': False,
                'reason': 'Invalid Python syntax in input'
            }
        
        return {'safe': True, 'reason': None}
    
    def _extract_context(self, code: str, features: Dict[str, Any]) -> str:
        """
        Extract most relevant code region for optimization.
        Limited to MAX_CONTEXT_TOKENS.
        """
        lines = code.split('\n')
        
        # Strategy: Find hottest loop/function based on features
        if features.get('loop_depth', 0) > 0:
            # Extract innermost loop region
            return self._extract_loop_region(lines, features)
        else:
            # Extract complete function if small enough
            if len(code) < self.MAX_CONTEXT_TOKENS * 4:
                return code
            else:
                # Take first N lines that fit
                return '\n'.join(lines[:50])  # Rough limit
    
    def _extract_loop_region(self, lines: list, features: Dict[str, Any]) -> str:
        """Extract loop region with surrounding context."""
        # Find lines with 'for' or 'while'
        loop_lines = []
        for i, line in enumerate(lines):
            if 'for ' in line or 'while ' in line:
                # Include 5 lines before and 15 lines after
                start = max(0, i - 5)
                end = min(len(lines), i + 15)
                loop_lines.extend(lines[start:end])
                break  # Take first loop
        
        if loop_lines:
            return '\n'.join(loop_lines)
        else:
            return '\n'.join(lines[:20])  # Fallback
    
    def _get_avg_feature_confidence(self, features: Dict[str, Any]) -> float:
        """Calculate average confidence across all features."""
        confidence_keys = [k for k in features.keys() if k.endswith('_confidence')]
        
        if not confidence_keys:
            return 0.7  # Default moderate confidence
        
        confidences = [features[k] for k in confidence_keys]
        return sum(confidences) / len(confidences)
    
    def _calculate_complexity(self, code: str) -> int:
        """Calculate cyclomatic complexity (rough estimate)."""
        try:
            tree = ast.parse(code)
            complexity = 1  # Base complexity
            
            for node in ast.walk(tree):
                # Add complexity for control flow
                if isinstance(node, (ast.If, ast.While, ast.For)):
                    complexity += 1
                elif isinstance(node, ast.ExceptHandler):
                    complexity += 1
                elif isinstance(node, ast.BoolOp):
                    complexity += len(node.values) - 1
            
            return complexity
        except:
            return 0  # Calculation failed
    
    def _is_valid_python(self, code: str) -> bool:
        """Check if code is syntactically valid Python."""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
    
    def _optimize_with_timeout(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """Run optimization with timeout protection."""
        # Note: Actual timeout implementation would use threading or signals
        # For now, just call the optimize method
        return self.optimize(code, features)
    
    def _validate_output(self, original: str, optimized: str) -> Dict[str, bool]:
        """Validate that optimized code is acceptable."""
        
        # Check 1: Syntax valid
        if not self._is_valid_python(optimized):
            return {'valid': False, 'reason': 'Invalid Python syntax in output'}
        
        # Check 2: Not too different in size
        size_ratio = len(optimized) / max(len(original), 1)
        if size_ratio > 4.0 or size_ratio < 0.3:
            return {
                'valid': False, 
                'reason': f'Size changed too much ({size_ratio:.1f}x)'
            }
        
        # Check 3: Key variable names preserved
        orig_vars = self._extract_variable_names(original)
        opt_vars = self._extract_variable_names(optimized)
        
        if orig_vars:
            overlap = len(set(orig_vars) & set(opt_vars)) / len(orig_vars)
            if overlap < 0.5:  # Lost more than half the variables
                return {
                    'valid': False,
                    'reason': 'Too many variable names changed'
                }
        
        # Check 4: No new imports (conservative)
        orig_imports = self._extract_imports(original)
        opt_imports = self._extract_imports(optimized)
        
        new_imports = set(opt_imports) - set(orig_imports)
        if new_imports:
            return {
                'valid': False,
                'reason': f'Introduced new imports: {new_imports}'
            }
        
        return {'valid': True, 'reason': None}
    
    def _extract_variable_names(self, code: str) -> set:
        """Extract variable names from code."""
        try:
            tree = ast.parse(code)
            names = set()
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    names.add(node.id)
            
            return names
        except:
            return set()
    
    def _extract_imports(self, code: str) -> set:
        """Extract import statements."""
        try:
            tree = ast.parse(code)
            imports = set()
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    imports.add(node.module)
            
            return imports
        except:
            return set()
    
    @abstractmethod
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """Determine if this agent can optimize the given code."""
        pass
    
    @abstractmethod
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply optimization transformation.
        
        Returns:
            Dict with:
                - status: 'success' or 'failed'
                - optimized_code: Transformed code
                - technique: Name of technique applied
                - confidence: 0-1 confidence score
                - explanation: Human-readable explanation
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Return agent statistics."""
        total_attempts = self.optimization_count + self.skip_count + self.failure_count
        
        return {
            "name": self.name,
            "optimizations_applied": self.optimization_count,
            "optimizations_skipped": self.skip_count,
            "optimizations_failed": self.failure_count,
            "total_attempts": total_attempts,
            "success_rate": self.optimization_count / max(total_attempts, 1),
            "avg_inference_time_ms": (self.total_inference_time_ms / 
                                     max(self.optimization_count, 1))
        }
