"""Production-grade evaluation metrics beyond simple speedup."""
import ast
import time
import random
from typing import Dict, Any, List, Tuple, Callable
import sys
from io import StringIO


class ProductionEvaluator:
    """Comprehensive evaluation for production readiness."""
    
    def __init__(self):
        self.evaluation_history = []
    
    def evaluate_comprehensive(self, original: str, optimized: str,
                              execution_times: Dict[str, float] = None) -> Dict[str, Any]:
        """
        Full production evaluation across multiple dimensions.
        
        Args:
            original: Original code string
            optimized: Optimized code string  
            execution_times: Optional dict with 'baseline', 'optimized', 'optimization_overhead'
            
        Returns:
            Comprehensive metrics dictionary
        """
        metrics = {}
        
        # 1. Performance Metrics
        if execution_times:
            metrics['performance'] = self._evaluate_performance(execution_times)
        
        # 2. Correctness Metrics
        metrics['correctness'] = self._evaluate_correctness(original, optimized)
        
        # 3. Maintainability Metrics
        metrics['maintainability'] = self._evaluate_maintainability(original, optimized)
        
        # 4. Stability Metrics
        metrics['stability'] = self._evaluate_stability(original, optimized)
        
        # 5. Production Readiness Score
        metrics['production_ready_score'] = self._calculate_production_score(metrics)
        
        # 6. Overall recommendation
        metrics['recommendation'] = self._generate_recommendation(metrics)
        
        self.evaluation_history.append(metrics)
        return metrics
    
    def _evaluate_performance(self, execution_times: Dict[str, float]) -> Dict[str, Any]:
        """Evaluate performance improvements."""
        baseline = execution_times.get('baseline', 1.0)
        optimized = execution_times.get('optimized', 1.0)
        overhead = execution_times.get('optimization_overhead', 0.0)
        
        speedup = baseline / max(optimized, 0.0001)
        net_speedup = baseline / max(optimized + overhead, 0.0001)
        
        # Calculate break-even point (how many runs to amortize overhead)
        if speedup > 1.0:
            time_saved_per_run = baseline - optimized
            break_even_runs = overhead / max(time_saved_per_run, 0.0001)
        else:
            break_even_runs = float('inf')
        
        return {
            'speedup': round(speedup, 3),
            'net_speedup': round(net_speedup, 3),
            'time_saved_ms': round((baseline - optimized) * 1000, 2),
            'optimization_overhead_ms': round(overhead * 1000, 2),
            'break_even_runs': int(break_even_runs) if break_even_runs != float('inf') else None,
            'worthwhile': speedup > 1.15 or (speedup > 1.05 and break_even_runs < 100)
        }
    
    def _evaluate_correctness(self, original: str, optimized: str) -> Dict[str, Any]:
        """Evaluate correctness and semantic equivalence."""
        
        # Check 1: Syntax validity
        syntax_valid = self._check_syntax(optimized)
        
        # Check 2: Semantic equivalence (randomized testing)
        equivalence_score = 0.0
        test_results = []
        
        try:
            equivalence_score, test_results = self._test_semantic_equivalence(
                original, optimized, num_tests=50
            )
        except Exception as e:
            equivalence_score = 0.0
            test_results = [f"Testing failed: {str(e)}"]
        
        # Check 3: Type hints preserved
        types_preserved = self._check_type_hints(original, optimized)
        
        return {
            'syntax_valid': syntax_valid,
            'semantic_equivalence_score': round(equivalence_score, 3),
            'test_pass_rate': f"{equivalence_score*100:.1f}%",
            'type_hints_preserved': types_preserved,
            'correctness_level': self._classify_correctness(syntax_valid, equivalence_score)
        }
    
    def _evaluate_maintainability(self, original: str, optimized: str) -> Dict[str, Any]:
        """Evaluate code maintainability."""
        
        # Complexity
        orig_complexity = self._calculate_complexity(original)
        opt_complexity = self._calculate_complexity(optimized)
        complexity_change = (opt_complexity - orig_complexity) / max(orig_complexity, 1)
        
        # Line count
        orig_lines = len([l for l in original.split('\n') if l.strip()])
        opt_lines = len([l for l in optimized.split('\n') if l.strip()])
        
        # Readability (simple heuristics)
        orig_readability = self._estimate_readability(original)
        opt_readability = self._estimate_readability(optimized)
        
        # Comment preservation
        orig_comments = self._count_comments(original)
        opt_comments = self._count_comments(optimized)
        comments_preserved = opt_comments / max(orig_comments, 1) if orig_comments > 0 else 1.0
        
        return {
            'complexity_original': orig_complexity,
            'complexity_optimized': opt_complexity,
            'complexity_change_pct': round(complexity_change * 100, 1),
            'line_count_change': opt_lines - orig_lines,
            'readability_score': round(opt_readability, 2),
            'readability_change': round(opt_readability - orig_readability, 2),
            'comments_preserved_pct': round(comments_preserved * 100, 1),
            'maintainable': (complexity_change < 0.5 and 
                           opt_readability >= orig_readability * 0.8)
        }
    
    def _evaluate_stability(self, original: str, optimized: str) -> Dict[str, Any]:
        """Evaluate API stability and safety."""
        
        # Check 1: API changes
        orig_functions = self._extract_function_signatures(original)
        opt_functions = self._extract_function_signatures(optimized)
        
        api_changed = orig_functions != opt_functions
        
        # Check 2: New dependencies
        orig_imports = self._extract_imports(original)
        opt_imports = self._extract_imports(optimized)
        
        new_imports = opt_imports - orig_imports
        removed_imports = orig_imports - opt_imports
        
        # Check 3: Variable scope changes
        orig_vars = self._extract_variable_names(original)
        opt_vars = self._extract_variable_names(optimized)
        
        var_overlap = len(orig_vars & opt_vars) / max(len(orig_vars), 1)
        
        return {
            'api_changed': api_changed,
            'new_dependencies': list(new_imports),
            'removed_dependencies': list(removed_imports),
            'variable_preservation': round(var_overlap, 3),
            'stable': not api_changed and len(new_imports) == 0 and var_overlap > 0.7
        }
    
    def _calculate_production_score(self, metrics: Dict[str, Any]) -> float:
        """
        Calculate 0-100 production readiness score.
        
        Scoring criteria:
        - Correctness: 40 points (mandatory baseline)
        - Performance: 30 points
        - Maintainability: 20 points
        - Stability: 10 points
        """
        score = 0.0
        
        # Correctness (40 points) - CRITICAL
        correctness = metrics.get('correctness', {})
        if not correctness.get('syntax_valid', False):
            return 0.0  # Syntax error = automatic fail
        
        equiv_score = correctness.get('semantic_equivalence_score', 0.0)
        if equiv_score < 0.8:
            return 0.0  # Less than 80% equivalence = automatic fail
        
        # Award correctness points
        score += 30  # Base for syntax valid
        score += 10 * equiv_score  # Up to 10 points for equivalence
        
        # Performance (30 points)
        perf = metrics.get('performance', {})
        if perf:
            speedup = perf.get('speedup', 1.0)
            if speedup >= 1.5:
                score += 30  # Excellent speedup
            elif speedup >= 1.2:
                score += 20  # Good speedup
            elif speedup >= 1.05:
                score += 10  # Modest speedup
            else:
                score -= 10  # Penalty for slowdown
            
            # Bonus if worthwhile
            if perf.get('worthwhile', False):
                score += 5
        
        # Maintainability (20 points)
        maint = metrics.get('maintainability', {})
        if maint:
            if maint.get('maintainable', False):
                score += 20
            else:
                complexity_change = maint.get('complexity_change_pct', 0)
                if complexity_change < 30:
                    score += 15  # Acceptable complexity increase
                elif complexity_change < 50:
                    score += 10
                else:
                    score -= 10  # Too complex
        
        # Stability (10 points)
        stab = metrics.get('stability', {})
        if stab:
            if stab.get('stable', False):
                score += 10
            else:
                if not stab.get('api_changed', True):
                    score += 5
                if len(stab.get('new_dependencies', [])) == 0:
                    score += 3
        
        return max(0.0, min(100.0, score))
    
    def _generate_recommendation(self, metrics: Dict[str, Any]) -> Dict[str, str]:
        """Generate actionable recommendation."""
        score = metrics.get('production_ready_score', 0)
        
        if score >= 80:
            return {
                'action': 'DEPLOY',
                'confidence': 'HIGH',
                'reason': 'All criteria met. Safe to deploy to production.'
            }
        elif score >= 60:
            return {
                'action': 'REVIEW',
                'confidence': 'MEDIUM',
                'reason': 'Optimization looks good but requires manual review before deployment.'
            }
        elif score >= 40:
            return {
                'action': 'REVISE',
                'confidence': 'LOW',
                'reason': 'Optimization has issues. Needs revision before consideration.'
            }
        else:
            return {
                'action': 'REJECT',
                'confidence': 'HIGH',
                'reason': 'Optimization fails critical criteria. Do not deploy.'
            }
    
    # Helper methods
    
    def _check_syntax(self, code: str) -> bool:
        """Check Python syntax validity."""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
    
    def _test_semantic_equivalence(self, original: str, optimized: str, 
                                   num_tests: int = 50) -> Tuple[float, List[str]]:
        """
        Test semantic equivalence with random inputs.
        
        Returns:
            Tuple of (pass_rate, test_results)
        """
        # Extract function name from code
        orig_func = self._extract_main_function(original)
        opt_func = self._extract_main_function(optimized)
        
        if not orig_func or not opt_func:
            return (0.0, ["Could not extract function for testing"])
        
        passed = 0
        results = []
        
        # Compile functions
        try:
            orig_code = compile(original, '<original>', 'exec')
            opt_code = compile(optimized, '<optimized>', 'exec')
        except:
            return (0.0, ["Compilation failed"])
        
        orig_ns = {}
        opt_ns = {}
        
        try:
            exec(orig_code, orig_ns)
            exec(opt_code, opt_ns)
        except:
            return (0.0, ["Execution failed"])
        
        # Run tests with random inputs
        for i in range(num_tests):
            test_input = self._generate_test_input(i)
            
            try:
                # Execute both versions
                orig_result = orig_ns[orig_func](test_input)
                opt_result = opt_ns[opt_func](test_input)
                
                # Compare results
                if self._results_match(orig_result, opt_result):
                    passed += 1
                    results.append(f"Test {i}: PASS")
                else:
                    results.append(f"Test {i}: FAIL (output mismatch)")
            except Exception as e:
                results.append(f"Test {i}: ERROR ({str(e)})")
        
        return (passed / num_tests, results)
    
    def _extract_main_function(self, code: str) -> str:
        """Extract main function name from code."""
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    return node.name
        except:
            pass
        return None
    
    def _generate_test_input(self, seed: int):
        """Generate random test input."""
        random.seed(seed)
        # Simple: return list of random numbers
        return [random.random() for _ in range(10)]
    
    def _results_match(self, result1, result2, tolerance=1e-6) -> bool:
        """Compare two results for equivalence."""
        if type(result1) != type(result2):
            return False
        
        if isinstance(result1, (int, float)):
            return abs(result1 - result2) < tolerance
        elif isinstance(result1, (list, tuple)):
            if len(result1) != len(result2):
                return False
            return all(self._results_match(r1, r2) for r1, r2 in zip(result1, result2))
        else:
            return result1 == result2
    
    def _calculate_complexity(self, code: str) -> int:
        """Calculate cyclomatic complexity."""
        try:
            tree = ast.parse(code)
            complexity = 1
            
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.While, ast.For, ast.ExceptHandler)):
                    complexity += 1
                elif isinstance(node, ast.BoolOp):
                    complexity += len(node.values) - 1
            
            return complexity
        except:
            return 0
    
    def _estimate_readability(self, code: str) -> float:
        """
        Estimate code readability (0-1 scale).
        
        Simple heuristics:
        - Shorter lines are better
        - Moderate complexity is better
        - Comments improve readability
        """
        lines = code.split('\n')
        non_empty = [l for l in lines if l.strip()]
        
        if not non_empty:
            return 0.0
        
        # Average line length (shorter is better up to a point)
        avg_len = sum(len(l) for l in non_empty) / len(non_empty)
        len_score = 1.0 - min(avg_len / 100, 1.0)  # Penalize > 100 char lines
        
        # Complexity (lower is better)
        complexity = self._calculate_complexity(code)
        complexity_score = 1.0 / (1.0 + complexity / 10)
        
        # Comments (more is better)
        comment_ratio = self._count_comments(code) / max(len(non_empty), 1)
        comment_score = min(comment_ratio * 2, 1.0)
        
        # Weighted average
        readability = 0.4 * len_score + 0.4 * complexity_score + 0.2 * comment_score
        return readability
    
    def _count_comments(self, code: str) -> int:
        """Count comment lines."""
        lines = code.split('\n')
        return sum(1 for l in lines if l.strip().startswith('#'))
    
    def _check_type_hints(self, original: str, optimized: str) -> bool:
        """Check if type hints are preserved."""
        orig_hints = self._has_type_hints(original)
        opt_hints = self._has_type_hints(optimized)
        
        if orig_hints:
            return opt_hints  # Must preserve if original had them
        else:
            return True  # OK if original didn't have them
    
    def _has_type_hints(self, code: str) -> bool:
        """Check if code has type hints."""
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    if node.returns is not None:
                        return True
                    if any(arg.annotation is not None for arg in node.args.args):
                        return True
        except:
            pass
        return False
    
    def _extract_function_signatures(self, code: str) -> set:
        """Extract function signatures."""
        signatures = set()
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    args = [arg.arg for arg in node.args.args]
                    sig = f"{node.name}({','.join(args)})"
                    signatures.add(sig)
        except:
            pass
        return signatures
    
    def _extract_imports(self, code: str) -> set:
        """Extract import statements."""
        imports = set()
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.add(node.module)
        except:
            pass
        return imports
    
    def _extract_variable_names(self, code: str) -> set:
        """Extract variable names."""
        names = set()
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    names.add(node.id)
        except:
            pass
        return names
    
    def _classify_correctness(self, syntax_valid: bool, equiv_score: float) -> str:
        """Classify correctness level."""
        if not syntax_valid:
            return "INVALID"
        elif equiv_score >= 0.95:
            return "EXCELLENT"
        elif equiv_score >= 0.90:
            return "GOOD"
        elif equiv_score >= 0.80:
            return "ACCEPTABLE"
        elif equiv_score >= 0.50:
            return "POOR"
        else:
            return "FAILED"


def print_evaluation_report(metrics: Dict[str, Any]):
    """Print formatted evaluation report."""
    print("\n" + "="*80)
    print("PRODUCTION EVALUATION REPORT")
    print("="*80)
    
    # Performance
    if 'performance' in metrics:
        perf = metrics['performance']
        print("\n📊 PERFORMANCE")
        print(f"  Speedup:                {perf.get('speedup', 'N/A')}x")
        print(f"  Net Speedup:            {perf.get('net_speedup', 'N/A')}x")
        print(f"  Time Saved:             {perf.get('time_saved_ms', 'N/A')} ms")
        print(f"  Optimization Overhead:  {perf.get('optimization_overhead_ms', 'N/A')} ms")
        if perf.get('break_even_runs'):
            print(f"  Break-even Point:       {perf['break_even_runs']} runs")
        print(f"  Worthwhile:             {'✓ YES' if perf.get('worthwhile') else '✗ NO'}")
    
    # Correctness
    if 'correctness' in metrics:
        corr = metrics['correctness']
        print("\n✅ CORRECTNESS")
        print(f"  Syntax Valid:           {'✓ YES' if corr.get('syntax_valid') else '✗ NO'}")
        print(f"  Semantic Equivalence:   {corr.get('test_pass_rate', 'N/A')}")
        print(f"  Type Hints Preserved:   {'✓ YES' if corr.get('type_hints_preserved') else '✗ NO'}")
        print(f"  Correctness Level:      {corr.get('correctness_level', 'N/A')}")
    
    # Maintainability
    if 'maintainability' in metrics:
        maint = metrics['maintainability']
        print("\n🛠️  MAINTAINABILITY")
        print(f"  Complexity (Original):  {maint.get('complexity_original', 'N/A')}")
        print(f"  Complexity (Optimized): {maint.get('complexity_optimized', 'N/A')}")
        print(f"  Complexity Change:      {maint.get('complexity_change_pct', 'N/A')}%")
        print(f"  Line Count Change:      {maint.get('line_count_change', 'N/A')}")
        print(f"  Readability Score:      {maint.get('readability_score', 'N/A')}")
        print(f"  Maintainable:           {'✓ YES' if maint.get('maintainable') else '✗ NO'}")
    
    # Stability
    if 'stability' in metrics:
        stab = metrics['stability']
        print("\n🔒 STABILITY")
        print(f"  API Changed:            {'✗ YES' if stab.get('api_changed') else '✓ NO'}")
        print(f"  New Dependencies:       {len(stab.get('new_dependencies', []))}")
        print(f"  Variable Preservation:  {stab.get('variable_preservation', 'N/A')}")
        print(f"  Stable:                 {'✓ YES' if stab.get('stable') else '✗ NO'}")
    
    # Production Readiness
    score = metrics.get('production_ready_score', 0)
    print("\n🎯 PRODUCTION READINESS")
    print(f"  Score:                  {score:.1f}/100")
    
    # Bar visualization
    bar_length = int(score / 2)  # Scale to 50 chars
    bar = "█" * bar_length + "░" * (50 - bar_length)
    print(f"  [{bar}]")
    
    # Recommendation
    if 'recommendation' in metrics:
        rec = metrics['recommendation']
        print(f"\n📋 RECOMMENDATION")
        print(f"  Action:                 {rec.get('action', 'N/A')}")
        print(f"  Confidence:             {rec.get('confidence', 'N/A')}")
        print(f"  Reason:                 {rec.get('reason', 'N/A')}")
    
    print("\n" + "="*80)
