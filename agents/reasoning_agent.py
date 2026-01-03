"""Reasoning agent that selects appropriate optimization strategy."""
from typing import Dict, Any, List, Optional
from agents.base_agent import BaseAgent, AgentRegistry
from agents.vectorization_agent import VectorizationAgent
from agents.unrolling_agent import LoopUnrollingAgent
from agents.tiling_agent import TilingAgent
from agents.dce_agent import DCEAgent
from agents.cholesky_agent import CholeskyAgent
from agents.fft_agent import FFTAgent


class ReasoningAgent:
    """Meta-agent that selects the best optimization strategy."""
    
    def __init__(self):
        self.registry = AgentRegistry()
        
        # Register all optimization agents
        self.registry.register(VectorizationAgent())
        self.registry.register(LoopUnrollingAgent())
        self.registry.register(TilingAgent())
        self.registry.register(DCEAgent())
        # Register new domain-specific agents
        self.registry.register(CholeskyAgent())
        self.registry.register(FFTAgent())
        
        self.decisions = []
    
    def select_optimization(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Select the best optimization strategy based on code features.
        
        Args:
            code: Input code string
            features: IR-style features dictionary
            
        Returns:
            Dictionary with:
                - agent_name: Name of selected agent
                - reason: Explanation for selection
                - confidence: Confidence score (0-1)
        """
        candidates = []
        
        # Score each agent
        for agent in self.registry.get_all_agents():
            if agent.can_optimize(code, features):
                score = self._score_agent(agent, features)
                candidates.append({
                    "agent": agent,
                    "score": score
                })
        
        if not candidates:
            return {
                "agent_name": None,
                "reason": "No suitable optimization found",
                "confidence": 0.0
            }
        
        # Select agent with highest score
        best = max(candidates, key=lambda x: x["score"])
        agent = best["agent"]
        
        decision = {
            "agent_name": agent.name,
            "reason": self._explain_selection(agent, features),
            "confidence": best["score"]
        }
        
        self.decisions.append(decision)
        return decision
    
    def _score_agent(self, agent: BaseAgent, features: Dict[str, Any]) -> float:
        """Score how suitable an agent is for the given features."""
        score = 0.5  # Base score
        
        if isinstance(agent, VectorizationAgent):
            # Vectorization preferred for:
            # - Stride 1 access
            # - No branches
            # - High vector width possible
            if features.get("memory_stride", 0) == 1:
                score += 0.2
            if not features.get("branch_in_loop", False):
                score += 0.15
            if features.get("vector_width_possible", 0) >= 8:
                score += 0.15
            if features.get("dependency_cycles", 0) == 0:
                score += 0.1
        
        elif isinstance(agent, TilingAgent):
            # Tiling preferred for:
            # - Nested loops (depth >= 2)
            # - Large working sets
            # - Matrix operations
            if features.get("loop_depth", 0) >= 2:
                score += 0.25
            working_set = features.get("working_set_bytes", 0)
            if working_set > 100000:
                score += 0.2
            elif working_set > 50000:
                score += 0.1
            if features.get("matrix_shape") is not None:
                score += 0.15
        
        elif isinstance(agent, LoopUnrollingAgent):
            # Unrolling preferred for:
            # - Reductions
            # - Simple loops with low register pressure
            # - Low dependency cycles
            if features.get("has_reduction", False):
                score += 0.2
            if features.get("dependency_cycles", 0) <= 1:
                score += 0.15
            working_set = features.get("working_set_bytes", 0)
            if working_set < 50000:
                score += 0.15
        
        elif isinstance(agent, DCEAgent):
            # DCE preferred for:
            # - Complex control flow (suggests unused paths)
            # - High control flow complexity
            if features.get("control_flow_complexity", 0) >= 2:
                score += 0.3
            # Lower priority vs other optimizations
            score -= 0.1
        elif isinstance(agent, CholeskyAgent):
            # Cholesky preferred for square matrix factorizations
            shape = features.get('matrix_shape')
            if isinstance(shape, (list, tuple)) and shape[0] == shape[1]:
                score += 0.35
            if features.get('working_set_bytes', 0) > 50000:
                score += 0.1

        elif isinstance(agent, FFTAgent):
            # FFT preferred for 1D transforms and power-of-two lengths
            matrix_shape = features.get('matrix_shape')
            if matrix_shape is None and features.get('loop_depth', 0) <= 1:
                score += 0.3
            # prefer when small working set and 1D sizes
            if features.get('working_set_bytes', 0) < 200000:
                score += 0.1
        
        return min(1.0, max(0.0, score))
    
    def _explain_selection(self, agent: BaseAgent, features: Dict[str, Any]) -> str:
        """Generate human-readable explanation for agent selection."""
        if isinstance(agent, VectorizationAgent):
            reasons = []
            if features.get("memory_stride", 0) == 1:
                reasons.append("contiguous memory access")
            if not features.get("branch_in_loop", False):
                reasons.append("no branches in loop")
            if features.get("vector_width_possible", 0) >= 8:
                reasons.append(f"supports {features['vector_width_possible']}-wide SIMD")
            return f"Vectorization: {', '.join(reasons)}"
        
        elif isinstance(agent, TilingAgent):
            reasons = []
            if features.get("loop_depth", 0) >= 2:
                reasons.append(f"{features['loop_depth']}-deep nested loops")
            working_set = features.get("working_set_bytes", 0)
            if working_set > 100000:
                reasons.append(f"large working set ({working_set} bytes)")
            return f"Tiling: {', '.join(reasons)}"
        
        elif isinstance(agent, LoopUnrollingAgent):
            reasons = []
            if features.get("has_reduction", False):
                reasons.append("reduction operation")
            if features.get("dependency_cycles", 0) <= 1:
                reasons.append("low dependencies")
            return f"Loop unrolling: {', '.join(reasons)}"
        
        elif isinstance(agent, DCEAgent):
            return f"Dead code elimination: control flow complexity = {features.get('control_flow_complexity', 0)}"
        
        return "Selected based on heuristics"
    
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Full optimization pipeline: select agent and apply optimization.
        
        Args:
            code: Input code string
            features: IR-style features dictionary
            
        Returns:
            Dictionary with optimization results
        """
        # Select best agent
        decision = self.select_optimization(code, features)
        
        if decision["agent_name"] is None:
            return {
                "success": False,
                "optimized_code": code,
                "agent": None,
                "reason": decision["reason"],
                "confidence": 0.0
            }
        
        # Get the agent and apply optimization
        agent = self.registry.get_agent(decision["agent_name"])
        result = agent.optimize(code, features)
        
        return {
            "success": True,
            "optimized_code": result["optimized_code"],
            "agent": decision["agent_name"],
            "technique": result["technique"],
            "parameters": result["parameters"],
            "reason": decision["reason"],
            "confidence": decision["confidence"]
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about optimization decisions."""
        agent_usage = {}
        for agent in self.registry.get_all_agents():
            agent_usage[agent.name] = agent.optimization_count
        
        return {
            "total_decisions": len(self.decisions),
            "agent_usage": agent_usage,
            "recent_decisions": self.decisions[-10:]  # Last 10 decisions
        }
