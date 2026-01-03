"""Base agent class for code optimization."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseAgent(ABC):
    """Abstract base class for optimization agents."""
    
    def __init__(self, name: str):
        self.name = name
        self.optimization_count = 0
    
    @abstractmethod
    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        """
        Determine if this agent can optimize the given code.
        
        Args:
            code: Input code string
            features: IR-style features dictionary
            
        Returns:
            True if optimization is applicable
        """
        pass
    
    @abstractmethod
    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply optimization to the code.
        
        Args:
            code: Input code string
            features: IR-style features dictionary
            
        Returns:
            Dictionary with keys:
                - optimized_code: The transformed code
                - technique: Name of technique applied
                - parameters: Optimization parameters used
                - confidence: Confidence score (0-1)
        """
        pass
    
    def get_stats(self) -> Dict[str, int]:
        """Return statistics for this agent."""
        return {
            "name": self.name,
            "optimizations_applied": self.optimization_count
        }


class AgentRegistry:
    """Registry for managing optimization agents."""
    
    def __init__(self):
        self.agents = []
    
    def register(self, agent: BaseAgent):
        """Register an agent."""
        self.agents.append(agent)
    
    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """Get agent by name."""
        for agent in self.agents:
            if agent.name == name:
                return agent
        return None
    
    def get_all_agents(self):
        """Get all registered agents."""
        return self.agents
