"""Pipeline for end-to-end code optimization."""
from typing import Dict, Any, List
from agents.reasoning_agent import ReasoningAgent
from dataset.dataset_loader import load_dataset


class OptimizationPipeline:
    """End-to-end pipeline for code optimization."""
    
    def __init__(self):
        self.reasoning_agent = ReasoningAgent()
        self.results = []
    
    def optimize_code(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optimize a single code snippet.
        
        Args:
            code: Input code string
            features: IR-style features dictionary
            
        Returns:
            Optimization results dictionary
        """
        result = self.reasoning_agent.optimize(code, features)
        self.results.append(result)
        return result
    
    def batch_optimize(self, examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Optimize multiple code examples.
        
        Args:
            examples: List of examples from dataset
            
        Returns:
            List of optimization results
        """
        results = []
        
        for example in examples:
            code = example["input_code"]
            features = example["ir_features"]
            
            result = self.optimize_code(code, features)
            result["example_id"] = example.get("id", "unknown")
            result["expected_technique"] = example.get("technique", "unknown")
            
            results.append(result)
        
        return results
    
    def evaluate_on_dataset(self, dataset_path: str = "dataset/metadata.json") -> Dict[str, Any]:
        """
        Evaluate pipeline on entire dataset.
        
        Args:
            dataset_path: Path to dataset JSON file
            
        Returns:
            Evaluation metrics dictionary
        """
        examples = load_dataset(dataset_path)
        results = self.batch_optimize(examples)
        
        # Calculate metrics
        metrics = self._calculate_metrics(results)
        
        return {
            "total_examples": len(examples),
            "results": results,
            "metrics": metrics,
            "agent_stats": self.reasoning_agent.get_statistics()
        }
    
    def _calculate_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate evaluation metrics."""
        total = len(results)
        successful = sum(1 for r in results if r["success"])
        
        # Count technique matches
        technique_matches = sum(
            1 for r in results 
            if r.get("technique") == r.get("expected_technique")
        )
        
        # Average confidence
        avg_confidence = sum(r["confidence"] for r in results) / total if total > 0 else 0
        
        # Per-technique breakdown
        technique_accuracy = {}
        for result in results:
            expected = result.get("expected_technique", "unknown")
            actual = result.get("technique", "none")
            
            if expected not in technique_accuracy:
                technique_accuracy[expected] = {"total": 0, "correct": 0}
            
            technique_accuracy[expected]["total"] += 1
            if expected == actual:
                technique_accuracy[expected]["correct"] += 1
        
        return {
            "success_rate": successful / total if total > 0 else 0,
            "technique_accuracy": technique_matches / total if total > 0 else 0,
            "average_confidence": avg_confidence,
            "per_technique_accuracy": {
                k: v["correct"] / v["total"] if v["total"] > 0 else 0
                for k, v in technique_accuracy.items()
            }
        }
    
    def compare_with_ground_truth(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare optimization with ground truth from dataset.
        
        Args:
            example: Dataset example with ground truth
            
        Returns:
            Comparison results
        """
        code = example["input_code"]
        features = example["ir_features"]
        
        result = self.optimize_code(code, features)
        
        return {
            "example_id": example.get("id", "unknown"),
            "input_code": code,
            "expected_code": example.get("optimized_code", ""),
            "generated_code": result["optimized_code"],
            "expected_technique": example.get("technique", ""),
            "generated_technique": result.get("technique", ""),
            "match": example.get("technique") == result.get("technique"),
            "confidence": result["confidence"]
        }
