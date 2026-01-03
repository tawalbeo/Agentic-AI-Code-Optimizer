"""
AI-Assisted Code Optimization System

This is a master-level project that trains small language models (SLMs) 
to optimize code using specialized optimization agents.
"""
import argparse
import json
import sys
from pathlib import Path

from agents.reasoning_agent import ReasoningAgent
from pipeline.optimization_pipeline import OptimizationPipeline
from dataset.dataset_loader import load_dataset


def demo_single_optimization():
    """Demonstrate single code optimization."""
    print("=" * 70)
    print("Single Code Optimization Demo")
    print("=" * 70)
    
    # Example code
    code = "for(int i=0;i<n;i++) C[i]=A[i]+B[i];"
    features = {
        "loop_depth": 1,
        "has_reduction": False,
        "memory_stride": 1,
        "control_flow_complexity": 0,
        "branch_in_loop": False,
        "dependency_cycles": 0,
        "vector_width_possible": 8,
        "working_set_bytes": 8192
    }
    
    print(f"\nInput Code:")
    print(f"  {code}")
    print(f"\nCode Features:")
    for key, value in features.items():
        print(f"  {key}: {value}")
    
    # Create reasoning agent
    reasoning_agent = ReasoningAgent()
    
    # Optimize
    result = reasoning_agent.optimize(code, features)
    
    print(f"\n{'=' * 70}")
    print("Optimization Result")
    print("=" * 70)
    print(f"Success: {result['success']}")
    print(f"Selected Agent: {result['agent']}")
    print(f"Technique: {result['technique']}")
    print(f"Reason: {result['reason']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"\nOptimized Code:")
    print(result['optimized_code'])
    print()


def demo_dataset_evaluation():
    """Demonstrate evaluation on full dataset."""
    print("=" * 70)
    print("Dataset Evaluation Demo")
    print("=" * 70)
    
    pipeline = OptimizationPipeline()
    
    print("\nEvaluating on dataset...")
    evaluation = pipeline.evaluate_on_dataset("dataset/metadata.json")
    
    print(f"\nResults:")
    print(f"  Total examples: {evaluation['total_examples']}")
    print(f"  Success rate: {evaluation['metrics']['success_rate']:.2%}")
    print(f"  Technique accuracy: {evaluation['metrics']['technique_accuracy']:.2%}")
    print(f"  Average confidence: {evaluation['metrics']['average_confidence']:.2f}")
    
    print(f"\nPer-technique accuracy:")
    for technique, accuracy in evaluation['metrics']['per_technique_accuracy'].items():
        print(f"  {technique:20s}: {accuracy:.2%}")
    
    print(f"\nAgent usage statistics:")
    for agent, count in evaluation['agent_stats']['agent_usage'].items():
        print(f"  {agent:25s}: {count:3d} optimizations")
    
    # Save detailed results
    output_file = "evaluation_results.json"
    with open(output_file, 'w') as f:
        json.dump(evaluation, f, indent=2)
    print(f"\nDetailed results saved to {output_file}")


def demo_interactive():
    """Interactive optimization mode."""
    print("=" * 70)
    print("Interactive Optimization Mode")
    print("=" * 70)
    print("\nEnter code and features to optimize.")
    print("Type 'quit' to exit.\n")
    
    reasoning_agent = ReasoningAgent()
    
    while True:
        # Get code input
        print("\nEnter code (single line):")
        code = input("> ")
        
        if code.lower() == 'quit':
            break
        
        # Get features
        print("\nEnter features (JSON format):")
        print("Example: {\"loop_depth\": 1, \"memory_stride\": 1, \"vector_width_possible\": 8}")
        features_str = input("> ")
        
        if features_str.lower() == 'quit':
            break
        
        try:
            features = json.loads(features_str)
        except json.JSONDecodeError:
            print("Invalid JSON format. Using default features.")
            features = {
                "loop_depth": 1,
                "memory_stride": 1,
                "vector_width_possible": 4
            }
        
        # Optimize
        result = reasoning_agent.optimize(code, features)
        
        print(f"\n{'=' * 70}")
        print(f"Agent: {result['agent']}")
        print(f"Technique: {result['technique']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nOptimized Code:")
        print(result['optimized_code'])
        print("=" * 70)


def demo_sample_examples():
    """Show optimization of sample examples from dataset."""
    print("=" * 70)
    print("Sample Examples from Dataset")
    print("=" * 70)
    
    examples = load_dataset("dataset/metadata.json")
    
    # Select diverse examples
    sample_ids = ["vec_easy_001", "un_easy_001", "tile_easy_001", "dce_easy_001"]
    
    pipeline = OptimizationPipeline()
    
    for example_id in sample_ids:
        example = next((e for e in examples if e["id"] == example_id), None)
        if not example:
            continue
        
        print(f"\n{'=' * 70}")
        print(f"Example: {example_id} ({example['difficulty']}/{example['category']})")
        print("=" * 70)
        
        print(f"\nInput Code:")
        print(f"  {example['input_code']}")
        
        print(f"\nExpected Technique: {example['technique']}")
        
        # Optimize
        result = pipeline.optimize_code(example['input_code'], example['ir_features'])
        
        print(f"\nGenerated Technique: {result['technique']}")
        print(f"Match: {'✓' if result['technique'] == example['technique'] else '✗'}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nGenerated Optimization:")
        print(result['optimized_code'])


def prepare_training():
    """Prepare training data."""
    print("=" * 70)
    print("Preparing Training Data")
    print("=" * 70)
    
    from training.prepare_training_data import prepare_training_data, create_huggingface_dataset
    
    print("\nConverting dataset to instruction format...")
    stats = prepare_training_data()
    
    print(f"\nDataset statistics:")
    print(f"  Total examples: {stats['total_examples']}")
    print(f"  Train examples: {stats['train_examples']}")
    print(f"  Validation examples: {stats['val_examples']}")
    
    print("\nConverting to HuggingFace format...")
    create_huggingface_dataset()
    
    print("\n✓ Training data prepared!")
    print("  Files created:")
    print("    - training/instruction_data.json")
    print("    - training/hf_dataset/train.jsonl")
    print("    - training/hf_dataset/validation.jsonl")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI-Assisted Code Optimization System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py demo              # Run single optimization demo
  python main.py evaluate          # Evaluate on full dataset
  python main.py interactive       # Interactive mode
  python main.py samples           # Show sample optimizations
  python main.py prepare-training  # Prepare training data
  python main.py all               # Run all demos
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["demo", "evaluate", "interactive", "samples", "prepare-training", "all"],
        help="Operation mode"
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("AI-ASSISTED CODE OPTIMIZATION SYSTEM")
    print("Master-Level Project: SLM-based Compiler Optimization")
    print("=" * 70 + "\n")
    
    try:
        if args.mode == "demo":
            demo_single_optimization()
        
        elif args.mode == "evaluate":
            demo_dataset_evaluation()
        
        elif args.mode == "interactive":
            demo_interactive()
        
        elif args.mode == "samples":
            demo_sample_examples()
        
        elif args.mode == "prepare-training":
            prepare_training()
        
        elif args.mode == "all":
            demo_single_optimization()
            print("\n" + "=" * 70 + "\n")
            demo_sample_examples()
            print("\n" + "=" * 70 + "\n")
            demo_dataset_evaluation()
            print("\n" + "=" * 70 + "\n")
            prepare_training()
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
