"""Prepare training data for SLM fine-tuning."""
import json
from typing import List, Dict, Any
from dataset.dataset_loader import load_dataset


def create_instruction_format(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert dataset example to instruction-tuning format.
    
    Args:
        example: Example from dataset
        
    Returns:
        Instruction-formatted example
    """
    # Extract key information
    input_code = example["input_code"]
    optimized_code = example["optimized_code"]
    technique = example["technique"]
    reasoning = example["reasoning_label"]
    features = example["ir_features"]
    parameters = example.get("parameters", {})
    
    # Build feature description
    feature_desc = []
    if features.get("loop_depth", 0) > 0:
        feature_desc.append(f"loop depth: {features['loop_depth']}")
    if features.get("has_reduction"):
        feature_desc.append("has reduction")
    if features.get("memory_stride") is not None:
        feature_desc.append(f"memory stride: {features['memory_stride']}")
    if features.get("branch_in_loop"):
        feature_desc.append("has branches in loop")
    if features.get("vector_width_possible", 0) > 1:
        feature_desc.append(f"vectorizable (width: {features['vector_width_possible']})")
    if features.get("working_set_bytes"):
        ws = features["working_set_bytes"]
        if ws > 100000:
            feature_desc.append(f"large working set ({ws} bytes)")
    
    features_str = ", ".join(feature_desc) if feature_desc else "simple code"
    
    # Create instruction prompt
    instruction = f"""Optimize the following code for performance.

Code:
{input_code}

Code features: {features_str}

Provide the optimized code and explain which optimization technique to use."""
    
    # Create response with reasoning
    response = f"""Optimization technique: {technique}

Reasoning: {reasoning}

Parameters: {json.dumps(parameters)}

Optimized code:
{optimized_code}"""
    
    return {
        "instruction": instruction,
        "response": response,
        "metadata": {
            "id": example.get("id", ""),
            "difficulty": example.get("difficulty", ""),
            "category": example.get("category", "")
        }
    }


def prepare_training_data(dataset_path: str = "dataset/metadata.json",
                         output_path: str = "training/instruction_data.json",
                         train_split: float = 0.8) -> Dict[str, Any]:
    """
    Prepare instruction-tuned training data from dataset.
    
    Args:
        dataset_path: Path to input dataset
        output_path: Path to save instruction-formatted data
        train_split: Fraction of data to use for training
        
    Returns:
        Statistics about prepared data
    """
    # Load dataset
    examples = load_dataset(dataset_path)
    
    # Convert to instruction format
    instruction_examples = []
    for example in examples:
        inst_example = create_instruction_format(example)
        instruction_examples.append(inst_example)
    
    # Split into train/validation
    split_idx = int(len(instruction_examples) * train_split)
    train_data = instruction_examples[:split_idx]
    val_data = instruction_examples[split_idx:]
    
    # Save training data
    output = {
        "train": train_data,
        "validation": val_data,
        "metadata": {
            "total_examples": len(examples),
            "train_examples": len(train_data),
            "val_examples": len(val_data),
            "train_split": train_split
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"Saved {len(train_data)} training examples and {len(val_data)} validation examples to {output_path}")
    
    return output["metadata"]


def create_huggingface_dataset(instruction_data_path: str = "training/instruction_data.json",
                               output_dir: str = "training/hf_dataset"):
    """
    Convert instruction data to HuggingFace dataset format.
    
    Args:
        instruction_data_path: Path to instruction-formatted data
        output_dir: Directory to save HuggingFace dataset
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load instruction data
    with open(instruction_data_path, 'r') as f:
        data = json.load(f)
    
    # Convert to HuggingFace format (JSONL)
    for split in ["train", "validation"]:
        output_file = os.path.join(output_dir, f"{split}.jsonl")
        
        with open(output_file, 'w') as f:
            for example in data[split]:
                # Format for instruction-tuning
                hf_example = {
                    "text": f"<|system|>\nYou are an expert compiler optimization assistant.\n<|user|>\n{example['instruction']}\n<|assistant|>\n{example['response']}"
                }
                f.write(json.dumps(hf_example) + '\n')
        
        print(f"Saved {split} split to {output_file}")


if __name__ == "__main__":
    # Prepare instruction data
    stats = prepare_training_data()
    print(f"\nDataset statistics:")
    print(f"  Total examples: {stats['total_examples']}")
    print(f"  Train: {stats['train_examples']}")
    print(f"  Validation: {stats['val_examples']}")
    
    # Convert to HuggingFace format
    print("\nConverting to HuggingFace format...")
    create_huggingface_dataset()
    print("Done!")
