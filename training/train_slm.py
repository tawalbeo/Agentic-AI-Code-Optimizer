"""Train small language model for code optimization using LoRA."""
import os
import json
import torch
from typing import Optional
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import load_dataset


class OptimizationSLMTrainer:
    """Trainer for code optimization SLM."""
    
    def __init__(self, 
                 model_name: str = "microsoft/phi-2",
                 output_dir: str = "models/optimization_slm",
                 use_qlora: bool = False):
        """
        Initialize trainer.
        
        Args:
            model_name: Base model to fine-tune
            output_dir: Directory to save trained model
            use_qlora: Whether to use QLoRA (4-bit quantization)
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.use_qlora = use_qlora
        
        os.makedirs(output_dir, exist_ok=True)
    
    def prepare_model(self):
        """Load and prepare model with LoRA."""
        print(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with optional quantization
        if self.use_qlora:
            from transformers import BitsAndBytesConfig
            
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True
            )
            self.model = prepare_model_for_kbit_training(self.model)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16
            )
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=16,  # LoRA rank
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def load_data(self, data_dir: str = "training/hf_dataset"):
        """Load training data."""
        print(f"Loading data from: {data_dir}")
        
        # Load dataset
        dataset = load_dataset(
            "json",
            data_files={
                "train": os.path.join(data_dir, "train.jsonl"),
                "validation": os.path.join(data_dir, "validation.jsonl")
            }
        )
        
        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=1024,
                padding="max_length"
            )
        
        self.train_dataset = dataset["train"].map(
            tokenize_function,
            batched=True,
            remove_columns=dataset["train"].column_names
        )
        
        self.eval_dataset = dataset["validation"].map(
            tokenize_function,
            batched=True,
            remove_columns=dataset["validation"].column_names
        )
        
        print(f"Train examples: {len(self.train_dataset)}")
        print(f"Validation examples: {len(self.eval_dataset)}")
    
    def train(self, 
              num_epochs: int = 3,
              batch_size: int = 4,
              learning_rate: float = 2e-4,
              gradient_accumulation_steps: int = 4):
        """Train the model."""
        print("Starting training...")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            fp16=True,
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=50,
            save_steps=100,
            save_total_limit=3,
            load_best_model_at_end=True,
            report_to="none",
            warmup_steps=100,
            lr_scheduler_type="cosine"
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator
        )
        
        # Train
        trainer.train()
        
        # Save final model
        trainer.save_model(os.path.join(self.output_dir, "final"))
        self.tokenizer.save_pretrained(os.path.join(self.output_dir, "final"))
        
        print(f"Training complete! Model saved to {self.output_dir}")
    
    def evaluate(self):
        """Evaluate the model."""
        print("Evaluating model...")
        
        trainer = Trainer(
            model=self.model,
            eval_dataset=self.eval_dataset,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False
            )
        )
        
        metrics = trainer.evaluate()
        print(f"Evaluation metrics: {metrics}")
        return metrics


def train_optimization_model(
    model_name: str = "microsoft/phi-2",
    data_dir: str = "training/hf_dataset",
    output_dir: str = "models/optimization_slm",
    use_qlora: bool = False,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4
):
    """
    Complete training pipeline.
    
    Args:
        model_name: Base model to fine-tune (e.g., "microsoft/phi-2", "Qwen/Qwen-1.5B")
        data_dir: Directory with training data
        output_dir: Directory to save trained model
        use_qlora: Whether to use QLoRA (4-bit quantization)
        num_epochs: Number of training epochs
        batch_size: Batch size per device
        learning_rate: Learning rate
    """
    # Initialize trainer
    trainer = OptimizationSLMTrainer(
        model_name=model_name,
        output_dir=output_dir,
        use_qlora=use_qlora
    )
    
    # Prepare model
    trainer.prepare_model()
    
    # Load data
    trainer.load_data(data_dir)
    
    # Train
    trainer.train(
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate
    )
    
    # Evaluate
    trainer.evaluate()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train code optimization SLM")
    parser.add_argument("--model", type=str, default="microsoft/phi-2",
                       help="Base model to fine-tune")
    parser.add_argument("--data-dir", type=str, default="training/hf_dataset",
                       help="Directory with training data")
    parser.add_argument("--output-dir", type=str, default="models/optimization_slm",
                       help="Directory to save trained model")
    parser.add_argument("--qlora", action="store_true",
                       help="Use QLoRA (4-bit quantization)")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Batch size per device")
    parser.add_argument("--lr", type=float, default=2e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    train_optimization_model(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_qlora=args.qlora,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
