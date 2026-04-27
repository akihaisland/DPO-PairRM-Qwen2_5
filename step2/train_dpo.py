"""
Step 2: DPO Fine-tuning of Qwen2.5-7B-Instruct

This script:
1. Loads the preference dataset from HuggingFace
2. Fine-tunes Qwen2.5-7B-Instruct using DPO with PEFT (LoRA)
3. Generates responses from both original and fine-tuned models
4. Compares results in a pandas DataFrame
5. Pushes the PEFT adapter to HuggingFace

Requirements:
    pip install torch transformers peft trl datasets pandas huggingface_hub
"""

import json
import argparse
import os
from pathlib import Path

# Avoid CUDA fork issues with vLLM
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOTrainer, DPOConfig

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ──────────────────────────── Config ────────────────────────────
BASE_MODEL_NAME = "/hpc2hdd/home/yliu167/models/Qwen2.5-7B-Instruct"
# DATASET_NAME = "/hpc2hdd/home/yliu167/projects/dsaa6000q/a4/dataset/train-00000-of-00001.parquet"  # Update this with your HF repo
DATASET_NAME = "Ak1ha/lima_preference_dataset_50"
NUM_EPOCHS = 1
LEARNING_RATE = 1e-4
BATCH_SIZE = 2
ADAPTER_PATH = "./dpo_adapter"
SEED = 42


def load_preference_dataset(dataset_name: str):
    """Load the preference dataset from HuggingFace Hub."""
    print(f"  Loading dataset from: {dataset_name}")
    dataset = load_dataset(dataset_name)
    return dataset["train"]


def format_dataset(example):
    """Format the dataset for DPO training."""
    return {
        "prompt": example["instruction"],
        "chosen": example["chosen"],
        "rejected": example["rejected"],
    }


def setup_model_and_tokenizer(model_name: str):
    """Setup base model and tokenizer with LoRA config."""
    print(f"  Loading base model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # Setup LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def train_with_dpo(
    model,
    tokenizer,
    dataset,
    output_dir: str,
    num_epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
):
    """Train the model using DPO."""
    print(f"\n[DPO Training]")
    print(f"  Epochs: {num_epochs}, Batch size: {batch_size}, LR: {learning_rate}")

    # training_args = TrainingArguments(
    training_args = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        seed=SEED,
        # fp16=False,
        bf16=True,
        remove_unused_columns=False,
    )

    dpo_trainer = DPOTrainer(
        model=model,
        args=training_args,
        # tokenizer=tokenizer,
        # processing_model=tokenizer,
        train_dataset=dataset,
        # max_length=1024,
        # max_prompt_length=512,
    )

    dpo_trainer.train()
    print(f"  Training complete! Adapter saved to: {output_dir}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Step 2: DPO Fine-tuning")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_NAME,
        help="HuggingFace dataset repo for preference data",
    )
    parser.add_argument(
        "--adapter_repo",
        type=str,
        # required=True,
        default="Ak1ha/qwen2_5-7b-dpo_lima50",
        help="HuggingFace repo to push adapter, e.g. 'username/qwen-dpo-adapter'",
    )
    parser.add_argument("--num_epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--adapter_path", type=str, default=ADAPTER_PATH)
    parser.add_argument("--num_test_samples", type=int, default=10,
                        help="Number of test instructions for comparison")
    args = parser.parse_args()

    # print("=" * 60)
    # print("Step 2: DPO Fine-tuning Qwen2.5-7B-Instruct")
    # print("=" * 60)

    # 1. Load preference dataset
    print(f"\n[1/5] Loading preference dataset from {args.dataset} ...")
    raw_dataset = load_preference_dataset(args.dataset)
    dataset = raw_dataset.map(format_dataset, remove_columns=raw_dataset.column_names)
    print(f"  Dataset size: {len(dataset)}")

    # Split into train and test (use last 10 for evaluation)
    train_size = len(dataset) - args.num_test_samples
    train_dataset = dataset.select(range(train_size))
    test_dataset = dataset.select(range(train_size, len(dataset)))

    test_instructions = [example["prompt"] for example in test_dataset]
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_instructions)}")

    # Save test instructions to file for inference
    test_instructions_path = Path(__file__).parent / "test_instructions.json"
    with open(test_instructions_path, "w", encoding="utf-8") as f:
        json.dump(test_instructions, f, ensure_ascii=False, indent=2)
    print(f"  Test instructions saved to: {test_instructions_path}")

    # 2. Setup model with LoRA
    print(f"\n[2/5] Setting up model with LoRA ...")
    model, tokenizer = setup_model_and_tokenizer(BASE_MODEL_NAME)

    # 3. Train with DPO
    print(f"\n[3/5] Training with DPO ...")
    model = train_with_dpo(
        model,
        tokenizer,
        train_dataset,
        args.adapter_path,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    # 4. Generate comparisons (run separately after training)
    # python infer_base.py --input_file test_instructions.json --output base_results.json
    # python infer_dpo.py --adapter_path ../dpo_adapter/checkpoint-5 --input_file test_instructions.json --output dpo_results.json

if __name__ == "__main__":
    main()
