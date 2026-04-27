"""
Upload LoRA adapter to HuggingFace Hub.

Usage:
    python upload_adapter.py --adapter_path ./dpo_adapter --repo_id Ak1ha/qwen2_5-7b-dpo_lima50
    python upload_adapter.py --adapter_path ./dpo_adapter/checkpoint-5 --repo_id your-username/your-repo
"""

import argparse
import os

from peft import PeftModel
from transformers import AutoModelForCausalLM

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

BASE_MODEL_NAME = "/hpc2hdd/home/yliu167/models/Qwen2.5-7B-Instruct"


def upload_adapter(adapter_path: str, repo_id: str):
    """Upload the PEFT adapter to HuggingFace Hub."""
    print(f"[Uploading LoRA Adapter to HuggingFace]")
    print(f"  Adapter path: {adapter_path}")
    print(f"  Repo ID: {repo_id}")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True,
        device_map="cpu",
        torch_dtype="auto",
    )
    
    # Load adapter
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Push only the adapter to Hub (not the full model)
    peft_model.push_to_hub(repo_id)
    
    print(f"\nAdapter pushed to: https://huggingface.co/{repo_id}")
    print("\nTo use this adapter later:")
    print(f"  from peft import PeftModel, AutoModelForCausalLM")
    print(f"  base_model = AutoModelForCausalLM.from_pretrained('{BASE_MODEL_NAME}')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{repo_id}')")


def main():
    parser = argparse.ArgumentParser(description="Upload LoRA adapter to HuggingFace")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="./dpo_adapter",
        help="Path to the LoRA adapter directory",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default="Ak1ha/qwen2_5-7b-dpo_lima50",
        help="HuggingFace repo ID, e.g. 'username/adapter-name'",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=BASE_MODEL_NAME,
        help="Path to the base model",
    )
    
    args = parser.parse_args()
    
    # Update global variable if custom base model provided
    global BASE_MODEL_NAME
    BASE_MODEL_NAME = args.base_model
    
    upload_adapter(args.adapter_path, args.repo_id)


if __name__ == "__main__":
    main()
