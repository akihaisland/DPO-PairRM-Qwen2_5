"""
Inference script for DPO fine-tuned model (LoRA adapter merged).

Usage:
    python infer_dpo.py --adapter_path ./dpo_adapter/checkpoint-5 --instructions "What is AI?"
    python infer_dpo.py --adapter_path ./dpo_adapter --input_file instructions.txt
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

BASE_MODEL_NAME = "/hpc2hdd/home/yliu167/models/Qwen2.5-7B-Instruct"


def generate_with_dpo(
    base_model_name: str,
    adapter_path: str,
    instructions: list[str],
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
) -> list[str]:
    """Generate responses using DPO fine-tuned model."""
    print(f"Loading base model: {base_model_name}")
    print(f"Loading adapter from: {adapter_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    
    # Load and merge LoRA adapter
    dpo_model = PeftModel.from_pretrained(base_model, adapter_path)
    dpo_model = dpo_model.merge_and_unload()
    dpo_model.eval()
    
    responses = []
    for i, inst in enumerate(instructions):
        print(f"  Generating response {i+1}/{len(instructions)}...")
        
        # Build prompt with chat template
        messages = [{"role": "user", "content": inst}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Tokenize and move to GPU
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = dpo_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        # Decode only the generated part
        input_len = inputs["input_ids"].shape[1]
        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
        responses.append(response)
    
    # Clean up GPU memory
    del dpo_model, base_model
    torch.cuda.empty_cache()
    
    return responses


def main():
    parser = argparse.ArgumentParser(description="DPO fine-tuned model inference")
    parser.add_argument(
        "--base_model",
        type=str,
        default=BASE_MODEL_NAME,
        help="Path or name of the base model",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="./dpo_adapter/checkpoint-5",
        help="Path to the LoRA adapter (or checkpoint directory)",
    )
    parser.add_argument(
        "--instructions",
        nargs="+",
        help="One or more instructions to generate responses for",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        help="Path to a JSON file with a list of instructions",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dpo_model_results.json",
        help="Output JSON file path",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=512)
    
    args = parser.parse_args()
    
    # Collect instructions
    instructions = []
    if args.instructions:
        instructions.extend(args.instructions)
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            instructions.extend(json.load(f))
    
    if not instructions:
        print("No instructions provided. Use --instructions or --input_file")
        return
    
    # Generate responses
    responses = generate_with_dpo(
        args.base_model,
        args.adapter_path,
        instructions,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_tokens,
    )
    
    # Save results as JSON
    results = [{"instruction": inst, "response": resp} for inst, resp in zip(instructions, responses)]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    # python infer_dpo.py --adapter_path ../dpo_adapter/checkpoint-5 --input_file test_instructions.json --output dpo_results.json
    main()
