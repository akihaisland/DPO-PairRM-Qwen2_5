"""
Inference script for base Qwen2.5-7B-Instruct model using vLLM.

Usage:
    python infer_base.py --instructions "What is AI?" "Explain machine learning"
    python infer_base.py --input_file instructions.txt --output results.csv
"""

import argparse
import json
import os
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

BASE_MODEL_NAME = "/hpc2hdd/home/yliu167/models/Qwen2.5-7B-Instruct"


def generate_with_vllm(
    model_name: str,
    instructions: list[str],
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 512,
) -> list[str]:
    """Generate responses using vLLM."""
    print(f"Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # Build prompts with chat template
    prompts = []
    for inst in instructions:
        messages = [{"role": "user", "content": inst}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
    
    # Initialize vLLM
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        trust_remote_code=True,
    )
    
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    
    print(f"Generating {len(prompts)} responses...")
    outputs = llm.generate(prompts, sampling_params)
    responses = [o.outputs[0].text.strip() for o in outputs]
    
    return responses


def main():
    parser = argparse.ArgumentParser(description="Base model inference with vLLM")
    parser.add_argument(
        "--model",
        type=str,
        default=BASE_MODEL_NAME,
        help="Path or name of the base model",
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
        default="base_model_results.json",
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
    responses = generate_with_vllm(
        args.model,
        instructions,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    
    # Save results as JSON
    results = [{"instruction": inst, "response": resp} for inst, resp in zip(instructions, responses)]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    # python infer_base.py --input_file test_instructions.json --output base_results.json
    main()
