"""
Step 1: Generate a preference dataset using LIMA instructions, Qwen2.5-7B-Instruct, and PairRM.

Requirements:
    pip install torch transformers vllm datasets huggingface_hub pandas numpy
"""

import json
import random
import argparse
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import llm_blender
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ──────────────────────────── Config ────────────────────────────
LIMA_PATH = Path(__file__).parent.parent / "dataset" / "LIMA" / "train.jsonl"
MODEL_NAME = "/hpc2hdd/home/yliu167/models/Qwen2.5-7B-Instruct"
NUM_INSTRUCTIONS = 50
NUM_RESPONSES = 5
SEED = 42


def load_lima_instructions(path: Path) -> list[str]:
    """Load all instructions (first turn) from LIMA train.jsonl."""
    instructions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            instructions.append(data["conversations"][0])
    return instructions


def sample_instructions(instructions: list[str], n: int, seed: int) -> list[str]:
    """Randomly sample n instructions."""
    random.seed(seed)
    return random.sample(instructions, n)


def build_prompts(instructions: list[str], tokenizer: AutoTokenizer) -> list[str]:
    """Build chat-template-formatted prompts for each instruction."""
    prompts = []
    for inst in instructions:
        messages = [{"role": "user", "content": inst}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
    return prompts


def generate_responses(
    prompts: list[str],
    num_responses: int,
    model_name: str,
    tp_size: int = 1,
) -> list[list[str]]:
    """Generate `num_responses` completions per prompt with vLLM."""
    llm = LLM(model=model_name, tensor_parallel_size=tp_size, trust_remote_code=True)
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=2048,
        n=num_responses,
    )

    outputs = llm.generate(prompts, sampling_params)

    all_responses: list[list[str]] = []
    for output in outputs:
        responses = [o.text.strip() for o in output.outputs]
        all_responses.append(responses)
    return all_responses


def rank_with_pairrm(
    instructions: list[str],
    all_responses: list[list[str]],
) -> list[dict]:
    """
    Use PairRM to rank responses and build a preference dataset.

    Returns a list of dicts with keys:
        instruction, chosen, rejected
    where chosen/rejected are the best/worst responses.
    """
    blender = llm_blender.Blender()
    # blender.loadranker("llm-blender/PairRM")
    blender.loadranker("/hpc2hdd/home/yliu167/models/PairRM")

    preference_data = []
    for inst, responses in zip(instructions, all_responses):
        ranks = blender.rank(
            [inst],
            [responses],
        )
        rank_order = ranks[0]  # shape: (num_responses,), 1-indexed ranks

        best_idx = int(rank_order.argmin())
        worst_idx = int(rank_order.argmax())

        preference_data.append(
            {
                "instruction": inst,
                "chosen": responses[best_idx],
                "rejected": responses[worst_idx],
            }
        )

    return preference_data


def push_to_hub(preference_data: list[dict], repo_id: str):
    """Push the preference dataset to HuggingFace Hub."""
    from datasets import Dataset

    ds = Dataset.from_list(preference_data)
    ds.push_to_hub(repo_id, private=False)
    print(f"Dataset pushed to https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Step 1: Build preference dataset")
    parser.add_argument(
        "--hf_repo",
        type=str,
        required=True,
        help="HuggingFace dataset repo id, e.g. 'username/my-preference-dataset'",
    )
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallel size for vLLM")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save_local", type=str, default="preference_dataset.json",
                        help="Also save a local JSON copy")
    args = parser.parse_args()

    print("=" * 60)
    print("Step 1: Generate Preference Dataset")
    print("=" * 60)

    # 1. Load and sample instructions
    print(f"\n[1/4] Loading LIMA instructions from {LIMA_PATH} ...")
    all_instructions = load_lima_instructions(LIMA_PATH)
    print(f"  Total instructions: {len(all_instructions)}")

    sampled = sample_instructions(all_instructions, NUM_INSTRUCTIONS, args.seed)
    print(f"  Sampled {len(sampled)} instructions")

    # 2. Build prompts with Qwen2.5 chat template
    print(f"\n[2/4] Building prompts with {MODEL_NAME} chat template ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    prompts = build_prompts(sampled, tokenizer)
    print(f"  Example prompt (first 200 chars):\n  {prompts[0][:200]}")

    # 3. Generate responses
    print(f"\n[3/4] Generating {NUM_RESPONSES} responses per instruction with vLLM ...")
    all_responses = generate_responses(prompts, NUM_RESPONSES, MODEL_NAME, args.tp_size)
    print(f"  Generated responses for {len(all_responses)} instructions")

    # 4. Rank with PairRM and build preference dataset
    print(f"\n[4/4] Ranking responses with PairRM ...")
    preference_data = rank_with_pairrm(sampled, all_responses)
    print(f"  Preference pairs created: {len(preference_data)}")

    # Save locally
    local_path = Path(__file__).parent / args.save_local
    with open(local_path, "w", encoding="utf-8") as f:
        json.dump(preference_data, f, indent=2, ensure_ascii=False)
    print(f"\n  Local copy saved to {local_path}")

    # Change to step1 directory for relative paths
    import os
    os.chdir(Path(__file__).parent)

    # Push to HuggingFace
    print(f"\n  Pushing to HuggingFace: {args.hf_repo} ...")
    push_to_hub(preference_data, args.hf_repo)

    print("\n" + "=" * 60)
    print("Step 1 complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
