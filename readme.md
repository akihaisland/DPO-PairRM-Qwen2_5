### 26Spring - DSAA6000Q - Assignment 4
In this assignment, we will be generating a preference dataset with PairRM and fine tuning a model with DPO. This is a powerful training recipe that is behind some of the top models according to Alpaca Eval.

#### Project Overview
All the scripts required for Project Three have been uploaded to the GitHub repository (https://github.com/akihaisland/DPO-PairRM-Qwen2_5). The script paths below are relative to the GitHub repository.

#### Step1 Generate a preference dataset
Extract the Lima dataset’s instruction. Sample 50 instructions. Then, use Qwen2.5-7B-Instruct to generate 5 responses for each instruction, make sure to use the appropriate chat template for Qwen2.5-7B-Instruct.

Then, use PairRM to create a preference dataset. Push this dataset to huggingface and
paste the link here. (40 points)

- Preference dataset generation: `step1/generate_preference_dataset.py`
- Preference dataset: https://huggingface.co/datasets/Ak1ha/lima_preference_dataset_50


#### Step2: Use DPO to fine tune Qwen2.5-7B-Instruct.
Then, sample 10 instructions that were not seen in training and generate samples. Compare the completions from the original model (Qwen2.5-7B-Instruct) and your DPO fine tuned model. Display the instruction, original model completion, and DPO fine-tuned model completion as a pandas dataframe. Then, print out the dataframe to stdout. Push the PEFT adapter to huggingface and paste the link here. (60 points)

- Fine-tune model: `step2/train_dpo.py`
- Test set including 10 instructions: `step2/test_instructions.json`
- Generate samples with the original model
    - Inference script: `step2/infer_base.py`
    - Completions results: `step2/base_results.json`
- Generate samples with the fine-tuned model
    - Inference script: `step2/infer_dpo.py`
    - Completions results: `step2/dpo_results.json`
- Push the PEFT adapter to huggingface
    - Huggingface link: https://huggingface.co/Ak1ha/qwen2_5-7b-dpo_lima50

---
The base model is available at the following link: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
