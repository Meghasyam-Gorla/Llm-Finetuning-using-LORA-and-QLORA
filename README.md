# Fine-Tuning LLaMA-2-7B with QLoRA

Parameter-efficient fine-tuning of **Llama-2-7B-chat** into an instruction-following chat assistant, using **QLoRA** for memory-efficient training on a single GPU.

## Overview

This project fine-tunes Meta's Llama-2-7B-chat model on the **Guanaco** instruction dataset using **QLoRA** (Quantized Low-Rank Adaptation) — a technique that loads the base model in 4-bit precision and trains only small, lightweight adapter layers instead of updating all 7 billion parameters. This makes it possible to fine-tune a 7B-parameter model on limited GPU memory (e.g., a single T4 GPU on Google Colab).

## What This Project Does

1. **Loads** `NousResearch/Llama-2-7b-chat-hf` in 4-bit precision using the NF4 quantization type via `BitsAndBytesConfig`.
2. **Fine-tunes** the model with QLoRA (LoRA rank = 64, alpha = 16, dropout = 0.1) using Hugging Face's `SFTTrainer` (from the TRL library).
3. **Trains** on the `mlabonne/guanaco-llama2-1k` dataset — instruction/response pairs formatted with the Llama 2 chat template (`[INST] ... [/INST]`).
4. **Monitors** training loss via TensorBoard.
5. **Runs inference** with the fine-tuned model to validate behavior on sample prompts.
6. **Merges** the trained LoRA adapters back into the base model weights (in FP16) to produce a standalone fine-tuned model.
7. **Pushes** the final model and tokenizer to the Hugging Face Hub for public access.

## Tech Stack

- **Python**
- **PyTorch**
- **Hugging Face Transformers** — model & tokenizer loading
- **PEFT** — LoRA configuration and adapter management
- **TRL** — `SFTTrainer` for supervised fine-tuning
- **bitsandbytes** — 4-bit quantization (QLoRA)
- **TensorBoard** — training monitoring
- **Hugging Face Hub** — model hosting/deployment

## Dataset

[`mlabonne/guanaco-llama2-1k`](https://huggingface.co/datasets/mlabonne/guanaco-llama2-1k) — a 1,000-sample instruction dataset reformatted to follow the Llama 2 chat prompt template, derived from the original [OpenAssistant Guanaco dataset](https://huggingface.co/datasets/timdettmers/openassistant-guanaco).

## Setup

```bash
pip install accelerate==0.21.0 peft==0.4.0 bitsandbytes==0.40.2 transformers==4.31.0 trl==0.4.7
```

## Key Configuration

| Parameter | Value |
|---|---|
| Base model | `NousResearch/Llama-2-7b-chat-hf` |
| Quantization | 4-bit, NF4 |
| LoRA rank (r) | 64 |
| LoRA alpha | 16 |
| LoRA dropout | 0.1 |
| Dataset | `mlabonne/guanaco-llama2-1k` |
| Trainer | `SFTTrainer` (TRL) |

## Usage

1. Run the notebook cells in order to install dependencies, load the model/dataset, and start training.
2. Monitor training progress with TensorBoard:
   ```bash
   %load_ext tensorboard
   %tensorboard --logdir results/runs
   ```
3. After training, run the inference cell to test the fine-tuned model on a sample prompt.
4. Merge LoRA weights into the base model and push to the Hugging Face Hub:
   ```python
   model = PeftModel.from_pretrained(base_model, new_model)
   model = model.merge_and_unload()
   model.push_to_hub("your-username/Llama-2-7b-chat-finetune")
   ```

## Requirements

- GPU with sufficient VRAM (tested on a free-tier Colab T4, 15GB)
- Hugging Face account + access token (for pushing the model to the Hub)

## Acknowledgments

Fine-tuning workflow based on the QLoRA approach popularized by Maxime Labonne's Llama 2 fine-tuning tutorial, using datasets derived from the OpenAssistant Guanaco project.
