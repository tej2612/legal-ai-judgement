"""
Training script for Approach 1 — US Case Outcome Prediction.

Fine-tunes LLaMA-3 8B with LoRA on the US case Alpaca-format dataset.
All settings are read from config.yaml — no CLI arguments needed.

Usage:
    python scripts/train_approach1.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


def formatting_func(examples, tokenizer):
    eos = tokenizer.eos_token
    texts = []
    for instruction, inp, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        texts.append(ALPACA_PROMPT.format(instruction, inp, output) + eos)
    return {"text": texts}


def main():
    cfg = settings.training.approach1
    llm = settings.llm

    data_path = settings.data.us_finetune_json
    if not data_path.exists():
        raise FileNotFoundError(
            f"US fine-tune dataset not found at '{data_path}'. "
            "Update data.us_finetune_json in config.yaml."
        )

    logger.info("=== Approach 1 — US Case Fine-tuning ===")
    logger.info("Base model  : %s", llm.base_model)
    logger.info("Data        : %s", data_path)
    logger.info("Output      : %s", cfg.output_dir)
    logger.info("Epochs      : %d  |  LR: %g  |  Batch: %d", cfg.num_epochs, cfg.learning_rate, cfg.batch_size)

    # ------------------------------------------------------------------
    # Tokenizer + quantised base model
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(llm.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=llm.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        llm.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # ------------------------------------------------------------------
    # LoRA
    # ------------------------------------------------------------------
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    dataset = dataset.map(lambda ex: formatting_func(ex, tokenizer), batched=True)

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_steps,
        learning_rate=cfg.learning_rate,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="linear",
        seed=cfg.seed,
        save_strategy="epoch",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=llm.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=training_args,
    )

    logger.info("Starting training…")
    trainer.train()

    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    logger.info("Adapter saved to %s", output_path)


if __name__ == "__main__":
    main()
