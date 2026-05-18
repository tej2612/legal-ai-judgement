"""
LLM Loader for Legal AI Judgement Prediction.

Loads LLaMA-3 8B base model and attaches local LoRA adapters.
All paths and settings come from config.yaml via src.config.settings.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import settings

logger = logging.getLogger(__name__)

_bnb_config = BitsAndBytesConfig(
    load_in_4bit=settings.llm.load_in_4bit,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)


def _load_base_model(device_map: str = "auto"):
    logger.info("Loading base model: %s", settings.llm.base_model)
    tokenizer = AutoTokenizer.from_pretrained(
        settings.llm.base_model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        settings.llm.base_model,
        quantization_config=_bnb_config,
        device_map=device_map,
        trust_remote_code=True,
    )
    return model, tokenizer


def _attach_adapter(model, adapter_path: str | Path):
    adapter_path = Path(adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter not found at '{adapter_path}'. "
            "Run scripts/train_approach1.py or scripts/train_approach2.py first, "
            "or update llm.approach1_adapter_path / llm.approach2_adapter_path in config.yaml."
        )
    logger.info("Attaching adapter from: %s", adapter_path)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model


@lru_cache(maxsize=1)
def get_approach1_model():
    """Returns (model, tokenizer) for Approach 1 (US case prediction)."""
    model, tokenizer = _load_base_model()
    model = _attach_adapter(model, settings.llm.approach1_adapter_path)
    logger.info("Approach 1 model loaded successfully.")
    return model, tokenizer


@lru_cache(maxsize=1)
def get_approach2_model():
    """Returns (model, tokenizer) for Approach 2 (Indian SC case prediction)."""
    model, tokenizer = _load_base_model()
    model = _attach_adapter(model, settings.llm.approach2_adapter_path)
    logger.info("Approach 2 model loaded successfully.")
    return model, tokenizer


ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""


def generate_prediction(
    model,
    tokenizer,
    instruction: str,
    input_text: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    prompt = ALPACA_PROMPT.format(instruction=instruction, input=input_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
