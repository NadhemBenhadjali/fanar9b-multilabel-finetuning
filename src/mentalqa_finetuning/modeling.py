from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .config import ExperimentConfig


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("The tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(config: ExperimentConfig, tokenizer):
    """Load a 4-bit sequence classifier and attach trainable LoRA adapters."""
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit QLoRA training requires a CUDA-enabled GPU.")

    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(config.labels),
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.problem_type = "multi_label_classification"
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )
    lora = LoraConfig(
        task_type="SEQ_CLS",
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_targets),
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model
