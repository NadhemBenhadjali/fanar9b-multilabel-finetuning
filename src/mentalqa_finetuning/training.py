from __future__ import annotations

import gc
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from iterstrat.ml_stratifiers import (
    MultilabelStratifiedKFold,
    MultilabelStratifiedShuffleSplit,
)
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from .config import ExperimentConfig
from .data import build_huggingface_dataset
from .metrics import build_metric_function
from .modeling import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_training_arguments(config: ExperimentConfig, output_dir: Path) -> TrainingArguments:
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available() and not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
    )


def train_split(
    frame,
    train_indices: Iterable[int],
    validation_indices: Iterable[int],
    tokenizer,
    config: ExperimentConfig,
    run_dir: Path,
) -> dict[str, float]:
    train_frame = frame.iloc[list(train_indices)].reset_index(drop=True)
    validation_frame = frame.iloc[list(validation_indices)].reset_index(drop=True)

    train_dataset = build_huggingface_dataset(
        train_frame,
        tokenizer,
        config.labels,
        config.text_column,
        config.max_length,
    )
    validation_dataset = build_huggingface_dataset(
        validation_frame,
        tokenizer,
        config.labels,
        config.text_column,
        config.max_length,
    )

    model = build_model(config, tokenizer)
    trainer = Trainer(
        model=model,
        args=make_training_arguments(config, run_dir),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=build_metric_function(config.threshold),
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(run_dir / "best_adapter"))
    tokenizer.save_pretrained(str(run_dir / "best_adapter"))

    clean_metrics = {
        key.removeprefix("eval_"): float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }

    del trainer, model, train_dataset, validation_dataset
    gc.collect()
    torch.cuda.empty_cache()
    return clean_metrics


def run_holdout(frame, label_matrix, tokenizer, config: ExperimentConfig) -> dict:
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=config.validation_size,
        random_state=config.seed,
    )
    train_indices, validation_indices = next(
        splitter.split(frame[config.text_column], label_matrix)
    )
    metrics = train_split(
        frame,
        train_indices,
        validation_indices,
        tokenizer,
        config,
        config.output_dir / "holdout",
    )
    return {"mode": "holdout", "metrics": metrics}


def run_cross_validation(frame, label_matrix, tokenizer, config: ExperimentConfig) -> dict:
    splitter = MultilabelStratifiedKFold(
        n_splits=config.folds,
        shuffle=True,
        random_state=config.seed,
    )
    fold_metrics = []

    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(frame[config.text_column], label_matrix), start=1
    ):
        metrics = train_split(
            frame,
            train_indices,
            validation_indices,
            tokenizer,
            config,
            config.output_dir / f"fold-{fold}",
        )
        fold_metrics.append({"fold": fold, **metrics})

    summary = {}
    metric_names = ("micro_f1", "weighted_f1", "jaccard")
    for name in metric_names:
        values = [fold[name] for fold in fold_metrics if name in fold]
        if values:
            summary[name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }

    return {"mode": "cross_validation", "folds": fold_metrics, "summary": summary}


def save_results(results: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
