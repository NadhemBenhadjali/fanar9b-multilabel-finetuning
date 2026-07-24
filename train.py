from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mentalqa_finetuning.config import load_preset, parse_lora_targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a quantized language model for MentalQA question classification."
    )
    parser.add_argument("--data", type=Path, default=Path("data/Train_Dev.tsv"))
    parser.add_argument("--preset", choices=("fanar", "falcon3"), default="fanar")
    parser.add_argument("--mode", choices=("holdout", "cv"), default="holdout")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--validation-size", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--lora-targets",
        help="Comma-separated module names, for example q_proj,v_proj.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace):
    config = load_preset(args.preset)
    updates = {}
    for field in (
        "output_dir",
        "model_name",
        "epochs",
        "learning_rate",
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "max_length",
        "folds",
        "validation_size",
        "threshold",
        "seed",
    ):
        value = getattr(args, field)
        if value is not None:
            updates[field] = value

    updates["lora_targets"] = parse_lora_targets(
        args.lora_targets,
        config.lora_targets,
    )
    config = config.updated(**updates)

    if not 0.0 < config.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    if not 0.0 < config.validation_size < 1.0:
        raise ValueError("--validation-size must be between 0 and 1.")
    if config.folds < 2:
        raise ValueError("--folds must be at least 2.")
    return config


def main() -> None:
    args = parse_args()

    from mentalqa_finetuning.data import load_mentalqa
    from mentalqa_finetuning.modeling import load_tokenizer
    from mentalqa_finetuning.training import (
        run_cross_validation,
        run_holdout,
        save_results,
        set_seed,
    )

    config = build_config(args)
    set_seed(config.seed)

    frame, label_matrix = load_mentalqa(
        args.data,
        labels=config.labels,
        text_column=config.text_column,
        label_column=config.label_column,
    )
    tokenizer = load_tokenizer(config.model_name)

    if args.mode == "cv":
        results = run_cross_validation(frame, label_matrix, tokenizer, config)
    else:
        results = run_holdout(frame, label_matrix, tokenizer, config)

    results["configuration"] = {
        "model_name": config.model_name,
        "labels": list(config.labels),
        "seed": config.seed,
        "threshold": config.threshold,
    }
    path = save_results(results, config.output_dir)
    print(f"Saved evaluation results to {path}")


if __name__ == "__main__":
    main()
