from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence


LABELS = ("A", "B", "C", "D", "E", "F", "Z")


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration shared by data preparation, model loading, and training."""

    model_name: str
    output_dir: Path
    labels: tuple[str, ...] = LABELS
    text_column: str = "question"
    label_column: str = "final_QT"
    max_length: int = 256
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    train_batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    threshold: float = 0.5
    validation_size: float = 0.1
    folds: int = 5
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")

    def updated(self, **changes: object) -> "ExperimentConfig":
        return replace(self, **changes)


PRESETS: dict[str, ExperimentConfig] = {
    "fanar": ExperimentConfig(
        model_name="QCRI/Fanar-1-9B-Instruct",
        output_dir=Path("outputs/fanar-1-9b"),
        max_length=256,
        epochs=5,
        learning_rate=4.3797e-4,
        weight_decay=0.08013,
        train_batch_size=4,
        eval_batch_size=8,
        gradient_accumulation_steps=8,
        lora_r=16,
        lora_targets=("q_proj", "v_proj"),
    ),
    "falcon3": ExperimentConfig(
        model_name="tiiuae/Falcon3-7B-Instruct",
        output_dir=Path("outputs/falcon3-7b"),
        max_length=512,
        epochs=9,
        learning_rate=2e-5,
        weight_decay=0.01,
        train_batch_size=4,
        eval_batch_size=8,
        gradient_accumulation_steps=8,
        lora_r=32,
        lora_targets=("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj"),
    ),
}


def load_preset(name: str) -> ExperimentConfig:
    """Return a named experiment preset."""
    try:
        return PRESETS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {choices}") from exc


def parse_lora_targets(value: str | None, default: Sequence[str]) -> tuple[str, ...]:
    if not value:
        return tuple(default)
    targets = tuple(item.strip() for item in value.split(",") if item.strip())
    if not targets:
        raise ValueError("At least one LoRA target module is required.")
    return targets
