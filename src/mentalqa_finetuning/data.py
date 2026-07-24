from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from datasets import Dataset
from sklearn.preprocessing import MultiLabelBinarizer


def parse_label_list(value: object) -> list[str]:
    """Convert a stored label value into a normalized list of label codes."""
    if isinstance(value, (list, tuple, set)):
        labels = list(value)
    elif pd.isna(value):
        labels = []
    else:
        text = str(value).strip()
        try:
            parsed = ast.literal_eval(text)
            labels = list(parsed) if isinstance(parsed, (list, tuple, set)) else [parsed]
        except (SyntaxError, ValueError):
            labels = [part.strip() for part in text.split(",") if part.strip()]

    return [str(label).strip() for label in labels if str(label).strip()]


def load_mentalqa(
    path: str | Path,
    labels: Sequence[str],
    text_column: str = "question",
    label_column: str = "final_QT",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load MentalQA and append one binary column for each target label."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place Train_Dev.tsv in the data directory "
            "or pass --data with the correct path."
        )

    frame = pd.read_csv(path, sep="\t")
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")

    frame = frame[[text_column, label_column]].dropna(subset=[text_column]).copy()
    frame[text_column] = frame[text_column].astype(str).str.strip()
    frame = frame[frame[text_column].ne("")].reset_index(drop=True)
    frame[label_column] = frame[label_column].map(parse_label_list)

    known_labels = set(labels)
    unexpected = sorted(
        {label for row in frame[label_column] for label in row if label not in known_labels}
    )
    if unexpected:
        raise ValueError(f"Unexpected labels in {label_column}: {unexpected}")

    encoder = MultiLabelBinarizer(classes=list(labels))
    matrix = encoder.fit_transform(frame[label_column]).astype(np.float32)

    for index, label in enumerate(labels):
        frame[label] = matrix[:, index]

    return frame, matrix


def build_huggingface_dataset(
    frame: pd.DataFrame,
    tokenizer,
    labels: Sequence[str],
    text_column: str,
    max_length: int,
) -> "Dataset":
    """Tokenize a dataframe and produce a Trainer-compatible dataset."""
    from datasets import Dataset

    columns = [text_column, *labels]
    dataset = Dataset.from_pandas(frame[columns], preserve_index=False)

    def tokenize(batch: dict[str, list[object]]) -> dict[str, object]:
        encoded = tokenizer(
            batch[text_column],
            truncation=True,
            max_length=max_length,
        )
        batch_size = len(batch[text_column])
        encoded["labels"] = [
            [float(batch[label][row]) for label in labels]
            for row in range(batch_size)
        ]
        return encoded

    return dataset.map(tokenize, batched=True, remove_columns=columns)
