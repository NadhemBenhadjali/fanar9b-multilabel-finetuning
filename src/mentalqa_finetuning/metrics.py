from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import f1_score, jaccard_score


def sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -50, 50)
    return 1.0 / (1.0 + np.exp(-clipped))


def build_metric_function(threshold: float) -> Callable:
    """Create the metric callback used by Hugging Face Trainer."""

    def compute_metrics(eval_prediction) -> dict[str, float]:
        logits, references = eval_prediction
        predictions = (sigmoid(np.asarray(logits)) >= threshold).astype(int)
        references = np.asarray(references).astype(int)

        return {
            "micro_f1": f1_score(
                references, predictions, average="micro", zero_division=0
            ),
            "weighted_f1": f1_score(
                references, predictions, average="weighted", zero_division=0
            ),
            "jaccard": jaccard_score(
                references, predictions, average="samples", zero_division=0
            ),
        }

    return compute_metrics
