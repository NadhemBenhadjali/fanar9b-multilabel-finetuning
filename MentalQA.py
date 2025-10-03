#!/usr/bin/env python
"""
Cross‑validate QCRI/Fanar‑1‑9B for multi‑label classification (labels A–F)
--------------------------------------------------------------------------
* LoRA + 4‑bit quantisation
* GradualWarmupSchedulerV2 → CosineAnnealingLR (warm‑up 1 epoch, ×10 scale)
* **Metrics logged:** weighted‑F1 and Jaccard score

Early stopping has been removed as requested.
"""
from __future__ import annotations
import ast, random, json, statistics
from pathlib import Path
from typing import List

import torch, pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, jaccard_score
from datasets import Dataset
from transformers import TrainerCallback
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
)
from sklearn.model_selection import train_test_split
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold as SKFold
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from transformers import TrainerCallback

class StepwiseF1Logger(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if "eval_loss" in logs:
            trainer = kwargs.get("trainer")
            if trainer is not None:
                metrics = trainer.evaluate()
                print(f"[Step {state.global_step}] Weighted‑F1: {metrics['eval_weighted_f1']:.4f}, Jaccard: {metrics['eval_jaccard']:.4f}")

# ─── Add just after the other imports ─────────────────────────────────────────
class GradualWarmupSchedulerV2(torch.optim.lr_scheduler._LRScheduler):
    """Warm‑up for *total_epoch* then hand over to another scheduler."""
    def __init__(self, optimizer, multiplier: float, total_epoch: int, after_scheduler=None):
        self.multiplier = multiplier
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [lr * self.multiplier for lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_lr()
            return [lr * self.multiplier for lr in self.base_lrs]
        if self.multiplier == 1.0:
            return [lr * self.last_epoch / self.total_epoch for lr in self.base_lrs]
        return [lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for lr in self.base_lrs]



def build_scheduler(optimizer, epochs: int):
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-7)
    return GradualWarmupSchedulerV2(optimizer, multiplier=10, total_epoch=1, after_scheduler=cosine)


# ---------------------------------------------------------------------------
# 1) CONFIGURATION
# ---------------------------------------------------------------------------
TSV_PATH = "Train_Dev.tsv"
LABELS = ["A", "B", "C", "D", "E", "F","Z"]
MODEL_NAME = "tiiuae/Falcon3-7B-Instruct"
N_SPLITS = 5
EPOCHS = 9
SEED = 42
random.seed(SEED)

# ---------------------------------------------------------------------------
# 2) DATA PREPARATION
# ---------------------------------------------------------------------------
df = pd.read_csv(TSV_PATH, sep="\t")
df["final_QT"] = df["final_QT"].apply(ast.literal_eval)
mlb = MultiLabelBinarizer(classes=LABELS)
label_matrix = mlb.fit_transform(df["final_QT"])
for i, lab in enumerate(LABELS):
    df[lab] = label_matrix[:, i]

print("Loading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tok(example):
    enc = tokenizer(example["question"], truncation=True, max_length=512, padding="max_length")
    enc["labels"] = torch.tensor([example[l] for l in LABELS], dtype=torch.float)
    return enc

# ---------------------------------------------------------------------------
# 3) MODEL & TRAINING HELPERS
# ---------------------------------------------------------------------------

# def build_model() -> torch.nn.Module:
#     bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
#                                  bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
#     base = AutoModelForSequenceClassification.from_pretrained(
#         MODEL_NAME, num_labels=len(LABELS), quantization_config=bnb_cfg,
#         device_map="auto", trust_remote_code=True)
#     base.config.problem_type = "multi_label_classification"
#     base = prepare_model_for_kbit_training(base)
#     lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
#                           lora_dropout=0.05, bias="none", task_type="SEQ_CLS")
#     return get_peft_model(base, lora_cfg)
def build_model() -> torch.nn.Module:
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )

    # 🔑 make sure the model knows what token to treat as padding
    base.config.pad_token_id = tokenizer.pad_token_id      # <─ NEW
    base.config.use_cache = False                          # avoids use_cache / grad‑ckpt warning

    base.config.problem_type = "multi_label_classification"
    base = prepare_model_for_kbit_training(base)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules = ["q_proj","v_proj","o_proj","gate_proj","down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS",
    )
    return get_peft_model(base, lora_cfg)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = (torch.sigmoid(torch.tensor(logits)) > 0.5).int().numpy()
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    jaccard = jaccard_score(labels, preds, average="samples", zero_division=0)
    return {"weighted_f1": weighted_f1, "jaccard": jaccard}


def train_fold(fold_id: int, train_idx: List[int], val_idx: List[int]) -> float:
    print(f"\n========== Fold {fold_id + 1}/{N_SPLITS} ==========")
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    train_ds = Dataset.from_pandas(train_df[["question"] + LABELS]).map(tok, remove_columns=["question"] + LABELS)
    val_ds = Dataset.from_pandas(val_df[["question"] + LABELS]).map(tok, remove_columns=["question"] + LABELS)
    for ds in (train_ds, val_ds):
        ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = build_scheduler(optimizer, epochs=EPOCHS)
    args = TrainingArguments(
        output_dir=f"./fanar9b_cv/fold_{fold_id}",
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        logging_steps=2,
        eval_strategy="steps",
        eval_steps=10,
        save_strategy="no",
        fp16=True,
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, return_tensors="pt"),
        compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),
        callbacks=[StepwiseF1Logger()]
    )
    
    trainer.train()
    metrics = trainer.evaluate()
    print(f"Fold {fold_id + 1} weighted‑F1: {metrics.get('eval_weighted_f1', float('nan')):.4f} | Jaccard: {metrics.get('eval_jaccard', float('nan')):.4f}")

    del trainer, model
    torch.cuda.empty_cache()
    return metrics.get("eval_weighted_f1", float("nan"))

# ---------------------------------------------------------------------------
# 4) CROSS‑VALIDATION DRIVER
# ---------------------------------------------------------------------------
# if __name__ == "__main__":
#     skf = SKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
#     f1_scores = []
#     for fid, (train_idx, val_idx) in enumerate(skf.split(df["question"], label_matrix)):
#         f1_scores.append(train_fold(fid, train_idx.tolist(), val_idx.tolist()))

#     avg = statistics.mean(f1_scores)
#     print("\nPer‑fold weighted‑F1:", [f"{s:.4f}" for s in f1_scores])
#     print(f"Average weighted‑F1: {avg:.4f}")

#     Path("./fanar9b_cv").mkdir(parents=True, exist_ok=True)
#     (Path("./fanar9b_cv") / "cv_results.json").write_text(json.dumps({"per_fold_weighted_f1": f1_scores, "avg_weighted_f1": avg}, indent=2))

# ---------------------------------------------------------------------------
# 4)  ONE‑SHOT TRAIN / VALIDATE  (no cross‑validation)
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)

    train_idx, val_idx = next(msss.split(df["question"], label_matrix))
    # Re‑use the existing helper
    f1 = train_fold(
        fold_id=0,
        train_idx=train_idx.tolist(),
        val_idx=val_idx.tolist(),
    )

    print(f"\nHold‑out weighted‑F1: {f1:.4f}")

    # (optional) Save the single‑run metric
    Path("./fanar9b_single").mkdir(parents=True, exist_ok=True)
    (Path("./fanar9b_single") / "run_results.json").write_text(
        json.dumps({"weighted_f1": f1}, indent=2)
    )
