# Fanar-1-9B Fine-Tuning for Multi-Label MentalQA Classification

This repository provides a compact and reproducible QLoRA pipeline for classifying Arabic mental-health questions from the MentalQA dataset. The main experiment fine-tunes `QCRI/Fanar-1-9B-Instruct` as a seven-label question-type classifier. A Falcon3 preset is retained for controlled model comparison.

The project focuses on research code: data validation, iterative multi-label stratification, parameter-efficient fine-tuning, and transparent evaluation. It does not provide medical advice or a clinical decision system.

## Research task

MentalQA contains conversational Arabic questions submitted by patients and answers written by medical professionals. The complete corpus contains 500 question-answer pairs. Questions may receive more than one type label, so the task is formulated as multi-label classification rather than single-class prediction.

The target vector is defined over seven question types:

| Code | Question type |
|---|---|
| A | Diagnosis |
| B | Treatment |
| C | Anatomy and physiology |
| D | Epidemiology |
| E | Healthy lifestyle |
| F | Provider choice |
| Z | Other |

For an input question, the model produces seven logits. Independent sigmoid activations convert these logits into probabilities, and a configurable threshold maps the probabilities to predicted labels. Training uses binary cross-entropy through the Hugging Face multi-label sequence-classification interface.

## Method

The default experiment uses:

- Fanar-1-9B-Instruct as the base language model
- 4-bit NF4 quantization with double quantization
- LoRA adapters on attention projection layers
- iterative stratification to preserve multi-label distributions
- cosine learning-rate scheduling with warmup
- micro F1, weighted F1, and sample-averaged Jaccard score
- either a stratified holdout split or five-fold cross-validation

The original repository used two duplicated scripts with hard-coded parameters and a custom scheduler. This version replaces them with one training entry point, reusable modules, explicit presets, data validation, and structured metric files.

## Repository structure

`train.py` is the only command-line entry point. The `src/mentalqa_finetuning` package separates experiment settings, dataset preparation, metrics, model construction, and training. Local dataset files belong in `data/`, while adapters and evaluation files are written to `outputs/`.

## Setup

A CUDA-enabled GPU is required for the provided 4-bit QLoRA configuration. Create a virtual environment, install the dependencies, and place the official `Train_Dev.tsv` file in the `data` directory.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py --data data/Train_Dev.tsv --preset fanar --mode holdout
```

For five-fold iterative cross-validation, run `python train.py --data data/Train_Dev.tsv --preset fanar --mode cv`.

The Falcon3 comparison preset can be selected with `--preset falcon3`. Any major setting can be overridden from the command line; run `python train.py --help` for the complete interface.

## Outputs

Each run creates a directory under `outputs/` containing:

- the best LoRA adapter and tokenizer files
- Hugging Face Trainer checkpoints retained according to the save policy
- `metrics.json` with holdout metrics or fold-level and aggregate cross-validation results

The repository does not report final scores because the uploaded source did not include experiment logs, prediction files, or a fixed test-set evaluation. This avoids presenting unverified results.

## Reproducibility

The default random seed is 42 and is applied to Python, NumPy, PyTorch, the split procedure, and Hugging Face Trainer. Multi-label iterative stratification is used because ordinary random or single-label stratification can distort rare label combinations in a small dataset.

For a publishable experiment, record the exact GPU, CUDA version, package versions, dataset release, model revision, threshold-selection procedure, and all command-line overrides. Thresholds should be selected only on validation data and then fixed before test evaluation.

## Limitations and responsible use

MentalQA is a small, domain-specific Arabic corpus. Performance may not transfer to other dialects, platforms, populations, clinical settings, or types of mental-health text. Label imbalance and overlapping categories can also make aggregate metrics appear stronger than performance on rare labels.

Predictions from this repository must not be interpreted as diagnoses, treatment recommendations, crisis assessments, or substitutes for qualified healthcare professionals. Research involving sensitive health text should follow the dataset license, institutional ethics requirements, privacy safeguards, and applicable data-protection rules.

## References

Alhuzali, H., Alasmari, A., and Alsaleh, H. (2024). MentalQA: An Annotated Arabic Corpus for Questions and Answers of Mental Healthcare. IEEE Access, 12, 101155-101165. https://doi.org/10.1109/ACCESS.2024.3430068

Alhuzali, H., and Alasmari, A. (2025). Pre-Trained Language Models for Mental Health: An Empirical Study on Arabic Q&A Classification. Healthcare, 13(9), 985. https://doi.org/10.3390/healthcare13090985

Official dataset repository: https://github.com/hasanhuz/MentalQA

Fanar-1-9B-Instruct model card: https://huggingface.co/QCRI/Fanar-1-9B-Instruct

## Acknowledgment

This code builds on the MentalQA dataset and the pretrained Fanar and Falcon model ecosystems. Cite the dataset paper, the empirical MentalQA study, and the selected base model when reporting results produced with this repository.
