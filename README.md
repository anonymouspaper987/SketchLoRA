<div align="center">

# SketchLoRA

**Sketched Pathwise Sampling for Full-Weight Posteriors in Bayesian Low-Rank Adaptation**

[![ICML 2027](https://img.shields.io/badge/ICML%202027-under%20review-b31b1b)](#)
[![Anonymous](https://img.shields.io/badge/submission-anonymous-555555)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%20adapters-ffcc4d?logo=huggingface&logoColor=black)](https://github.com/huggingface/peft)
[![vLLM](https://img.shields.io/badge/vLLM-unmodified-4c8bf5)](https://github.com/vllm-project/vllm)
[![Weights](https://img.shields.io/badge/weights-Hugging%20Face-ff9d00?logo=huggingface&logoColor=white)](https://huggingface.co/anonymous2paper)
[![Logs](https://img.shields.io/badge/logs-Hugging%20Face-ff9d00?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/anonymous2paper/SketchLoRA)

</div>

> **Anonymous repository for a submission to ICML 2027.**
> Author information is withheld for double-blind review.

SketchLoRA is a Bayesian approach to LoRA fine-tuning of large language models. It places a posterior over the full
weight update of a layer, and **every posterior sample is a standard LoRA adapter**. The samples are therefore served
in parallel by an unmodified inference engine such as vLLM.

This repository holds the method, the five baselines and the three kinds of tasks of the paper.

## Quick start

```bash
git clone https://github.com/anonymouspaper987/SketchLoRA.git
cd SketchLoRA
pip install -r requirements.txt
```

The defaults are the settings of the paper for Qwen3.5-9B on MMLU-Pro (`M = 8` inducing inputs, sketch rank `k = 32`).

```bash
# 1. Train
python train.py --out runs/qwen9b --seed 1

# 2. Test the best checkpoint with 16 weight samples
python train.py --out runs/qwen9b --seed 1 --test

# 3. Export 16 posterior samples as LoRA adapters of rank M + k = 40
python export_adapters.py --out runs/qwen9b --seed 1 --adapters adapters/qwen9b --samples 16

# 4. Serve the adapters in vLLM
python serve_vllm.py --adapters adapters/qwen9b --samples 16 --out runs/qwen9b/vllm
```

The exported adapters need no code of this repository.

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "adapters/qwen9b/sample_00")
```

## Tasks

| Task | `--task` | Training set | Test sets | Models |
|---|---|---|---|---|
| Multiple-choice question answering | `mmlu_pro` | MMLU-Pro | MMLU-Pro, held-out subjects, SuperGPQA | Qwen3.5-9B, Qwen3.6-27B, Gemma-4-31B |
| Multi-step reasoning | `math` | MATH | MATH-500, GSM8K, BBH | Qwen3.5-9B |
| Decision tasks | `openjev` | Open-Jev | Open-Jev, Open-Jev OOD | Qwen3.5-9B |

**Multiple-choice question answering** on the two larger models.

| Model | Arguments |
|---|---|
| Qwen3.6-27B | `--model Qwen/Qwen3.6-27B --init_lambda 3e-3 --micro_bs 1` |
| Gemma-4-31B | `--model google/gemma-4-31B-it --attn sdpa --targets q_proj v_proj --init_lambda 3e-3 --micro_bs 1` |

`--init_lambda` belongs to SketchLoRA; the baselines take the other arguments. Pass the model arguments to every step.

**Multi-step reasoning.** Training scores each checkpoint by the validation NLL per token. The test generates a
solution for every problem and reads the confidence from the agreement of the weight samples.

```bash
python train.py --task math --out runs/math --seed 1 --ckpt_every 360 --eval_bs 8
python generate.py --out runs/math --mode per_seq --samples 8 --eval_bs 32

# the same samples in vLLM
python export_adapters.py --out runs/math --adapters adapters/math --samples 16
python serve_vllm.py --task math --adapters adapters/math --samples 16 --out runs/math/vllm
```

BBH is read from its official repository: `git clone https://github.com/suzgunmirac/BIG-Bench-Hard data/BIG-Bench-Hard`.

**Decision tasks.**

```bash
python train.py --task openjev --out runs/openjev --seed 1 --epochs 1 --ckpt_every 1000 --max_lambda 0.004
python train.py --task openjev --out runs/openjev --seed 1 --max_lambda 0.004 --test
```

## Baselines

All baselines share the data, the training recipe and the evaluation of SketchLoRA. Add `--method` to the commands
above; `--max_lambda 0.004` on Open-Jev is for SketchLoRA only.

| Baseline | Training | Multiple choice and decision tasks | Multi-step reasoning |
|---|---|---|---|
| LoRA | `--method lora` | `--test`, the `mean` scores | `generate.py --mode greedy` |
| MC Dropout | the LoRA run | `--test`, the `samples` scores | `generate.py --mode per_token` |
| LoRA ensemble | the LoRA run | `--test --ensemble 3` | `generate.py --mode ensemble` |
| BLoB | `--method blob` | `--test` | `generate.py --mode per_token` |
| BLoB with a fixed sample | the BLoB run | | `generate.py --mode per_seq` |
| C-LoRA | `--method clora` | `--test` | `generate.py --mode per_token` |
| Bayesian-LoRA | `--method bayesian_lora` | `--test` | `generate.py --mode per_token` |

```bash
python train.py --method blob --out runs/blob --seed 1
python train.py --method blob --out runs/blob --seed 1 --test
```

## Weights

The trained SketchLoRA posteriors of the paper are on [Hugging Face](https://huggingface.co/anonymous2paper), one
file per seed.

| Model | Task | Seeds | Weights |
|---|---|---|---|
| Qwen3.5-9B | MMLU-Pro | 1 to 5 | [SketchLoRA-Qwen3.5-9B-MMLU-Pro](https://huggingface.co/anonymous2paper/SketchLoRA-Qwen3.5-9B-MMLU-Pro) |
| Qwen3.6-27B | MMLU-Pro | 1 to 3 | [SketchLoRA-Qwen3.6-27B-MMLU-Pro](https://huggingface.co/anonymous2paper/SketchLoRA-Qwen3.6-27B-MMLU-Pro) |
| Gemma-4-31B | MMLU-Pro | 1 to 3 | [SketchLoRA-Gemma-4-31B-MMLU-Pro](https://huggingface.co/anonymous2paper/SketchLoRA-Gemma-4-31B-MMLU-Pro) |
| Qwen3.5-9B | MATH | 1 to 3 | [SketchLoRA-Qwen3.5-9B-MATH](https://huggingface.co/anonymous2paper/SketchLoRA-Qwen3.5-9B-MATH) |
| Qwen3.5-9B | Open-Jev | 1 to 3 | [SketchLoRA-Qwen3.5-9B-Open-Jev](https://huggingface.co/anonymous2paper/SketchLoRA-Qwen3.5-9B-Open-Jev) |

```bash
hf download anonymous2paper/SketchLoRA-Qwen3.5-9B-MMLU-Pro --local-dir weights/qwen9b
python train.py --out runs/qwen9b --test --checkpoint weights/qwen9b/seed1/posterior.safetensors
python export_adapters.py --out runs/qwen9b --checkpoint weights/qwen9b/seed1/posterior.safetensors --adapters adapters/qwen9b
```

## Logs

The training logs, evaluation logs, result files and predicted probabilities behind the tables of the paper are on
[Hugging Face](https://huggingface.co/datasets/anonymous2paper/SketchLoRA). The script `verify_tables.py` of that
repository recomputes the numbers of the paper from these files.

```bash
hf download anonymous2paper/SketchLoRA --repo-type dataset --local-dir logs
cd logs && python verify_tables.py
```

## Repository

| Path | Content |
|---|---|
| `sketchlora/posterior.py` | The posterior: sampling, KL divergence, LoRA factors of a sample |
| `baselines/` | BLoB, C-LoRA and Bayesian-LoRA on PEFT LoRA layers |
| `tasks/` | Data, prompts and grading: MMLU-Pro and SuperGPQA, MATH with GSM8K and BBH, Open-Jev |
| `train.py` | Training of every method; test of the multiple-choice and decision tasks |
| `generate.py` | Test of multi-step reasoning by generation |
| `export_adapters.py` | Posterior samples to LoRA adapters in PEFT format |
| `serve_vllm.py` | Prediction and generation with the adapters in vLLM |
| `evaluation/` | Accuracy, NLL, ECE, Brier score, entropy, mutual information, AUROC |
| `tests/` | Checks of the posterior, the baselines, the export, the grading and the metrics, on CPU |

<details>
<summary><b>Ablations</b></summary>

| Setting | Argument |
|---|---|
| Dense noise matrix instead of the sketch | `--prior_path dense` |
| Inducing variables on both sides | `--sides both` |
| Number of inducing inputs `M` | `--inducing 16` |
| Sketch rank `k` | `--sketch_rank 16` |
| Number of weight samples at test time | `--n_mc 8` |

A sample with a dense noise matrix is not low-rank and cannot be exported as an adapter.

</details>

<details>
<summary><b>Output files</b></summary>

`train.py --test` writes `predictions_<set>.npz`, which `python evaluation/evaluate.py <file>` scores.

| Key | Content |
|---|---|
| `p` | Class probabilities of the weight samples, shape `(samples, rows, classes)` |
| `p_mean` | Class probabilities of the posterior mean, shape `(rows, classes)` |
| `y` | Index of the correct class of each row |
| `keep` | `False` for a test question whose text also occurs in the training data |

`generate.py` writes `generation_<mode>.json` with the accuracy, the AUROC of error detection and the ECE of every
test set, and the answers, correctness and confidence of every problem.

</details>

<details>
<summary><b>Tests</b></summary>

```bash
python tests/test_posterior.py   # samples match the mean and covariance of the dense rule
python tests/test_export.py      # train a tiny model, export, load with PEFT, compare outputs
python tests/test_baselines.py   # every method trains, samples and reloads on a tiny model
python tests/test_reasoning.py   # grading, voting and the confidence of a generation
python tests/test_metrics.py
```

</details>

## Status

A license will be added on publication. `baselines/bayesian_lora.py` is adapted from the PEFT library and keeps its
Apache 2.0 header.
