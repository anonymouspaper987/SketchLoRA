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

</div>

> **Anonymous repository for a submission to ICML 2027.**
> Author information is withheld for double-blind review.

SketchLoRA is a Bayesian approach to LoRA fine-tuning of large language models. It places a posterior over the full
weight update of a layer, and **every posterior sample is a standard LoRA adapter**. The samples are therefore served
in parallel by an unmodified inference engine such as vLLM.

## Quick start

```bash
git clone https://github.com/anonymouspaper987/SketchLoRA.git
cd SketchLoRA
pip install -r requirements.txt
```

The defaults are the settings of the paper for Qwen3.5-9B (`M = 8` inducing inputs, sketch rank `k = 32`).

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

## Models

| Model | Arguments |
|---|---|
| Qwen3.5-9B | the defaults |
| Qwen3.6-27B | `--model Qwen/Qwen3.6-27B --init_lambda 3e-3 --micro_bs 1` |
| Gemma-4-31B | `--model google/gemma-4-31B-it --attn sdpa --targets q_proj v_proj --init_lambda 3e-3 --micro_bs 1` |

Pass the same model arguments to every step.

## Repository

| Path | Content |
|---|---|
| `sketchlora/posterior.py` | The posterior: sampling, KL divergence, LoRA factors of a sample |
| `sketchlora/data.py` | MMLU-Pro and SuperGPQA as multiple choice |
| `train.py` | Training and testing |
| `export_adapters.py` | Posterior samples to LoRA adapters in PEFT format |
| `serve_vllm.py` | Prediction with the adapters in vLLM |
| `evaluation/` | Accuracy, NLL, ECE, Brier score, entropy, mutual information, AUROC |
| `tests/` | Checks of the posterior, the export and the metrics, on CPU |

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
<summary><b>Prediction files</b></summary>

`train.py --test` writes `predictions_<set>.npz`, which `python evaluation/evaluate.py <file>` scores.

| Key | Content |
|---|---|
| `p` | Class probabilities of the weight samples, shape `(samples, rows, classes)` |
| `p_mean` | Class probabilities of the posterior mean, shape `(rows, classes)` |
| `y` | Index of the correct class of each row |
| `keep` | `False` for a test question whose text also occurs in the training data |

</details>

<details>
<summary><b>Tests</b></summary>

```bash
python tests/test_posterior.py   # samples match the mean and covariance of the dense rule
python tests/test_export.py      # train a tiny model, export, load with PEFT, compare outputs
python tests/test_metrics.py
```

</details>

## Status

This release covers the method, multiple-choice question answering, adapter export and vLLM serving.
The generation and decision tasks and the baselines will be added later. A license will be added on publication.
