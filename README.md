# SketchLoRA

Anonymous code repository. Author information is withheld for double-blind review.

SketchLoRA is a Bayesian approach to LoRA fine-tuning of large language models. It places a posterior over the full
weight update of a layer, and every sample of this posterior is a standard LoRA adapter. The samples can therefore be
served in parallel by an unmodified inference engine such as vLLM.

## Status

This release contains the method, training and testing on multiple-choice question answering (MMLU-Pro, with held-out
subjects and SuperGPQA as shift sets), the export of posterior samples as LoRA adapters, serving them in vLLM, and the
evaluation metrics. The code for the generation and decision tasks and for the baselines will be added later.

## Contents

| File | What it does |
|---|---|
| `sketchlora/posterior.py` | The posterior over the weight update of a linear layer: sampling, KL divergence, LoRA factors of a sample |
| `sketchlora/data.py` | MMLU-Pro and SuperGPQA as multiple choice: splits, prompts and answer tokens |
| `train.py` | Fine-tunes a model with SketchLoRA and tests it |
| `export_adapters.py` | Draws posterior samples and saves each as a LoRA adapter in PEFT format |
| `serve_vllm.py` | Loads the exported adapters in vLLM and predicts with all of them |
| `evaluation/metrics.py` | Accuracy, negative log-likelihood, expected calibration error, Brier score, predictive entropy, mutual information and AUROC |
| `evaluation/evaluate.py` | Scores a file of saved predictions |
| `tests/` | Checks of the posterior, of the export and of the metrics; they run on CPU without downloading a model |

## Installation

```bash
git clone https://github.com/anonymouspaper987/SketchLoRA.git
cd SketchLoRA
pip install -r requirements.txt
```

Python 3.10 or later. `vllm` is needed only for `serve_vllm.py`, and `peft` only to load the exported adapters outside
vLLM and for `tests/test_export.py`.

## Usage

All commands are run from the root of the repository. The defaults are the settings of the paper for Qwen3.5-9B:
`M = 8` inducing inputs, sketch rank `k = 32`, learning rate `5e-4`, batch size 8 and 3 epochs.

**1. Train.** The trainable parameters are saved every 180 steps, and the validation split is scored each time.

```bash
python train.py --out runs/qwen9b_seed1 --seed 1
```

**2. Test** the checkpoint with the lowest validation NLL, with 16 weight samples per question.

```bash
python train.py --out runs/qwen9b_seed1 --seed 1 --test
```

This prints the scores and writes one prediction file per test set, which `evaluation/evaluate.py` reads:

```bash
python evaluation/evaluate.py runs/qwen9b_seed1/predictions_MMLU-Pro.npz
```

**3. Export** 16 posterior samples as LoRA adapters. Each sample is one folder with `adapter_config.json` and
`adapter_model.safetensors`, of rank `M + k = 40`.

```bash
python export_adapters.py --out runs/qwen9b_seed1 --seed 1 --adapters adapters/qwen9b_seed1 --samples 16
```

**4. Serve** the adapters in vLLM. Nothing in vLLM is changed: the adapters go through its own LoRA interface.

```bash
python serve_vllm.py --adapters adapters/qwen9b_seed1 --samples 16 --out runs/qwen9b_seed1/vllm
```

The exported folders need no code of this repository. With PEFT, for example:

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "adapters/qwen9b_seed1/sample_00")
```

### Other models

| Model | Arguments |
|---|---|
| Qwen3.5-9B | the defaults |
| Qwen3.6-27B | `--model Qwen/Qwen3.6-27B --init_lambda 3e-3 --micro_bs 1` |
| Gemma-4-31B | `--model google/gemma-4-31B-it --attn sdpa --targets q_proj v_proj --init_lambda 3e-3 --micro_bs 1` |

Pass the same model arguments to `train.py --test`, `export_adapters.py` and `serve_vllm.py`.

### Ablations

| Setting | Argument |
|---|---|
| Dense noise matrix instead of the sketch | `--prior_path dense` |
| Inducing variables on both sides | `--sides both` |
| Number of inducing inputs `M` | `--inducing 16` |
| Sketch rank `k` | `--sketch_rank 16` |
| Number of weight samples at test time | `--n_mc 8` |

A sample with a dense noise matrix is not low-rank, so it cannot be exported as an adapter.

## Prediction files

`predictions_<set>.npz` holds:

- `p`: class probabilities of the weight samples, of shape `(samples, rows, classes)`; they are averaged for scoring;
- `p_mean`: class probabilities of the posterior mean, of shape `(rows, classes)`;
- `y`: the index of the correct class of each row;
- `keep`: `False` for a test question whose text also occurs in the training data. The scores printed as `clean` leave
  these rows out.

## Tests

```bash
python tests/test_posterior.py   # the samples have the mean and covariance of the dense rule; every sample is a LoRA
python tests/test_export.py      # train a tiny random model, export, load with PEFT, compare the outputs
python tests/test_metrics.py
```

## License

A license will be added on publication.
