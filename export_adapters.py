"""Draw posterior samples of a trained SketchLoRA model and save each as a standard LoRA adapter (PEFT format).

    python export_adapters.py --out runs/qwen9b_seed1 --adapters adapters/qwen9b_seed1 --samples 16

Written to --adapters:
    sample_00/ ... sample_15/   one weight sample each: adapter_config.json and adapter_model.safetensors
    mean/                       the posterior mean
    export.json                 rank, size and the check below

A sample of one layer is dW = B A with B of shape (d_out, M + k) and A of shape (M + k, d_in); with the default
M = 8 and k = 32 the rank is 40. The folders need no code of this repository: PeftModel.from_pretrained(base, folder)
and the LoRA interface of vLLM read them directly.

Check: for every layer, the factors B A are compared on random inputs with the forward pass used in training, which
does not go through the factors. The largest relative difference is printed and saved.

Takes the model arguments of train.py (--model, --targets, --inducing, --sketch_rank, ...): pass the ones the run
was trained with.
"""
import argparse
import json
import os
import sys

import torch

import train as T
from sketchlora.posterior import PathwiseLinear, set_mode


def write_adapter(folder, tensors, rank, names, model_name):
    """A PEFT LoRA folder. The keys are base_model.model.<layer name>.lora_A.weight and .lora_B.weight."""
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    save_file(tensors, os.path.join(folder, "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": model_name, "r": rank,
           "lora_alpha": rank, "lora_dropout": 0.0, "bias": "none", "target_modules": names, "fan_in_fan_out": False,
           "inference_mode": True, "init_lora_weights": True, "modules_to_save": None, "use_rslora": False,
           "use_dora": False}
    json.dump(cfg, open(os.path.join(folder, "adapter_config.json"), "w"), indent=1)


@torch.no_grad()
def export(model, folder, n, model_name, seed=0):
    """Write n samples and the posterior mean of `model` (wrapped by train.wrap) to `folder`. Returns a summary."""
    layers = [(k, m) for k, m in model.named_modules() if isinstance(m, PathwiseLinear)]
    assert layers, "the model has no SketchLoRA layer"
    names = [k for k, _ in layers]
    device = layers[0][1].posterior.z_col.device
    gen = torch.Generator(device=device).manual_seed(seed)
    x_gen = torch.Generator(device=device).manual_seed(seed + 1)  # random inputs of the check: a stream of their own
    files = [{} for _ in range(n + 1)]  # the last one is the posterior mean
    rel, rank = [], 0
    for name, layer in layers:
        post = layer.posterior
        sample = post.draw(n, generator=gen)
        b, a = post.factors(sample)  # (n, d_out, r) and (n, r, d_in)
        x = torch.randn(n, 8, post.in_features, device=device, dtype=a.dtype, generator=x_gen)
        ref = post.apply(x, sample)  # the forward pass of training: no factors
        rel.append(float(((x @ a.transpose(1, 2)) @ b.transpose(1, 2) - ref).abs().max() / ref.abs().max()))
        b_mean, a_mean = post.factors(post.draw(1, noise=False, sample_u=False))
        rank = a.shape[1]
        for i in range(n):
            files[i][f"base_model.model.{name}.lora_A.weight"] = a[i].float().cpu().contiguous()
            files[i][f"base_model.model.{name}.lora_B.weight"] = b[i].float().cpu().contiguous()
        files[n][f"base_model.model.{name}.lora_A.weight"] = a_mean[0].float().cpu().contiguous()
        files[n][f"base_model.model.{name}.lora_B.weight"] = b_mean[0].float().cpu().contiguous()
    mean_rank = files[n][f"base_model.model.{names[0]}.lora_A.weight"].shape[0]
    folders = [os.path.join(folder, f"sample_{i:02d}") for i in range(n)] + [os.path.join(folder, "mean")]
    for i, f in enumerate(folders):
        write_adapter(f, files[i], mean_rank if i == n else rank, names, model_name)
    size = os.path.getsize(os.path.join(folders[0], "adapter_model.safetensors")) / 2**20
    info = {"samples": n, "seed": seed, "layers": len(layers), "rank": rank, "mean_rank": mean_rank,
            "mb_per_sample": round(size, 1), "parameters_per_sample": sum(v.numel() for v in files[0].values()),
            "factor_relative_error_max": max(rel)}
    json.dump(info, open(os.path.join(folder, "export.json"), "w"), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--adapters", required=True, help="folder to write the adapters to")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--sample_seed", type=int, default=0, help="random seed of the weight samples")
    ex, rest = ap.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        ap.print_help()
        sys.exit(0)
    args = T.parse_args(rest)
    assert args.method == "sketchlora", "only SketchLoRA samples are LoRA adapters"
    assert args.prior_path == "sketch", "a sample with a dense prior path is not low-rank: it cannot be exported"
    T.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = T.build(args, device)
    curve = os.path.join(args.out, "validation.jsonl")
    T.load_trainable(model, args.checkpoint or os.path.join(args.out, f"step{T.best_step(curve)}.pt"))
    model.eval()
    set_mode(model, "mean")
    info = export(model, ex.adapters, ex.samples, args.model, seed=ex.sample_seed)
    print(f"RESULT {json.dumps({'adapters': ex.adapters, **info})}", flush=True)


if __name__ == "__main__":
    main()
