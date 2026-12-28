"""Fine-tune a causal language model with SketchLoRA or with a baseline, and test it.

Train. The trainable parameters are saved every --ckpt_every steps, and the validation split is scored each time:

    python train.py --out runs/qwen9b_seed1 --seed 1

Test the checkpoint with the lowest validation NLL on the test split and on the shift sets of the task:

    python train.py --out runs/qwen9b_seed1 --seed 1 --test

--method   sketchlora      this work: a posterior over the full weight update of every target layer
           lora            plain LoRA. Its posterior mean is the LoRA row of the paper; its "samples" are LoRA dropout
                           masks, which is the MC Dropout row; --test --ensemble 3 is the LoRA ensemble row
           blob            BLoB (baselines/blob.py)
           clora           C-LoRA (baselines/clora.py)
           bayesian_lora   Bayesian-LoRA (baselines/bayesian_lora.py)
--task     mmlu_pro        multiple-choice question answering; shift sets: held-out subjects and SuperGPQA
           openjev         decision task; shift set: its OOD split
           math            multi-step reasoning: training and validation only, tested by generate.py

The defaults are the settings of the paper for Qwen3.5-9B on MMLU-Pro. Recipe, shared by all methods: AdamW, cosine
schedule, batch size 8, gradient clip 1.0, one weight sample per forward pass, early stopping on the validation NLL.
SketchLoRA and Bayesian-LoRA add their KL divided by the number of answer tokens, with no KL for the first 20% of
the steps; BLoB and C-LoRA keep the KL schedule and the second optimiser of their official code.
"""
import argparse
import importlib
import json
import math
import os
import random
import time

import numpy as np
import torch

from baselines import bayesian_lora as BY
from baselines import blob as BL
from baselines import clora as CL
from evaluation import metrics as M
from sketchlora.posterior import kl_divergence, pathwise_layers, set_mode, wrap_linears

METHODS = ("sketchlora", "lora", "blob", "clora", "bayesian_lora")
# task: (data module, name of the training set, names of the shift sets)
TASKS = {"mmlu_pro": ("tasks.mmlu_pro", "MMLU-Pro", ("MMLU-Pro-heldout", "SuperGPQA")),
         "openjev": ("tasks.openjev", "OpenJev", ("OpenJev-ood",)),
         "math": ("tasks.reasoning", "MATH", ())}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder of this run: checkpoints, validation scores, predictions")
    ap.add_argument("--method", default="sketchlora", choices=METHODS)
    ap.add_argument("--task", default="mmlu_pro", choices=tuple(TASKS))
    ap.add_argument("--test", action="store_true", help="no training: test a checkpoint of this run")
    ap.add_argument("--checkpoint", default="", help="with --test: a .pt file saved by this script or a released "
                    ".safetensors file; default: the step with the lowest validation NLL")
    ap.add_argument("--ensemble", type=int, default=0, help="with --test: average the posterior means of this many "
                    "checkpoints of the run (3 in the paper), two checkpoints apart, chosen on the validation split")
    # model
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj", "in_proj_qkv"],
                    help="names of the linear layers to adapt (Gemma: q_proj v_proj)")
    ap.add_argument("--scope", default="auto", help="adapt only layers whose name contains this; auto = the "
                    "language model of a multimodal checkpoint, everything otherwise")
    ap.add_argument("--attn", default="flash_attention_2", choices=("sdpa", "flash_attention_2"))
    # SketchLoRA
    ap.add_argument("--sides", default="input", choices=("input", "both"))
    ap.add_argument("--inducing", type=int, default=8, help="M, the number of inducing inputs")
    ap.add_argument("--sketch_rank", type=int, default=32, help="k, the rank of the sketch")
    ap.add_argument("--prior_path", default="sketch", choices=("sketch", "dense"),
                    help="dense: the original Matheron rule with a dense noise matrix (ablation)")
    # SketchLoRA and Bayesian-LoRA
    ap.add_argument("--prior_sd", type=float, default=1.0)
    ap.add_argument("--init_sd", type=float, default=1e-3)
    ap.add_argument("--init_lambda", type=float, default=None, help="default: 2e-3 for SketchLoRA (3e-3 for "
                    "Qwen3.6-27B and Gemma-4-31B in the paper), 1e-3 for Bayesian-LoRA")
    ap.add_argument("--max_lambda", type=float, default=0.03, help="0.004 for SketchLoRA on Open-Jev in the paper")
    # baselines
    ap.add_argument("--r", type=int, default=8, help="LoRA rank of the baselines; alpha = rank")
    ap.add_argument("--lora_dropout", type=float, default=0.05, help="lora and bayesian_lora; BLoB and C-LoRA use "
                    "0, as their official scripts do")
    ap.add_argument("--blob_eps", type=float, default=0.05, help="rho ~ U(eps / sqrt(2), eps), sigma = rho^2")
    ap.add_argument("--blob_beta", type=float, default=0.2, help="prior standard deviation of A")
    ap.add_argument("--blob_kllr", type=float, default=0.01, help="learning rate of the SGD step on the KL")
    ap.add_argument("--blob_gamma", type=float, default=8.0, help="KL re-weighting cycle: 100 N^(pi/gamma) / batch size")
    ap.add_argument("--clora_beta", type=float, default=0.2)
    ap.add_argument("--clora_kllr", type=float, default=0.01, help="learning rate of the SGD step on the contextual networks")
    ap.add_argument("--clora_gamma", type=float, default=8.0)
    # training
    ap.add_argument("--epochs", type=int, default=3, help="1 on Open-Jev in the paper")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=4, help="rows per forward pass; gradients are accumulated")
    ap.add_argument("--bucket", type=int, default=50, help="rows of similar length share a batch")
    ap.add_argument("--kl_ml_frac", type=float, default=0.2, help="share of the steps without the KL term")
    ap.add_argument("--kl_anneal_frac", type=float, default=0.3, help="share of the steps over which it rises to 1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt_every", type=int, default=180, help="1000 on Open-Jev and 360 on MATH in the paper")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (for a quick trial)")
    # evaluation
    ap.add_argument("--n_mc", type=int, default=16, help="weight samples per row at evaluation")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--rows", type=int, default=0, help="evaluate on the first rows only (for a quick trial)")
    args = ap.parse_args(argv)
    if args.init_lambda is None:
        args.init_lambda = 1e-3 if args.method == "bayesian_lora" else 2e-3
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def task_module(args):
    return importlib.import_module(TASKS[args.task][0])


# ---------------------------------------------------------------- model

def build(args, device):
    """The frozen base model with the chosen method on every target layer, and its tokenizer."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    multimodal = hasattr(AutoConfig.from_pretrained(args.model), "vision_config")
    cls = transformers.AutoModelForMultimodalLM if multimodal else transformers.AutoModelForCausalLM
    base = None
    for attn in dict.fromkeys((args.attn, "sdpa")):
        try:
            base = cls.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=attn)
            break
        except (ImportError, ValueError) as e:
            print(f"    [build] attn={attn} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if base is None:
        base = cls.from_pretrained(args.model, dtype=torch.bfloat16)
    names = target_names(base, args)
    print(f"    [build] {cls.__name__}, {len(names)} target layers (scope {args.scope!r}): "
          f"{ {t: sum(n.endswith('.' + t) for n in names) for t in args.targets} }", flush=True)
    model = wrap(base, args, device)
    model.config.use_cache = False
    return model, tok


def target_names(base, args):
    names = [n for n, m in base.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in args.targets]
    if args.scope == "auto":
        args.scope = "language_model.layers" if any("language_model.layers" in n for n in names) else ""
    names = [n for n in names if args.scope in n]
    assert names, "no target layer found"
    return names


def wrap(base, args, device=None):
    """Freeze `base` and put the chosen method on every target layer; the model is moved to `device` if one is given.
    SketchLoRA wraps the linear layers themselves. The baselines start from a PEFT LoRA model of rank --r."""
    names = target_names(base, args)
    if args.method == "sketchlora":
        base.requires_grad_(False)
        n = wrap_linears(base, args.targets, scope=args.scope, prior_path=args.prior_path, sides=args.sides,
                         inducing_rows=args.inducing, inducing_cols=args.inducing, sketch_rank=args.sketch_rank,
                         prior_sd=args.prior_sd, sqrt_width_scaling=False, init_lambda=args.init_lambda,
                         max_lambda=args.max_lambda, init_inducing_sd=args.init_sd)
        assert n == len(names), (n, len(names))
        print(f"    [sketchlora] {n} layers wrapped, sides={args.sides}, M={args.inducing}, k={args.sketch_rank}", flush=True)
        return base if device is None else base.to(device)
    from peft import LoraConfig, get_peft_model
    dropout = args.lora_dropout if args.method in ("lora", "bayesian_lora") else 0.0
    cfg = LoraConfig(r=args.r, lora_alpha=args.r, target_modules=names, lora_dropout=dropout, bias="none",
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    model = model if device is None else model.to(device)
    if args.method == "blob":
        n = BL.wrap(model, eps=args.blob_eps, beta=args.blob_beta)
        print(f"    [blob] {n} layers wrapped, eps={args.blob_eps}, beta={args.blob_beta}, "
              f"sigma mean {BL.sigma_stats(model):.5f}", flush=True)
    elif args.method == "clora":
        n = CL.wrap(model, beta=args.clora_beta)
        print(f"    [clora] {n} layers wrapped, beta={args.clora_beta}, "
              f"{sum(p.numel() for p in CL.ctx_params(model))} parameters in the contextual networks", flush=True)
    elif args.method == "bayesian_lora":
        n = BY.wrap(model, prior_sd=args.prior_sd, init_lambda=args.init_lambda, max_lambda=args.max_lambda,
                    init_inducing_sd=args.init_sd)
        print(f"    [bayesian_lora] {n} layers wrapped, rank {args.r}, dropout {dropout}", flush=True)
    else:
        n = len(names)
        print(f"    [lora] {n} layers, rank {args.r}, dropout {dropout}", flush=True)
    assert n == len(names), (n, len(names))
    return model


def set_sampling(model, args, on):
    """Weight samples on, or off (the posterior mean; plain LoRA without dropout). LoRA and Bayesian-LoRA sample in
    training mode, with LoRA dropout; the other methods have no dropout and stay in eval mode."""
    if args.method in ("lora", "bayesian_lora"):
        model.train(on)
    elif args.method == "blob":
        model.eval()
        BL.set_sampling(model, on)
    elif args.method == "clora":
        model.eval()
        CL.set_sampling(model, on)
    else:
        model.eval()
        set_mode(model, "sample" if on else "mean")


def posterior_kl(model, args):
    """The KL term of the main loss. BLoB has none there: its KL gets its own SGD step in train(). C-LoRA has its
    own loop and weighting (train_clora); here it is the KL of the last forward pass."""
    if args.method in ("lora", "blob"):
        return torch.zeros((), device=next(model.parameters()).device)
    if args.method == "clora":
        return CL.kl(model)
    return BY.kl(model) if args.method == "bayesian_lora" else kl_divergence(model)


def trainable_state(model):
    """The trainable parameters, and the buffers that training updates: the singular-vector estimates of the spectral
    normalisation in the flow of Bayesian-LoRA, without which a reloaded posterior is not the trained one."""
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    state.update({n: b.detach().cpu().clone() for n, b in model.named_buffers() if ".flow_sn_" in n})  # updated in place
    return state


def load_trainable(model, path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    want = set(trainable_state(model))
    assert set(state) == want, f"{path}: {len(set(state) ^ want)} parameter names differ from this model"
    model.load_state_dict(state, strict=False)
    print(f"    [load] {len(state)} tensors from {path}", flush=True)


def lambda_median(model, args=None):
    """Median over layers of the noise scale lambda (SketchLoRA and Bayesian-LoRA; NaN otherwise)."""
    if args is not None and args.method == "bayesian_lora":
        vals = BY.lambdas(model)
    else:
        vals = [layer.posterior.lambda_().item() for layer in pathwise_layers(model)]
    return float(np.median(vals)) if vals else float("nan")


# ---------------------------------------------------------------- training

def kl_factor(step, total, ml_frac, anneal_frac):
    ml, an = ml_frac * total, anneal_frac * total
    if step < ml:
        return 0.0
    return 1.0 if an <= 0 else min(1.0, (step - ml) / an)


def epoch_batches(data, bs, bucket):
    order = np.random.permutation(len(data))
    if bucket > 0:
        chunk = bucket * bs
        order = np.concatenate([sorted(order[i:i + chunk], key=lambda j: len(data[j][0]))
                                for i in range(0, len(order), chunk)]).astype(int)
    batches = [order[s:s + bs] for s in range(0, len(order), bs)]
    if bucket > 0:
        np.random.shuffle(batches)
    return batches


def collate(batch, pad_id):
    """Right-pad (ids, prompt length) rows; prompt and pad positions get label -100."""
    ml = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
    am = torch.zeros((len(batch), ml), dtype=torch.long)
    lb = torch.full((len(batch), ml), -100, dtype=torch.long)
    for i, (x, plen) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        am[i, :len(x)] = 1
        lb[i, plen:len(x)] = torch.tensor(x[plen:])
    return ids, am, lb


def train(model, tok, data, args, device, checkpoint=None):
    """`data` holds (token ids, prompt length) rows. checkpoint(step) is called every args.ckpt_every steps and at
    the last step."""
    if args.method == "clora":
        return train_clora(model, tok, data, args, device, checkpoint)
    sketch, blob = args.method == "sketchlora", args.method == "blob"

    def train_mode():
        model.train()
        if sketch:
            set_mode(model, "sample")
        elif blob:
            BL.set_sampling(model, True)

    train_mode()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    # The conditional KL of the full weight update has d_in * d_out terms per layer and depends on lambda only; its
    # gradient would dominate a joint norm clip and shrink every other gradient below Adam's epsilon. So lambda is
    # left out of the clip for SketchLoRA (the baselines keep the joint clip).
    clipped = [p for n, p in named if not (sketch and n.endswith("_lambda"))]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(data) / args.bs) * args.epochs
    last = min(args.max_steps, total) if args.max_steps else total
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    kl_coef = 1.0 / sum(len(x) - plen for x, plen in data)
    if blob:  # the official second optimiser: SGD on pi_i * KL after every likelihood step, linear warm-up and decay
        opt2 = torch.optim.SGD(params, lr=args.blob_kllr)
        warm = 0.06 * total
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: s / max(1.0, warm) if s < warm else
                                                   max(0.0, (total - s) / max(1.0, total - warm)))
        blob_m = BL.cycle_length(len(data), args.bs, args.blob_gamma)
        print(f"    [train] BLoB: KL by SGD lr {args.blob_kllr}, re-weighting cycle of {blob_m} steps", flush=True)
    print(f"    [train] {len(data)} rows, {total} steps, {sum(p.numel() for p in params)} trainable parameters, "
          f"KL coefficient {kl_coef:.3e}", flush=True)
    accum, step, skips, t0 = args.bs // args.micro_bs, 0, 0, time.time()
    for ep in range(args.epochs):
        run = {"ce": 0.0, "kl": 0.0, "n": 0}
        for batch_idx in epoch_batches(data, args.bs, args.bucket):
            opt.zero_grad(set_to_none=True)
            ok = True
            for m in range(0, len(batch_idx), args.micro_bs):
                ids, am, lb = collate([data[i] for i in batch_idx[m:m + args.micro_bs]], tok.pad_token_id)
                out = model(input_ids=ids.to(device), attention_mask=am.to(device), labels=lb.to(device))
                kl = posterior_kl(model, args)
                loss = out.loss + kl_factor(step, total, args.kl_ml_frac, args.kl_anneal_frac) * kl_coef * kl
                if not torch.isfinite(loss):
                    ok = False
                    break
                (loss / accum).backward()
                run["ce"] += float(out.loss.detach()); run["kl"] += float(kl.detach()); run["n"] += 1
            gnorm = torch.nn.utils.clip_grad_norm_(clipped, 1.0) if ok else torch.tensor(float("nan"))
            if not ok or not torch.isfinite(gnorm):  # a non-finite loss or gradient: skip the step
                skips += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
                if blob:
                    opt2.zero_grad(set_to_none=True)
                    (BL.kl(model) * BL.kl_weight(step + 1, blob_m)).backward()
                    opt2.step()
            sched.step(); step += 1
            if blob:
                sched2.step()
            if step % 100 == 0 or step == last:
                n = max(run["n"], 1)
                print(f"    ep {ep + 1}/{args.epochs} step {step}/{total} ce={run['ce'] / n:.4f} kl={run['kl'] / n:.3e} "
                      f"lr={sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f}s/step skips={skips} "
                      f"gnorm={float(gnorm):.3f} lambda median {lambda_median(model, args):.5f}"
                      + (f" sigma mean {BL.sigma_stats(model):.5f}" if blob else ""), flush=True)
                run = {"ce": 0.0, "kl": 0.0, "n": 0}
            if checkpoint and args.ckpt_every and (step % args.ckpt_every == 0 or step == last):
                checkpoint(step)
                train_mode()
            if step >= last:
                break
        if step >= last:
            break
    seconds = time.time() - t0
    return {"steps": step, "skips": skips, "seconds": round(seconds, 1), "s_per_step": round(seconds / max(step, 1), 3)}


def train_clora(model, tok, data, args, device, checkpoint=None):
    """The training loop of C-LoRA. From its official code: the loss of one forward pass is NLL + pi_i * 1e-6 * KL / 65,
    with the KL summed over the tokens of the forward pass; two optimisers on the same gradient, AdamW on the LoRA
    factors and plain SGD (linear warm-up over the first 6% of the steps, then linear decay) on the contextual
    networks. From the shared recipe: learning rate and cosine schedule of AdamW, batch size, and the gradient clip,
    which covers the AdamW step only (the official code has no clip; the SGD step is left unclipped)."""
    def train_mode():
        model.train()
        CL.set_sampling(model, True)

    train_mode()
    ctx = CL.ctx_params(model)
    ctx_ids = {id(p) for p in ctx}
    lora = [p for p in model.parameters() if p.requires_grad and id(p) not in ctx_ids]
    assert all(p.requires_grad for p in ctx)
    total = math.ceil(len(data) / args.bs) * args.epochs
    last = min(args.max_steps, total) if args.max_steps else total
    opt = torch.optim.AdamW(lora, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    opt2 = torch.optim.SGD(ctx, lr=args.clora_kllr)
    warm = 0.06 * total
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: s / max(1.0, warm) if s < warm else
                                               max(0.0, (total - s) / max(1.0, total - warm)))
    cycle = CL.cycle_length(len(data), args.bs, args.clora_gamma)
    print(f"    [train] {len(data)} rows, {total} steps, {sum(p.numel() for p in lora)} LoRA parameters by AdamW lr "
          f"{args.lr}, {sum(p.numel() for p in ctx)} contextual parameters by SGD lr {args.clora_kllr}, "
          f"KL re-weighting cycle of {cycle} steps, clip 1.0 on the LoRA parameters", flush=True)
    accum, step, skips, t0 = args.bs // args.micro_bs, 0, 0, time.time()
    for ep in range(args.epochs):
        run = {"ce": 0.0, "kl": 0.0, "n": 0}
        for batch_idx in epoch_batches(data, args.bs, args.bucket):
            opt.zero_grad(set_to_none=True)
            opt2.zero_grad(set_to_none=True)
            pi = CL.kl_weight(step + 1, cycle)
            ok = True
            for m in range(0, len(batch_idx), args.micro_bs):
                ids, am, lb = collate([data[i] for i in batch_idx[m:m + args.micro_bs]], tok.pad_token_id)
                out = model(input_ids=ids.to(device), attention_mask=am.to(device), labels=lb.to(device))
                kl = CL.kl(model)
                loss = out.loss + (kl * (pi * 1e-6 / 65)).float()
                if not torch.isfinite(loss):
                    ok = False
                    break
                (loss / accum).backward()
                run["ce"] += float(out.loss.detach()); run["kl"] += float(kl.detach()); run["n"] += 1
            gnorm = torch.nn.utils.clip_grad_norm_(lora, 1.0) if ok else torch.tensor(float("nan"))
            gn_ctx = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ctx])) if ok else gnorm
            if not ok or not torch.isfinite(gnorm) or not torch.isfinite(gn_ctx):
                skips += 1
            else:
                opt.step()
                opt2.step()
            sched.step(); sched2.step(); step += 1
            if step % 100 == 0 or step == last:
                n = max(run["n"], 1)
                print(f"    ep {ep + 1}/{args.epochs} step {step}/{total} ce={run['ce'] / n:.4f} kl={run['kl'] / n:.3e} "
                      f"pi={pi:.2e} lr={sched.get_last_lr()[0]:.2e} kllr={sched2.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / step:.2f}s/step skips={skips} gnorm={float(gnorm):.3f} "
                      f"ctx gnorm={float(gn_ctx):.3f} sigma mean {CL.sigma_stats(model):.5f}", flush=True)
                run = {"ce": 0.0, "kl": 0.0, "n": 0}
            if checkpoint and args.ckpt_every and (step % args.ckpt_every == 0 or step == last):
                checkpoint(step)
                train_mode()
            if step >= last:
                break
        if step >= last:
            break
    seconds = time.time() - t0
    return {"steps": step, "skips": skips, "seconds": round(seconds, 1), "s_per_step": round(seconds / max(step, 1), 3)}


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model, tok, D, name, split, device, args, n_mc=None):
    """Probabilities of the answer letters for the rows of a split of the data module D: of the posterior mean, shape
    (rows, classes), and of n_mc weight samples, shape (n_mc, rows, classes). Returns (y, p_mean, p_samples)."""
    n_mc = args.n_mc if n_mc is None else n_mc
    labels = torch.tensor(D.label_token_ids(tok), device=device)
    rows = D.rows(name, split)
    rows = rows[:args.rows] if args.rows else rows
    enc = [D.encode(tok, p) for p, _ in rows]
    y = np.array([c for _, c in rows])
    order = sorted(range(len(rows)), key=lambda i: -len(enc[i]))
    p_mean = torch.zeros(len(rows), D.N_LABELS, device=device)
    p_mc = torch.zeros(n_mc, len(rows), D.N_LABELS, device=device)

    def probs(ids, am):
        return model(input_ids=ids, attention_mask=am).logits[:, -1, labels].float().softmax(-1)

    for b in range(0, len(rows), args.eval_bs):
        idx = order[b:b + args.eval_bs]
        ml = max(len(enc[i]) for i in idx)  # left padding: the answer position is the last one
        ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros_like(ids)
        for j, i in enumerate(idx):
            ids[j, ml - len(enc[i]):] = torch.tensor(enc[i], device=device)
            am[j, ml - len(enc[i]):] = 1
        set_sampling(model, args, False)
        p_mean[idx] = probs(ids, am)
        set_sampling(model, args, True)
        for s in range(n_mc):
            p_mc[s, idx] = probs(ids, am)
    if hasattr(D, "n_options"):  # rows declare their own option list: probabilities over the declared options only
        n_opt = torch.tensor(D.n_options(name, split)[:len(rows)], device=device)
        keep = (torch.arange(D.N_LABELS, device=device)[None] < n_opt[:, None]).float()
        p_mean = p_mean * keep / (p_mean * keep).sum(-1, keepdim=True)
        p_mc = p_mc * keep / (p_mc * keep).sum(-1, keepdim=True)
    return y, p_mean.double().cpu().numpy(), p_mc.double().cpu().numpy()


@torch.no_grad()
def token_logp(model, data, pad_id, device, bs):
    """Log-probability of every reply token of the (token ids, prompt length) rows under teacher forcing, as one
    vector in a fixed order."""
    order = sorted(range(len(data)), key=lambda i: -len(data[i][0]))
    out = {}
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        ids, am, lb = collate([data[i] for i in idx], pad_id)
        ids, am, lb = ids.to(device), am.to(device), lb.to(device)
        logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, lb[:, 1:].clamp(min=0).unsqueeze(-1)).squeeze(-1)
        for j, i in enumerate(idx):
            out[i] = lp[j][lb[j, 1:] != -100].cpu()
    return torch.cat([out[i] for i in range(len(data))])


def scores(p_mean, p_mc, y):
    out = {"mean": M.summary(p_mean, y), "samples": M.summary(p_mc.mean(0), y)}
    return {k: {m: round(v, 4) for m, v in r.items()} for k, r in out.items()}


def selection_key(args):
    """Plain LoRA is selected on its deterministic pass, every sampling method on the average of its samples."""
    return "mean" if args.method == "lora" else "samples"


def best_step(curve_file, key="samples"):
    """The checkpoint with the lowest validation NLL; ties go to the earlier step."""
    rows = [json.loads(line) for line in open(curve_file)]
    assert rows, f"{curve_file} is empty: was the run trained with --ckpt_every?"
    return min(rows, key=lambda r: (r[key]["nll"], r["step"]))["step"]


def ensemble_steps(out, k, stride=2):
    """Checkpoint ensemble: k checkpoints of the run that are `stride` checkpoints apart. Every start is tried, and
    the window whose averaged posterior-mean prediction has the lowest validation NLL is taken."""
    files = {int(f[len("validation_step"):-len(".npz")]): os.path.join(out, f)
             for f in os.listdir(out) if f.startswith("validation_step") and f.endswith(".npz")}
    steps = sorted(files)
    assert len(steps) >= (k - 1) * stride + 1, f"{len(steps)} checkpoints in {out}: too few for an ensemble of {k}"
    p = {s: np.load(files[s]) for s in steps}
    best = None
    for i in range(len(steps) - (k - 1) * stride):
        window = steps[i:i + (k - 1) * stride + 1:stride]
        nll = M.summary(np.mean([p[s]["p_mean"] for s in window], 0), p[window[0]]["y"])["nll"]
        if best is None or nll < best[0]:
            best = (nll, window)
    return best[1]


def test(model, tok, D, args, device, curve_file, t0):
    name0, shift = TASKS[args.task][1:]
    if args.ensemble:
        paths = [os.path.join(args.out, f"step{s}.pt") for s in ensemble_steps(args.out, args.ensemble)]
    else:
        paths = [args.checkpoint or os.path.join(args.out, f"step{best_step(curve_file, selection_key(args))}.pt")]
    members = {}
    for path in paths:
        load_trainable(model, path)
        for name in (name0,) + shift:
            members.setdefault(name, []).append(predict(model, tok, D, name, "test", device, args,
                                                        n_mc=1 if args.ensemble else None))
    for name, runs in members.items():
        y = runs[0][0]
        if args.ensemble:  # the members are the posterior means of the checkpoints
            p_mc = np.stack([r[1] for r in runs])
            p_mean = p_mc.mean(0)
        else:
            _, p_mean, p_mc = runs[0]
        keep = ~D.overlap_mask(name)[:len(y)] if hasattr(D, "overlap_mask") else np.ones(len(y), dtype=bool)
        suffix = "_ensemble" if args.ensemble else ""
        np.savez_compressed(os.path.join(args.out, f"predictions_{name}{suffix}.npz"), p=p_mc, p_mean=p_mean, y=y, keep=keep)
        line = {"set": name, "rows": len(y), "clean_rows": int(keep.sum()),
                "clean": scores(p_mean[keep], p_mc[:, keep], y[keep]), "all": scores(p_mean, p_mc, y)}
        print(f"    [test] {json.dumps(line)}", flush=True)
    print("RESULT " + json.dumps({"checkpoints": paths, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    curve_file = os.path.join(args.out, "validation.jsonl")
    t0 = time.time()
    D, name0 = task_module(args), TASKS[args.task][1]
    model, tok = build(args, device)

    if args.test:
        assert args.task != "math", "the reasoning task is tested by generate.py"
        return test(model, tok, D, args, device, curve_file, t0)

    assert not os.path.exists(curve_file), f"{args.out} already holds a run: choose another --out"
    if args.task == "math":
        data, dropped = D.encode_pairs(tok, D.train_rows())
        val, _ = D.encode_pairs(tok, D.val_rows())
        val = val[:args.rows] if args.rows else val
        print(f"    [data] {name0}: {len(data)} training rows ({dropped} dropped, longer than {D.MAX_LEN} tokens), "
              f"mean {np.mean([len(x) for x, _ in data]):.0f} tokens; {len(val)} validation rows", flush=True)

        def validate(step):
            """NLL per reply token of the validation problems under teacher forcing: without sampling, and with the
            probability of every token averaged over n_mc weight samples (one sample per forward pass)."""
            set_sampling(model, args, False)
            mean = token_logp(model, val, tok.pad_token_id, device, args.eval_bs)
            set_sampling(model, args, True)
            mc = torch.stack([token_logp(model, val, tok.pad_token_id, device, args.eval_bs) for _ in range(args.n_mc)])
            mc = torch.logsumexp(mc, 0) - math.log(args.n_mc)
            return {"tokens": int(mean.numel()), "mean": {"nll": round(float(-mean.mean()), 4)},
                    "samples": {"nll": round(float(-mc.mean()), 4)}}
    else:
        data = D.build_train(tok, name0)
        print(f"    [data] {name0}: {len(data)} training rows, longest {max(len(x) for x, _ in data)} tokens, "
              f"mean {np.mean([len(x) for x, _ in data]):.0f}", flush=True)

        def validate(step):
            y, p_mean, p_mc = predict(model, tok, D, name0, "validation", device, args)
            np.savez_compressed(os.path.join(args.out, f"validation_step{step}.npz"), y=y, p_mean=p_mean)
            return scores(p_mean, p_mc, y)

    def checkpoint(step):
        """Save the trainable parameters and score the validation split. The random states are put back afterwards,
        so the scoring draws no samples from the training stream."""
        rng = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.save(trainable_state(model), os.path.join(args.out, f"step{step}.pt"))
        row = {"step": step, "lambda": round(lambda_median(model, args), 5), **validate(step)}
        with open(curve_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"    [ckpt] {json.dumps(row)}", flush=True)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])

    stats = train(model, tok, data, args, device, checkpoint=checkpoint)
    json.dump({"train": stats, "args": vars(args), "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(args.out, "train.json"), "w"), indent=1)
    print("RESULT " + json.dumps({"out": args.out, "best_step": best_step(curve_file, selection_key(args)), **stats}),
          flush=True)


if __name__ == "__main__":
    main()
