"""Fine-tune a causal language model with SketchLoRA on MMLU-Pro, and test it.

Train. The trainable parameters are saved every --ckpt_every steps, and the validation split is scored each time:

    python train.py --out runs/qwen9b_seed1 --seed 1

Test the checkpoint with the lowest validation NLL on MMLU-Pro and on the two shift sets:

    python train.py --out runs/qwen9b_seed1 --seed 1 --test

The defaults are the settings of the paper for Qwen3.5-9B. Recipe: AdamW, cosine schedule, one weight sample per
sequence in every forward pass, KL divided by the number of answer tokens, no KL for the first 20% of the steps.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from evaluation import metrics as M
from sketchlora import data as D
from sketchlora.posterior import kl_divergence, pathwise_layers, set_mode, wrap_linears

TASK, SHIFT = "MMLU-Pro", ("MMLU-Pro-heldout", "SuperGPQA")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder of this run: checkpoints, validation scores, predictions")
    ap.add_argument("--test", action="store_true", help="no training: test a checkpoint of this run")
    ap.add_argument("--checkpoint", default="", help="with --test: a .pt file saved by this script or a released .safetensors file; default: the step "
                    "with the lowest validation NLL")
    # model
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj", "in_proj_qkv"],
                    help="names of the linear layers to adapt (Gemma: q_proj v_proj)")
    ap.add_argument("--scope", default="auto", help="adapt only layers whose name contains this; auto = the "
                    "language model of a multimodal checkpoint, everything otherwise")
    ap.add_argument("--attn", default="flash_attention_2", choices=("sdpa", "flash_attention_2"))
    # posterior
    ap.add_argument("--sides", default="input", choices=("input", "both"))
    ap.add_argument("--inducing", type=int, default=8, help="M, the number of inducing inputs")
    ap.add_argument("--sketch_rank", type=int, default=32, help="k, the rank of the sketch")
    ap.add_argument("--prior_path", default="sketch", choices=("sketch", "dense"),
                    help="dense: the original Matheron rule with a dense noise matrix (ablation)")
    ap.add_argument("--prior_sd", type=float, default=1.0)
    ap.add_argument("--init_sd", type=float, default=1e-3)
    ap.add_argument("--init_lambda", type=float, default=2e-3, help="3e-3 for Qwen3.6-27B and Gemma-4-31B")
    ap.add_argument("--max_lambda", type=float, default=0.03)
    # training
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=4, help="rows per forward pass; gradients are accumulated")
    ap.add_argument("--bucket", type=int, default=50, help="rows of similar length share a batch")
    ap.add_argument("--kl_ml_frac", type=float, default=0.2, help="share of the steps without the KL term")
    ap.add_argument("--kl_anneal_frac", type=float, default=0.3, help="share of the steps over which it rises to 1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt_every", type=int, default=180)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (for a quick trial)")
    # evaluation
    ap.add_argument("--n_mc", type=int, default=16, help="weight samples per row at evaluation")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--rows", type=int, default=0, help="evaluate on the first rows only (for a quick trial)")
    return ap.parse_args(argv)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- model

def build(args, device):
    """The frozen base model with a SketchLoRA posterior on every target layer, and its tokenizer."""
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
    model = wrap(base, args).to(device)
    model.config.use_cache = False
    return model, tok


def target_names(base, args):
    names = [n for n, m in base.named_modules() if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in args.targets]
    if args.scope == "auto":
        args.scope = "language_model.layers" if any("language_model.layers" in n for n in names) else ""
    names = [n for n in names if args.scope in n]
    assert names, "no target layer found"
    return names


def wrap(base, args):
    """Freeze `base` and put a posterior over the weight update of every target layer."""
    names = target_names(base, args)
    base.requires_grad_(False)
    n = wrap_linears(base, args.targets, scope=args.scope, prior_path=args.prior_path, sides=args.sides,
                     inducing_rows=args.inducing, inducing_cols=args.inducing, sketch_rank=args.sketch_rank,
                     prior_sd=args.prior_sd, sqrt_width_scaling=False, init_lambda=args.init_lambda,
                     max_lambda=args.max_lambda, init_inducing_sd=args.init_sd)
    assert n == len(names), (n, len(names))
    print(f"    [sketchlora] {n} layers wrapped, sides={args.sides}, M={args.inducing}, k={args.sketch_rank}", flush=True)
    return base


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    want = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(state) == want, f"{path}: {len(set(state) ^ want)} parameter names differ from this model"
    model.load_state_dict(state, strict=False)
    print(f"    [load] {len(state)} tensors from {path}", flush=True)


def lambda_median(model):
    return float(np.median([layer.posterior.lambda_().item() for layer in pathwise_layers(model)]))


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
    def train_mode():
        model.train()
        set_mode(model, "sample")

    train_mode()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    # The conditional KL of the full weight update has d_in * d_out terms per layer and depends on lambda only; its
    # gradient would dominate a joint norm clip and shrink every other gradient below Adam's epsilon. So lambda is
    # left out of the clip.
    clipped = [p for n, p in named if not n.endswith("_lambda")]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(data) / args.bs) * args.epochs
    last = min(args.max_steps, total) if args.max_steps else total
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    kl_coef = 1.0 / sum(len(x) - plen for x, plen in data)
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
                kl = kl_divergence(model)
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
            sched.step(); step += 1
            if step % 100 == 0 or step == last:
                n = max(run["n"], 1)
                print(f"    ep {ep + 1}/{args.epochs} step {step}/{total} ce={run['ce'] / n:.4f} kl={run['kl'] / n:.3e} "
                      f"lr={sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f}s/step skips={skips} "
                      f"gnorm={float(gnorm):.3f} lambda median {lambda_median(model):.5f}", flush=True)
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
def predict(model, tok, rows, device, args):
    """Probabilities of the answer letters for `rows` = [(prompt, class index)]: of the posterior mean, shape
    (rows, classes), and of args.n_mc weight samples, shape (n_mc, rows, classes). Every row of every pass draws
    its own weight sample. Returns (y, p_mean, p_samples)."""
    labels = torch.tensor(D.label_token_ids(tok), device=device)
    enc = [D.encode(tok, p) for p, _ in rows]
    y = np.array([c for _, c in rows])
    order = sorted(range(len(rows)), key=lambda i: -len(enc[i]))
    p_mean = torch.zeros(len(rows), D.N_LABELS, device=device)
    p_mc = torch.zeros(args.n_mc, len(rows), D.N_LABELS, device=device)

    def probs(ids, am):
        return model(input_ids=ids, attention_mask=am).logits[:, -1, labels].float().softmax(-1)

    model.eval()
    for b in range(0, len(rows), args.eval_bs):
        idx = order[b:b + args.eval_bs]
        ml = max(len(enc[i]) for i in idx)  # left padding: the answer position is the last one
        ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros_like(ids)
        for j, i in enumerate(idx):
            ids[j, ml - len(enc[i]):] = torch.tensor(enc[i], device=device)
            am[j, ml - len(enc[i]):] = 1
        set_mode(model, "mean")
        p_mean[idx] = probs(ids, am)
        set_mode(model, "sample")
        for s in range(args.n_mc):
            p_mc[s, idx] = probs(ids, am)
    return y, p_mean.double().cpu().numpy(), p_mc.double().cpu().numpy()


def scores(p_mean, p_mc, y):
    out = {"mean": M.summary(p_mean, y), "samples": M.summary(p_mc.mean(0), y)}
    return {k: {m: round(v, 4) for m, v in r.items()} for k, r in out.items()}


def best_step(curve_file):
    """The checkpoint with the lowest validation NLL of the sample average; ties go to the earlier step."""
    rows = [json.loads(line) for line in open(curve_file)]
    assert rows, f"{curve_file} is empty: was the run trained with --ckpt_every?"
    return min(rows, key=lambda r: (r["samples"]["nll"], r["step"]))["step"]


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    curve_file = os.path.join(args.out, "validation.jsonl")
    t0 = time.time()
    model, tok = build(args, device)

    if args.test:
        path = args.checkpoint or os.path.join(args.out, f"step{best_step(curve_file)}.pt")
        load_trainable(model, path)
        for name in (TASK,) + SHIFT:
            rows = D.rows(name, "test")
            keep = ~D.overlap_mask(name)
            if args.rows:
                rows, keep = rows[:args.rows], keep[:args.rows]
            y, p_mean, p_mc = predict(model, tok, rows, device, args)
            np.savez_compressed(os.path.join(args.out, f"predictions_{name}.npz"), p=p_mc, p_mean=p_mean, y=y, keep=keep)
            line = {"set": name, "rows": len(y), "clean_rows": int(keep.sum()),
                    "clean": scores(p_mean[keep], p_mc[:, keep], y[keep]), "all": scores(p_mean, p_mc, y)}
            print(f"    [test] {json.dumps(line)}", flush=True)
        print("RESULT " + json.dumps({"checkpoint": path, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        return

    assert not os.path.exists(curve_file), f"{args.out} already holds a run: choose another --out"
    data = D.build_train(tok, TASK)
    print(f"    [data] {TASK}: {len(data)} training rows, longest {max(len(x) for x, _ in data)} tokens, "
          f"mean {np.mean([len(x) for x, _ in data]):.0f}", flush=True)
    val_rows = D.rows(TASK, "validation")
    val_rows = val_rows[:args.rows] if args.rows else val_rows

    def checkpoint(step):
        """Save the trainable parameters and score the validation split. The random states are put back afterwards,
        so the scoring draws no samples from the training stream."""
        rng = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.save(trainable_state(model), os.path.join(args.out, f"step{step}.pt"))
        y, p_mean, p_mc = predict(model, tok, val_rows, device, args)
        row = {"step": step, "lambda": round(lambda_median(model), 5), **scores(p_mean, p_mc, y)}
        with open(curve_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"    [ckpt] {json.dumps(row)}", flush=True)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])

    stats = train(model, tok, data, args, device, checkpoint=checkpoint)
    json.dump({"train": stats, "args": vars(args), "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(args.out, "train.json"), "w"), indent=1)
    print("RESULT " + json.dumps({"out": args.out, "best_step": best_step(curve_file), **stats}), flush=True)


if __name__ == "__main__":
    main()
