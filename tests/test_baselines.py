"""Checks of the baselines and of the shared training loop on CPU with a tiny random model (no download).

    python tests/test_baselines.py
"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

import train as T


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      max_position_embeddings=64)
    return LlamaForCausalLM(cfg)


def arguments(out, method):
    return T.parse_args(["--out", out, "--method", method, "--targets", "q_proj", "v_proj", "--inducing", "3",
                         "--sketch_rank", "4", "--r", "4", "--bs", "4", "--micro_bs", "2", "--epochs", "1",
                         "--lr", "1e-2", "--ckpt_every", "2", "--bucket", "0"])


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def check(method):
    with tempfile.TemporaryDirectory() as tmp:
        args = arguments(tmp, method)
        assert args.init_lambda == (1e-3 if method == "bayesian_lora" else 2e-3)
        T.seed_everything(0)
        model = T.wrap(tiny_model(), args)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert names and not any(n.endswith(("q_proj.weight", "v_proj.weight", "base_layer.weight")) for n in names)
        ids = torch.randint(1, 64, (2, 9))

        # at the start the posterior mean is the base model: every method starts from a zero update
        T.set_sampling(model, args, False)
        assert (logits(model, ids) - tiny_model()(input_ids=ids).logits).abs().max() < 1e-5, method

        tok = types.SimpleNamespace(pad_token_id=0)
        rows = [(torch.randint(1, 64, (int(n),)).tolist(), int(n) - 1) for n in torch.randint(5, 12, (16,))]
        before = {k: v.clone() for k, v in T.trainable_state(model).items()}
        saved = []
        stats = T.train(model, tok, rows, args, torch.device("cpu"), checkpoint=saved.append)
        after = T.trainable_state(model)
        assert stats["steps"] == 4 and stats["skips"] == 0 and saved == [2, 4], (method, stats, saved)
        assert all(torch.isfinite(v).all() for v in after.values()), method
        moved = sorted({k.split(".")[-1] if "lora_" not in k else k[k.index("lora_"):].split(".")[0]
                        for k in after if (after[k] - before[k]).abs().max() > 0})
        assert moved, method

        # without sampling two passes agree and differ from the base model; with sampling they differ from each other
        T.set_sampling(model, args, False)
        a, b = logits(model, ids), logits(model, ids)
        assert torch.equal(a, b), method
        assert (a - tiny_model()(input_ids=ids).logits).abs().max() > 1e-6, method
        T.set_sampling(model, args, True)
        c, d = logits(model, ids), logits(model, ids)
        assert (c - d).abs().max() > 1e-7, method
        kl = T.posterior_kl(model, args)
        assert torch.isfinite(kl), method

        # a checkpoint restores the posterior mean exactly
        path = os.path.join(tmp, "state.pt")
        torch.save(after, path)
        T.seed_everything(1)
        other = T.wrap(tiny_model(), arguments(tmp, method))
        T.load_trainable(other, path)
        T.set_sampling(other, args, False)
        assert torch.equal(logits(other, ids), a), method
        print(f"OK {method}: {len(names)} trainable tensors, moved {moved}, KL {float(kl):.3e}")


def test_methods():
    for method in T.METHODS:
        check(method)


def test_step_selection():
    with tempfile.TemporaryDirectory() as tmp:
        import json
        import numpy as np
        curve = os.path.join(tmp, "validation.jsonl")
        rows = [(2, 0.9, 0.5), (4, 0.7, 0.6), (6, 0.8, 0.4), (8, 0.7, 0.4), (10, 0.95, 0.9)]
        with open(curve, "w") as f:
            for step, mean, samples in rows:
                f.write(json.dumps({"step": step, "mean": {"nll": mean}, "samples": {"nll": samples}}) + "\n")
        assert T.best_step(curve, "mean") == 4 and T.best_step(curve, "samples") == 6  # ties go to the earlier step
        y = np.zeros(8, dtype=int)
        for step, good in [(2, 0.5), (4, 0.6), (6, 0.9), (8, 0.6), (10, 0.9), (12, 0.2), (14, 0.9)]:
            p = np.full((8, 2), 1 - good); p[:, 0] = good
            np.savez(os.path.join(tmp, f"validation_step{step}.npz"), y=y, p_mean=p)
        assert T.ensemble_steps(tmp, 3) == [6, 10, 14]
    print("OK step selection and ensemble window")


if __name__ == "__main__":
    test_methods()
    test_step_selection()
    print("RESULT all checks passed")
