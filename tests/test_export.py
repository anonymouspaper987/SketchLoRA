"""End-to-end check on CPU with a tiny random model (no download): train a few steps, export the samples as LoRA
adapters, load them with PEFT and compare with the forward pass of this repository.

    python tests/test_export.py
"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

import export_adapters as E
import train as T
from sketchlora.posterior import bank_samples, pathwise_layers, pick_sample, release_bank, set_mode


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      max_position_embeddings=64)
    return LlamaForCausalLM(cfg)


def arguments(out):
    return T.parse_args(["--out", out, "--targets", "q_proj", "v_proj", "--inducing", "3", "--sketch_rank", "4",
                         "--init_lambda", "0.02", "--bs", "4", "--micro_bs", "2", "--epochs", "1", "--lr", "1e-2",
                         "--ckpt_every", "2", "--bucket", "0"])


def test_train_export_and_load_with_peft():
    from peft import PeftModel
    with tempfile.TemporaryDirectory() as tmp:
        args = arguments(tmp)
        T.seed_everything(0)
        model = T.wrap(tiny_model(), args)
        assert len(list(pathwise_layers(model))) == 4

        # a few training steps on random rows: (token ids, prompt length); the last token is the answer
        tok = types.SimpleNamespace(pad_token_id=0)
        rows = [(torch.randint(1, 64, (int(n),)).tolist(), int(n) - 1) for n in torch.randint(5, 12, (16,))]
        before = {k: v.clone() for k, v in T.trainable_state(model).items()}
        saved = []
        stats = T.train(model, tok, rows, args, torch.device("cpu"), checkpoint=saved.append)
        after = T.trainable_state(model)
        assert stats["steps"] == 4 and stats["skips"] == 0 and saved == [2, 4]
        assert all(torch.isfinite(v).all() for v in after.values())
        assert any((after[k] - before[k]).abs().max() > 0 for k in after if k.endswith("inducing_mean"))

        # export, then compare every sample with the same sample in this repository's forward pass
        model.eval()
        set_mode(model, "mean")
        n = 3
        info = E.export(model, tmp, n, "tiny", seed=5)
        assert info["rank"] == 3 + 4 and info["mean_rank"] == 3 and info["factor_relative_error_max"] < 1e-4
        ids = torch.randint(1, 64, (2, 9))
        with torch.no_grad():
            bank_samples(model, n, generator=torch.Generator().manual_seed(5))  # the same seed: the same samples
            ours = []
            for i in list(range(n)) + ["mean"]:
                pick_sample(model, i)
                ours.append(model(input_ids=ids).logits)
            release_bank(model)
            assert (ours[0] - ours[1]).abs().max() > 1e-4  # two samples differ
            for i, folder in enumerate([f"sample_{j:02d}" for j in range(n)] + ["mean"]):
                base = tiny_model()  # the plain base model: no code of this repository below
                peft_model = PeftModel.from_pretrained(base, os.path.join(tmp, folder)).eval()
                theirs = peft_model(input_ids=ids).logits
                assert (theirs - ours[i]).abs().max() < 1e-4 * ours[i].abs().max(), folder
                if folder != "mean":  # the adapter does change the base model
                    assert (theirs - tiny_model()(input_ids=ids).logits).abs().max() > 1e-4


def test_safetensors_checkpoint():
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as tmp:
        args = arguments(tmp)
        T.seed_everything(0)
        model = T.wrap(tiny_model(), args)
        state = {k: v + 0.5 for k, v in T.trainable_state(model).items()}
        path = os.path.join(tmp, "posterior.safetensors")
        save_file(state, path)
        T.load_trainable(model, path)
        after = T.trainable_state(model)
        assert all(torch.equal(after[k], state[k]) for k in state)


if __name__ == "__main__":
    test_train_export_and_load_with_peft()
    test_safetensors_checkpoint()
    print("RESULT all checks passed")
