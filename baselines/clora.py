"""C-LoRA: contextual low-rank adaptation (Rahmati et al., NeurIPS 2025), as a baseline on PEFT LoRA layers. Port of the
official code, github.com/ahra99/c_lora, modelwrappers/c_lora.py, kept to the parts used by its Llama script
(scripts/ctx/ctx_all.sh: bayes_eps 0.05, bayes_beta 0.2, bayes_gamma 8, LoRA dropout 0):

  - every LoRA layer gets a small network on z = A x (one z per token):
        E(z) = Linear(64, 2 r^2)(ReLU(Linear(r, 64)(z))) = [E_m, E_g],  E_m and E_g are r x r matrices per token;
  - mean path, always on:        out += scaling * B (E_m z)
  - noise path, when sampling:   out += scaling * B (s * ((sigma * N(0, 1)) (z * r))),  sigma = sigmoid(E_g)^2,
    with random sign vectors r, s per token (flipout). The noise is drawn per token, so it depends on the input;
  - KL(N(E_m, sigma^2) || N(0, beta^2)), beta = 0.2, summed over layers, tokens (padding included) and entries, of
    the last forward pass. It depends on the data, so it is part of the loss of that forward pass (train.train_clora).

The official stabiliser (1e-6) and float64 are kept in the KL.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextualE(nn.Module):
    def __init__(self, r, device=None, dtype=None):
        super().__init__()
        self.e1 = nn.Linear(r, 64, device=device, dtype=dtype)
        self.e2 = nn.Linear(64, 2 * r * r, device=device, dtype=dtype)

    def forward(self, z):
        return self.e2(F.relu(self.e1(z)))


def _forward(self, x, *args, **kwargs):
    previous_dtype = x.dtype
    result = self.base_layer(x, *args, **kwargs)
    self.E_m, self.E_g = {}, {}
    for name in self.active_adapters:
        if name not in self.lora_A.keys():
            continue
        lora_a, lora_b, r = self.lora_A[name], self.lora_B[name], self.r[name]
        dropout, scaling = self.lora_dropout[name], self.scaling[name]
        z = lora_a(dropout(x.to(lora_a.weight.dtype)))  # (rows, tokens, r)
        e = self.lora_E[name](z)
        e_m, e_g = e[..., :r * r], torch.sigmoid(e[..., r * r:])
        self.E_m[name], self.E_g[name] = e_m, e_g
        mean = torch.matmul(e_m.reshape(*z.shape[:-1], r, r), z.unsqueeze(-1)).squeeze(-1)
        result = result + (lora_b(mean) * scaling).to(result.dtype)
        if self.clorasample:
            r_e = torch.empty_like(z).uniform_(-1, 1).sign()
            s_e = torch.empty_like(z).uniform_(-1, 1).sign()
            noise_e = (e_g ** 2 * torch.randn_like(e_g)).reshape(*z.shape[:-1], r, r)
            noise = torch.matmul(noise_e, (z * r_e).unsqueeze(-1)).squeeze(-1)
            result = result + (((noise * s_e) @ lora_b.weight.transpose(0, 1)) * scaling).to(result.dtype)
    return result.to(previous_dtype)


def _layers(model):
    return [m for m in model.modules() if hasattr(m, "lora_E")]


def wrap(model, beta=0.2):
    """Add the contextual network to every PEFT LoRA linear layer of `model` and replace its forward. Returns the
    number of layers."""
    from peft.tuners.lora import Linear, LoraLayer
    count = 0
    for module in model.modules():
        if not (isinstance(module, LoraLayer) and isinstance(module, Linear)):
            continue
        module.lora_E = nn.ModuleDict()
        for name in module.active_adapters:
            a = module.lora_A[name].weight
            module.lora_E[name] = ContextualE(module.r[name], device=a.device, dtype=a.dtype)
        module.bayes_beta, module.clorasample = beta, True
        module.E_m, module.E_g = {}, {}
        module.forward = _forward.__get__(module, module.__class__)
        count += 1
    return count


def set_sampling(model, on):
    for m in _layers(model):
        m.clorasample = on


def ctx_params(model):
    """The parameters of the contextual networks: the official code trains them with their own SGD optimiser."""
    return [p for m in _layers(model) for p in m.lora_E.parameters()]


def kl(model):
    """KL of the last forward pass, summed over layers, tokens and entries, in float64 with the official stabiliser."""
    total, eps = 0.0, 1e-6
    for m in _layers(model):
        for name in m.E_m:
            sigma = (m.E_g[name] ** 2).to(torch.float64)
            mu = m.E_m[name].to(torch.float64)
            total = total + (math.log(m.bayes_beta + eps) - torch.log(sigma + eps)
                             + (sigma ** 2 + mu ** 2) / (2 * m.bayes_beta ** 2 + eps) - 0.5).sum()
    return total


def cycle_length(n_train, batch_size, gamma=8.0):
    """M of the official KL re-weighting: int(100 N^(pi/gamma) / (N / number of batches) / batch size)."""
    return max(1, int(100 * n_train ** (math.pi / gamma) / batch_size / batch_size))


def kl_weight(step, m):
    """pi_i of the official re-weighting for the 1-based optimiser step `step`."""
    i = m if step % m == 0 else step % m
    return 2 ** i / (2 ** (m + 1) - 1)


def sigma_stats(model):
    """Mean of sigma = sigmoid(E_g)^2 over the tokens of the last forward pass and over layers."""
    vals = [float((m.E_g[n].float() ** 2).mean()) for m in _layers(model) for n in m.E_g]
    return float(sum(vals) / max(len(vals), 1))
