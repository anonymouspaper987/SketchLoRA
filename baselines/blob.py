"""BLoB: Bayesian Low-Rank Adaptation by Backpropagation (Wang et al., NeurIPS 2024), as a baseline on PEFT LoRA
layers. Port of the official code (modelwrappers/blob.py of the bayesian-peft repository), kept to the parts used by
its Llama scripts (scripts/blob/blob-llama-all-single-gpu.sh):

  - the LoRA factor A gets a mean-field Gaussian posterior N(A, sigma^2), sigma = rho^2, rho ~ U(eps / sqrt(2), eps)
    at the start (eps = 0.05); B stays a point estimate;
  - a forward pass adds, to the usual LoRA output, scaling * (((x * r) @ noise^T) * s) @ B^T with one
    noise = sigma * N(0, 1) per forward and random sign vectors r, s per token (flipout);
  - KL(q(A) || N(0, beta^2)), beta = 0.2, summed over all layers. It is not part of the main loss: after the Adam step
    on the likelihood, a separate SGD step (lr 0.01, linear warm-up and decay) is taken on pi_i * KL, with the
    re-weighting pi_i = 2^i / (2^(M+1) - 1), i cycling over 1..M, M = int(100 * N^(pi / gamma) / batch size)
    ("klreweighting" with "datasetrescaling", gamma = 8).

What differs from the official scripts is the shared recipe of this repository, the same as for every other method
(train.py): learning rate, batch size, cosine schedule, gradient clip on the likelihood step, rank and alpha, target
layers, and 16 samples at evaluation (official: 10). LoRA dropout is 0, as in the official scripts.
"""
import math

import torch
import torch.nn as nn


def _forward(self, x, *args, **kwargs):
    previous_dtype = x.dtype
    result = self.base_layer(x, *args, **kwargs)
    for name in self.active_adapters:
        if name not in self.lora_A.keys():
            continue
        lora_a, lora_b = self.lora_A[name], self.lora_B[name]
        dropout, scaling = self.lora_dropout[name], self.scaling[name]
        xa = x.to(lora_a.weight.dtype)
        result = result + (lora_b(lora_a(dropout(xa))) * scaling).to(result.dtype)
        if self.blobsample:
            sigma = self.lora_A_rho[name] ** 2
            r_a = torch.empty(xa.shape[:-1] + (self.in_features,), device=xa.device, dtype=xa.dtype).uniform_(-1, 1).sign()
            s_a = torch.empty(xa.shape[:-1] + (self.r[name],), device=xa.device, dtype=xa.dtype).uniform_(-1, 1).sign()
            noise_a = sigma * torch.randn_like(lora_a.weight)
            noise = (((dropout(xa) * r_a) @ noise_a.transpose(0, 1)) * s_a) @ lora_b.weight.transpose(0, 1)
            result = result + (noise * scaling).to(result.dtype)
    return result.to(previous_dtype)


def _layers(model):
    return [m for m in model.modules() if hasattr(m, "lora_A_rho")]


def wrap(model, eps=0.05, beta=0.2):
    """Add rho to every PEFT LoRA linear layer of `model` and replace its forward. Returns the number of layers."""
    from peft.tuners.lora import Linear, LoraLayer
    count = 0
    for module in model.modules():
        if not (isinstance(module, LoraLayer) and isinstance(module, Linear)):
            continue
        module.lora_A_rho = nn.ParameterDict()
        for name in module.active_adapters:
            a = module.lora_A[name].weight
            rho = nn.Parameter(a.new_zeros(module.r[name], module.in_features))
            nn.init.uniform_(rho, eps / math.sqrt(2), eps)
            module.lora_A_rho[name] = rho
        module.bayes_beta, module.blobsample = beta, True
        module.forward = _forward.__get__(module, module.__class__)
        count += 1
    return count


def set_sampling(model, on):
    for m in _layers(model):
        m.blobsample = on


def kl(model):
    """Sum over layers of KL(N(A, sigma^2) || N(0, beta^2)), in float64 with the official stabiliser."""
    total, eps = 0.0, 1e-6
    for m in _layers(model):
        for name in m.active_adapters:
            sigma = (m.lora_A_rho[name] ** 2).to(torch.float64)
            mu = m.lora_A[name].weight.to(torch.float64)
            total = total + (math.log(m.bayes_beta + eps) - torch.log(sigma + eps)
                             + (sigma ** 2 + mu ** 2) / (2 * m.bayes_beta ** 2 + eps) - 0.5).sum()
    return total


def cycle_length(n_train, batch_size, gamma=8.0):
    return int(100 * n_train ** (math.pi / gamma) / batch_size)


def kl_weight(step, m):
    """pi_i of the official re-weighting for the 1-based optimiser step `step`."""
    i = m if step % m == 0 else step % m
    return 2 ** i / (2 ** (m + 1) - 1)


def sigma_stats(model):
    vals = [float((m.lora_A_rho[n] ** 2).mean()) for m in _layers(model) for n in m.active_adapters]
    return float(sum(vals) / max(len(vals), 1))
