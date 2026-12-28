"""SketchLoRA: a pathwise inducing-weight posterior over the full weight update dW of a linear layer.

Matheron's rule for inducing weights (Ritter et al., 2021) draws a dense d_out x d_in prior sample E1 and corrects
it towards the inducing weights U. Here E1 is replaced by a rank-k sketch G1 G2 / sqrt(k) and the correction is
kept as it is. One draw is then a low-rank matrix, i.e. a LoRA, that is shared by every token of a sequence:

    both sides:  dW = Z_r^T K Z_c + s G1 G2,   K = sigma Psi_r^-1 (U - lambda U_bar) Psi_c^-1
    input side:  dW =       C Z_c + s G1 G2,   C = sigma         (U - lambda U_bar) Psi_c^-1
    s = sigma lambda / sqrt(k),  Psi = Z Z^T + D^2,  U_bar = value of the prior path at the inducing positions

The conditional mean and covariance of dW given U equal those of the dense rule for every k; only higher moments
differ (excess kurtosis of a linear readout at most 6 / k). `prior_path="dense"` gives the original rule and is the
reference in the tests.

U is whitened as in Bayesian-LoRA: U = L_r V L_c^T (input side: U = V L_c^T) with L L^T = Psi, a
standard normal prior over V and a diagonal Gaussian q(V).
"""
import math
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inverse_softplus(x: float) -> float:
    return math.log(math.expm1(x))


def _cholesky(a: torch.Tensor) -> torch.Tensor:
    chol, info = torch.linalg.cholesky_ex(a)
    jitter = 1e-8
    while bool(info.any()):
        chol, info = torch.linalg.cholesky_ex(a + jitter * torch.eye(a.shape[-1], dtype=a.dtype, device=a.device))
        jitter *= 10
        if jitter > 1e-2:
            raise RuntimeError("Cholesky of Z Z^T + D^2 failed")
    return chol


def _solve_left(m: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """Psi^-1 m for a batch m of shape (n, M, *)."""
    return torch.cholesky_solve(m, chol.expand(m.shape[0], -1, -1))


def _solve_right(m: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """m Psi^-1 for a batch m of shape (n, *, M)."""
    return _solve_left(m.transpose(1, 2), chol).transpose(1, 2)


@dataclass
class WeightSample:
    """n draws of dW in factored form. `core` is K (n, M_out, M_in) or C (n, d_out, M_in). The prior path is
    `scale * g1 @ g2` (sketch), `scale * e1` (dense) or absent (posterior mean of dW given U)."""

    core: torch.Tensor
    scale: Optional[torch.Tensor] = None
    g1: Optional[torch.Tensor] = None
    g2: Optional[torch.Tensor] = None
    e1: Optional[torch.Tensor] = None

    @property
    def n(self) -> int:
        return self.core.shape[0]


class PathwiseInducing(nn.Module):
    """Posterior over dW (out_features x in_features) with inducing weights on both sides or on the input side.

    Args:
        inducing_rows / inducing_cols: M_out / M_in. `inducing_rows` is unused for `sides="input"`.
        sketch_rank: k, the rank of the prior path.
        sides: "both" (inducing matrix M_out x M_in) or "input" (inducing matrix d_out x M_in).
        prior_sd: prior standard deviation sigma of an entry of dW, divided by sqrt(in_features) if
            `sqrt_width_scaling`.
    """

    def __init__(self, in_features: int, out_features: int, inducing_rows: int = 16, inducing_cols: int = 16,
                 sketch_rank: int = 32, sides: str = "both", prior_sd: float = 1.0, sqrt_width_scaling: bool = True,
                 init_lambda: float = 1e-3, max_lambda: float = 0.03, init_inducing_sd: float = 1e-3,
                 max_inducing_sd: float = 1.0, init_d: float = 1e-3, correction: bool = True):
        super().__init__()
        if sides not in ("both", "input"):
            raise ValueError(f"sides must be 'both' or 'input', got {sides!r}")
        if init_lambda > max_lambda:
            raise ValueError("init_lambda must not exceed max_lambda")
        self.in_features, self.out_features = in_features, out_features
        self.inducing_rows, self.inducing_cols = inducing_rows, inducing_cols
        self.sketch_rank, self.sides = sketch_rank, sides
        # correction=False drops the Matheron term -lambda * U_bar: dW = mean + isotropic full-rank noise. This is
        # the control for "is it the inducing structure or just noise"; it is not a sample of the posterior.
        self.correction = correction
        self.prior_sd = prior_sd / math.sqrt(in_features) if sqrt_width_scaling else prior_sd
        self.max_lambda, self.max_inducing_sd = max_lambda, max_inducing_sd

        # 1D instead of a scalar
        self._lambda = nn.Parameter(torch.tensor([_inverse_softplus(init_lambda)]))
        self.z_col = nn.Parameter(torch.randn(inducing_cols, in_features) * inducing_cols**-0.5)
        self._d_col = nn.Parameter(torch.full((inducing_cols,), _inverse_softplus(init_d)))
        if sides == "both":
            self.z_row = nn.Parameter(torch.randn(inducing_rows, out_features) * inducing_rows**-0.5)
            self._d_row = nn.Parameter(torch.full((inducing_rows,), _inverse_softplus(init_d)))
            u_shape = (inducing_rows, inducing_cols)
        else:
            u_shape = (out_features, inducing_cols)
        # q(V) = N(inducing_mean, inducing_sd^2); the zero mean makes the mean of dW zero at the start
        self.inducing_mean = nn.Parameter(torch.zeros(u_shape))
        self._inducing_sd = nn.Parameter(torch.full(u_shape, _inverse_softplus(init_inducing_sd)))
        self._noise_shape = None  # see set_noise_shape(); None = isotropic prior path
        self._var_dirs = None     # see set_variance_directions(dense=False): (d_in, k) orthonormal columns V'

    def set_noise_shape(self, basis: torch.Tensor, root: torch.Tensor, mult: float = 1.0) -> None:
        """Input side only, sampling only. The prior path becomes s G1 (G2 R), R = Q diag(root) Q^T, and lambda is
        multiplied by `mult` in the noise terms. Nothing else changes: Z_c, Psi_c and therefore the mean of dW
        given U are those of the trained model, so a trained checkpoint keeps its posterior mean exactly. The
        draw is
            dW = sigma V L_c^T Psi_c^-1 Z_c + sigma lambda' [W_bar R (I - Z_c^T Psi_c^-1 Z_c) - E D Psi_c^-1 Z_c],
        i.e. q(dW | U) = N(mean(U), sigma^2 lambda'^2 (I - Pi)^T R^2 (I - Pi)) per row. With root = 0 on the
        directions the training inputs occupy and 1 elsewhere, this is the conditional of the identity prior given
        extra inducing directions whose inducing weights are fixed at the posterior mean; a smooth root is the soft
        form of it. This is exact when the zero directions are orthogonal to the rows of Z_c (otherwise up to their
        overlap with Z_c): set_variance_directions builds that case. `root` may contain zeros. Fixed tensors, not
        parameters and not in the state dict."""
        if self.sides != "input":
            raise ValueError("set_noise_shape is for sides='input'")
        if basis.shape != (self.in_features, self.in_features) or root.shape != (self.in_features,):
            raise ValueError(f"basis {tuple(basis.shape)} / root {tuple(root.shape)} do not fit d_in {self.in_features}")
        if not bool((root >= 0).all()) or mult <= 0:
            raise ValueError("root must be non-negative and mult positive")
        self._noise_shape, self._var_dirs = (basis, root, float(mult)), None

    def set_variance_directions(self, directions: torch.Tensor, dense: bool = True) -> None:
        """Input side only, after training. Adds k variance-only inducing directions: the rows of
        `directions` (k x d_in, e.g. the top eigenvectors of the second moment of the training inputs of this
        layer), first made orthogonal to the rows of Z_c; call them V'. Their inducing weights dW V'^T are fixed
        at the value the posterior mean gives them, which is zero because the rows of the mean of dW lie in the
        span of Z_c. So the mean of dW given U and q(V) are unchanged, and q(dW | U) is the old one conditioned
        on dW V'^T = 0: its covariance per row loses V' V'^T. The noise variance of an output becomes
        sigma^2 lambda^2 (|x|^2 - |a|^2 - |V'^T x|^2) + the q(V) part (see noise_variance): the first term is the
        energy of x outside the span of Z_c and `directions`. Implemented as set_noise_shape with a 0 / 1 root;
        replaces an earlier noise shape. Fixed tensors, not parameters and not in the state dict.
        dense=False keeps only V' (d_in x k, orthonormal columns) and applies R = I - V' V'^T as a rank-k update of
        the prior path: the same model without the d_in x d_in basis."""
        if self.sides != "input":
            raise ValueError("set_variance_directions is for sides='input'")
        d, m = self.in_features, self.inducing_cols
        if directions.ndim != 2 or directions.shape[1] != d or not 0 < directions.shape[0] <= d - m:
            raise ValueError(f"directions {tuple(directions.shape)} do not fit d_in {d} with {m} inducing directions")
        k, device = directions.shape[0], self.z_col.device
        z = self.z_col.detach().to(torch.float64)
        v = directions.detach().to(device=device, dtype=torch.float64).t()  # (d, k)
        qz = torch.linalg.qr(z.t())[0]  # orthonormal basis of the rows of Z_c
        v = v - qz @ (qz.t() @ v)
        if not dense:
            self._noise_shape = None
            self._var_dirs = torch.linalg.qr(v)[0].to(torch.promote_types(self.z_col.dtype, torch.float32))
            return
        fill = torch.randn(d, d - k, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).to(device)
        basis = torch.linalg.qr(torch.cat([v, fill], 1))[0]  # the first k columns span V'
        root = torch.ones(d, dtype=torch.float64, device=device)
        root[:k] = 0.0
        dtype = torch.promote_types(self.z_col.dtype, torch.float32)
        self._noise_shape = None
        self.set_noise_shape(basis.to(dtype), root.to(dtype))  # also clears a low-rank V'

    def lambda_(self) -> torch.Tensor:
        return F.softplus(self._lambda).clamp(max=self.max_lambda)

    def inducing_sd(self) -> torch.Tensor:
        return F.softplus(self._inducing_sd).clamp(max=self.max_inducing_sd)

    def draw(self, n: int = 1, noise: bool = True, sample_u: bool = True, prior_path: str = "sketch",
             generator: Optional[torch.Generator] = None) -> WeightSample:
        """Draw n weight samples.

        noise=False gives the mean of dW given U (no prior path). sample_u=False puts U at its variational mean.
        """
        if prior_path not in ("sketch", "dense"):
            raise ValueError(f"prior_path must be 'sketch' or 'dense', got {prior_path!r}")
        dtype = torch.promote_types(self.z_col.dtype, torch.float32)  # no Cholesky in half precision
        device = self.z_col.device

        def randn(*shape):
            return torch.randn(*shape, device=device, dtype=dtype, generator=generator)

        d_out, d_in, m_out, m_in, k = (self.out_features, self.in_features, self.inducing_rows, self.inducing_cols,
                                       self.sketch_rank)
        sigma, lam = self.prior_sd, self.lambda_().to(dtype)
        z_c, d_c = self.z_col.to(dtype), F.softplus(self._d_col).to(dtype)
        chol_c = _cholesky(z_c @ z_c.t() + torch.diag(d_c**2))
        shape = None
        if self._noise_shape is not None and noise:  # noise only: lambda' = mult * lambda, prior path W_bar R
            nb, nr = (t.to(device=device, dtype=dtype) for t in self._noise_shape[:2])
            shape, lam = (nb, nr), lam * self._noise_shape[2]
        vd = self._var_dirs.to(device=device, dtype=dtype) if self._var_dirs is not None and noise else None
        v = self.inducing_mean.to(dtype).expand(n, -1, -1)
        if sample_u:
            v = v + self.inducing_sd().to(dtype) * randn(*v.shape)

        # prior path W_bar and its projection on the input side, W_bar Z_c^T, kept in factors for the sketch
        scale = g1 = g2 = e1 = None
        if noise and prior_path == "sketch":
            g1, g2 = randn(n, d_out, k), randn(n, k, d_in)
            if shape is not None:
                g2 = ((g2 @ shape[0]) * shape[1]) @ shape[0].t()  # G2 R, also inside the correction below
            if vd is not None:
                g2 = g2 - (g2 @ vd) @ vd.t()  # G2 (I - V' V'^T): the same R in low-rank form
            scale = sigma * lam / math.sqrt(k)
            left, right = g1, g2 @ z_c.t() / math.sqrt(k)  # W_bar Z_c^T = left @ right
        elif noise:
            e1 = randn(n, d_out, d_in)
            if shape is not None:
                e1 = ((e1 @ shape[0]) * shape[1]) @ shape[0].t()
            if vd is not None:
                e1 = e1 - (e1 @ vd) @ vd.t()
            scale = sigma * lam
            left, right = None, e1 @ z_c.t()

        if self.sides == "both":
            z_r, d_r = self.z_row.to(dtype), F.softplus(self._d_row).to(dtype)
            chol_r = _cholesky(z_r @ z_r.t() + torch.diag(d_r**2))
            u = chol_r @ v @ chol_c.t()
            if noise and self.correction:
                t1 = (z_r @ left) @ right if left is not None else z_r @ right
                u_bar = (t1 + d_r[:, None] * (randn(n, m_out, d_in) @ z_c.t()) + (z_r @ randn(n, d_out, m_in)) * d_c
                         + d_r[:, None] * randn(n, m_out, m_in) * d_c)
                u = u - lam * u_bar
            core = sigma * _solve_right(_solve_left(u, chol_r), chol_c)
        else:
            u = v @ chol_c.t()
            if noise and self.correction:
                u_bar = (left @ right if left is not None else right) + randn(n, d_out, m_in) * d_c
                u = u - lam * u_bar
            core = sigma * _solve_right(u, chol_c)
        return WeightSample(core=core, scale=scale, g1=g1, g2=g2, e1=e1)

    def apply(self, x: torch.Tensor, sample: WeightSample) -> torch.Tensor:
        """dW x for x of shape (batch, ..., in_features). Sample b is used for batch element b; a sample with
        n = 1 is shared by the whole batch."""
        if sample.n not in (1, x.shape[0]):
            raise ValueError(f"{sample.n} weight samples for a batch of {x.shape[0]}")
        shape, dtype = x.shape, x.dtype
        xb = x.reshape(shape[0], -1, shape[-1])
        h = xb @ self.z_col.to(dtype).t()
        out = h @ sample.core.to(dtype).transpose(1, 2)
        if self.sides == "both":
            out = out @ self.z_row.to(dtype)
        if sample.g1 is not None:
            path = (xb @ sample.g2.to(dtype).transpose(1, 2)) @ sample.g1.to(dtype).transpose(1, 2)
            out = out + sample.scale.to(dtype) * path
        elif sample.e1 is not None:
            out = out + sample.scale.to(dtype) * (xb @ sample.e1.to(dtype).transpose(1, 2))
        return out.reshape(*shape[:-1], self.out_features)

    def factors(self, sample: WeightSample) -> tuple[torch.Tensor, torch.Tensor]:
        """LoRA factors (B, A) with dW = B @ A; B is (n, d_out, r), A is (n, r, d_in)."""
        if sample.e1 is not None:
            raise ValueError("a sample with a dense prior path has no low-rank factors")
        z_c = self.z_col.to(sample.core.dtype).expand(sample.n, -1, -1)
        if self.sides == "both":
            z_r = self.z_row.to(sample.core.dtype)
            if self.inducing_rows < self.inducing_cols:  # keep the smaller of the two possible ranks
                b, a = z_r.t().expand(sample.n, -1, -1), sample.core @ z_c
            else:
                b, a = z_r.t() @ sample.core, z_c
        else:
            b, a = sample.core, z_c
        if sample.g1 is not None:
            b, a = torch.cat([b, sample.scale * sample.g1], dim=2), torch.cat([a, sample.g2], dim=1)
        return b, a

    def delta_weight(self, sample: WeightSample) -> torch.Tensor:
        """The n weight updates as dense (n, d_out, d_in) matrices."""
        if sample.e1 is None:
            b, a = self.factors(sample)
            return b @ a
        mean = sample.core @ self.z_col.to(sample.core.dtype)
        if self.sides == "both":
            mean = self.z_row.to(sample.core.dtype).t() @ mean
        return mean + sample.scale * sample.e1

    @torch.no_grad()
    def noise_variance(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Input side only. Closed-form variance of one output of dW x under the posterior, for x of shape
        (..., in_features); no sampling. Returns (residual, inducing), each of shape (...):
          residual = sigma^2 lambda'^2 (|R (I - Pi) x|^2 + |D Psi_c^-1 Z_c x|^2), Pi = Z_c^T Psi_c^-1 Z_c: the part
              of the variance the inducing weights do not determine (q(dW | U)). Without set_noise_shape R = I and
              this is sigma^2 lambda^2 (|x|^2 - |a|^2). With root = 0 on k directions (variance-only inducing
              directions, see set_noise_shape) it is the energy of x outside the inducing directions and outside
              those k directions: the distance of x to them.
          inducing = sigma^2 sum_m s_m^2 a_m^2, a = L_c^-1 Z_c x, s_m^2 the mean over the outputs of the variance
              of V: the part that comes from q(V).
        The variance of an output, averaged over the outputs, is residual + inducing."""
        if self.sides != "input":
            raise ValueError("noise_variance is for sides='input'")
        dtype = torch.promote_types(self.z_col.dtype, torch.float32)  # no Cholesky in half precision
        xs = x.to(dtype)
        z_c, d_c = self.z_col.to(dtype), F.softplus(self._d_col).to(dtype)
        chol_c = _cholesky(z_c @ z_c.t() + torch.diag(d_c**2))
        a = torch.linalg.solve_triangular(chol_c, (xs @ z_c.t()).unsqueeze(-1), upper=False)  # L_c^-1 Z_c x
        w = torch.linalg.solve_triangular(chol_c.t(), a, upper=True).squeeze(-1)  # Psi_c^-1 Z_c x
        a = a.squeeze(-1)
        r = xs - w @ z_c  # (I - Pi) x
        lam = self.lambda_().to(dtype).reshape(())
        if self._noise_shape is not None:
            nb, nr = (t.to(device=xs.device, dtype=dtype) for t in self._noise_shape[:2])
            r, lam = (r @ nb) * nr, lam * self._noise_shape[2]  # coordinates of R (I - Pi) x in the basis: same norm
        if self._var_dirs is not None:
            vd = self._var_dirs.to(device=xs.device, dtype=dtype)
            r = r - (r @ vd) @ vd.t()  # R (I - Pi) x with R = I - V' V'^T
        residual = (self.prior_sd * lam) ** 2 * (r.pow(2).sum(-1) + (w * d_c).pow(2).sum(-1))
        inducing = self.prior_sd**2 * (a.pow(2) * self.inducing_sd().to(dtype).pow(2).mean(0)).sum(-1)
        return residual, inducing

    def kl_divergence(self) -> torch.Tensor:
        """KL(q(V) || N(0, I)) + KL(q(dW | U) || p(dW | U)), both in closed form."""
        sd = self.inducing_sd()
        kl_u = 0.5 * (sd.pow(2) + self.inducing_mean.pow(2) - 1.0 - 2.0 * sd.log()).sum()
        lam = self.lambda_()
        return kl_u + self.in_features * self.out_features * (0.5 * lam**2 - lam.log() - 0.5).sum()


class PathwiseLinear(nn.Module):
    """A frozen linear layer plus a pathwise posterior over its weight update.

    mode: "sample" draws one dW per batch element in every forward pass (training, single-pass prediction),
          "mean" uses the posterior mean of dW, "off" is the base layer alone.
    For generation call `hold(n)` once: every later forward pass, i.e. every decoding step, reuses these n
    samples until `release()`.

    Fast inference: `bank(n)` draws n samples once and keeps each as LoRA factors in the precision of the model, plus
    the posterior mean as entry n. After that a forward pass does no drawing, no Cholesky and no casts:
      pick(i)         the whole batch uses sample i: two small matrix products, the sum folded into the second
      pick((s0, s1))  the batch is s1 - s0 equal blocks, block j uses sample s0 + j (several samples in one pass)
      merge(i)        sample i is added into the weight: the layer is one plain matrix product, as in the base model
    """

    def __init__(self, base: nn.Linear, prior_path: str = "sketch", **posterior_kwargs):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.posterior = PathwiseInducing(base.in_features, base.out_features, **posterior_kwargs)
        self.posterior.to(device=base.weight.device)
        self.prior_path = prior_path
        self.mode = "sample"
        self._held: Optional[WeightSample] = None
        self._bank = None    # (B^T, A): (n + 1, r, d_out) and (n + 1, r, d_in); the last entry is the posterior mean
        self._pick = None    # int, or (s0, s1)
        self._merged = None  # base weight + sample, after merge()

    def hold(self, n: int = 1, generator: Optional[torch.Generator] = None) -> WeightSample:
        self._held = self.posterior.draw(n, prior_path=self.prior_path, generator=generator)
        return self._held

    def release(self) -> None:
        self._held = None

    @torch.no_grad()
    def bank(self, n: int, generator: Optional[torch.Generator] = None) -> None:
        if self.prior_path != "sketch":
            raise ValueError("bank() needs the sketched prior path: a dense sample has no LoRA factors")
        post, dtype = self.posterior, self.base.weight.dtype
        b, a = post.factors(post.draw(n, generator=generator))
        b_mean, a_mean = post.factors(post.draw(1, noise=False, sample_u=False))  # lower rank: pad with zeros
        pad = b.shape[2] - b_mean.shape[2]
        b, a = torch.cat([b, F.pad(b_mean, (0, pad))]), torch.cat([a, F.pad(a_mean, (0, 0, 0, pad))])
        self._bank = (b.transpose(1, 2).contiguous().to(dtype), a.contiguous().to(dtype))
        self._pick, self._merged = n, None

    def pick(self, i) -> None:
        self._pick, self._merged = (self._bank[0].shape[0] - 1 if i == "mean" else i), None

    @torch.no_grad()
    def merge(self, i: int) -> None:
        bt, a = self._bank
        dtype = torch.promote_types(bt.dtype, torch.float32)  # W + B A in single precision, then back
        w = torch.addmm(self.base.weight.to(dtype), bt[i].t().to(dtype), a[i].to(dtype))
        self._merged = w.to(self.base.weight.dtype)

    def release_bank(self) -> None:
        self._bank = self._pick = self._merged = None

    def _bank_forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bt, a = self._bank
        d_out = y.shape[-1]
        if isinstance(self._pick, int):
            h = F.linear(x, a[self._pick])
            if torch.is_grad_enabled():
                return y + h @ bt[self._pick]
            y.view(-1, d_out).addmm_(h.view(-1, h.shape[-1]), bt[self._pick])  # y is ours: add in place
            return y
        s0, s1 = self._pick
        n = s1 - s0
        if x.shape[0] % n:
            raise ValueError(f"a batch of {x.shape[0]} cannot be split into {n} equal blocks")
        h = torch.bmm(x.reshape(n, -1, x.shape[-1]), a[s0:s1].transpose(1, 2))
        if torch.is_grad_enabled():
            return y + torch.bmm(h, bt[s0:s1]).view_as(y)
        y.view(n, -1, d_out).baddbmm_(h, bt[s0:s1])
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode != "off" and self._merged is not None:
            return F.linear(x, self._merged, self.base.bias)
        y = self.base(x)
        if self.mode == "off":
            return y
        if self._bank is not None:
            return self._bank_forward(x, y)
        if self._held is not None:
            sample = self._held
        elif self.mode == "sample":
            sample = self.posterior.draw(x.shape[0], prior_path=self.prior_path)
        elif self.mode == "mean":
            sample = self.posterior.draw(1, noise=False, sample_u=False)
        else:
            raise ValueError(f"unknown mode {self.mode!r}")
        return y + self.posterior.apply(x, sample).to(y.dtype)


def pathwise_layers(model: nn.Module) -> Iterable[PathwiseLinear]:
    return (m for m in model.modules() if isinstance(m, PathwiseLinear))


def wrap_linears(model: nn.Module, target_names: Iterable[str], scope: str = "", **kwargs) -> int:
    """Replace every nn.Linear whose attribute name is in `target_names` by a PathwiseLinear; returns the count.
    With `scope`, only layers whose full name contains it are replaced (e.g. "language_model.layers")."""
    targets, count = set(target_names), 0
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear) and scope in f"{parent_name}.{name}":
                setattr(parent, name, PathwiseLinear(child, **kwargs))
                count += 1
    return count


def set_mode(model: nn.Module, mode: str) -> None:
    for layer in pathwise_layers(model):
        layer.mode = mode


def hold_samples(model: nn.Module, n: int = 1, generator: Optional[torch.Generator] = None) -> None:
    for layer in pathwise_layers(model):
        layer.hold(n, generator=generator)


def release_samples(model: nn.Module) -> None:
    for layer in pathwise_layers(model):
        layer.release()


def bank_samples(model: nn.Module, n: int, generator: Optional[torch.Generator] = None) -> None:
    """Fast inference: draw n samples once in every layer (see PathwiseLinear). The posterior mean is picked first."""
    for layer in pathwise_layers(model):
        layer.bank(n, generator=generator)


def pick_sample(model: nn.Module, i, layers: Optional[Iterable[PathwiseLinear]] = None) -> None:
    """i: a sample number, "mean", or (s0, s1) for a batch of s1 - s0 blocks. `layers` limits it to some layers."""
    for layer in (pathwise_layers(model) if layers is None else layers):
        layer.pick(i)


def merge_sample(model: nn.Module, i: int) -> None:
    for layer in pathwise_layers(model):
        layer.merge(i)


def release_bank(model: nn.Module) -> None:
    for layer in pathwise_layers(model):
        layer.release_bank()


def kl_divergence(model: nn.Module) -> torch.Tensor:
    return sum(layer.posterior.kl_divergence() for layer in pathwise_layers(model))
