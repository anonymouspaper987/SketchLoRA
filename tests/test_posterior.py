"""CPU checks of sketchlora/posterior.py against closed forms and against the dense Matheron rule (float64, no LLM).

    python tests/test_posterior.py            # every check, then the moment table
    python tests/test_posterior.py kurtosis   # only the checks whose name contains "kurtosis"

pytest is not needed: `cases` lists the arguments a check is run with.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from sketchlora.posterior import (PathwiseInducing, PathwiseLinear, WeightSample, bank_samples, hold_samples, kl_divergence,
                          merge_sample, pathwise_layers, pick_sample, release_bank, release_samples, set_mode,
                          wrap_linears)

torch.set_default_dtype(torch.float64)
PATHS = [("dense", 1), ("sketch", 1), ("sketch", 4), ("sketch", 16)]
SIDES = ["both", "input"]


def cases(*argsets):
    """Run the check once per argument tuple."""
    def mark(fn):
        fn.cases = [a if isinstance(a, tuple) else (a,) for a in argsets]
        return fn
    return mark


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


def make(sides, d_out=6, d_in=7, m_out=2, m_in=3, k=4, lam=0.6, sigma=0.8, seed=0):
    torch.manual_seed(seed)
    post = PathwiseInducing(d_in, d_out, inducing_rows=m_out, inducing_cols=m_in, sketch_rank=k, sides=sides,
                            prior_sd=sigma, sqrt_width_scaling=False, init_lambda=lam, max_lambda=1.0,
                            init_inducing_sd=0.3, init_d=0.5).double()
    with torch.no_grad():
        post.inducing_mean.normal_()
        post._d_col.add_(0.3 * torch.randn_like(post._d_col))
        if sides == "both":
            post._d_row.add_(0.3 * torch.randn_like(post._d_row))
    return post


def closed_form(post):
    """Mean of dW given U = variational mean, and the soft projections P_r, P_c, all from plain inverses."""
    z_c, d_c = post.z_col, F.softplus(post._d_col)
    psi_c = z_c @ z_c.t() + torch.diag(d_c**2)
    p_c = z_c.t() @ torch.linalg.inv(psi_c) @ z_c
    l_c = torch.linalg.cholesky(psi_c)
    if post.sides == "both":
        z_r, d_r = post.z_row, F.softplus(post._d_row)
        psi_r = z_r @ z_r.t() + torch.diag(d_r**2)
        p_r = z_r.t() @ torch.linalg.inv(psi_r) @ z_r
        u = torch.linalg.cholesky(psi_r) @ post.inducing_mean @ l_c.t()
        mean = post.prior_sd * z_r.t() @ torch.linalg.inv(psi_r) @ u @ torch.linalg.inv(psi_c) @ z_c
    else:
        p_r = torch.eye(post.out_features)
        mean = post.prior_sd * post.inducing_mean @ l_c.t() @ torch.linalg.inv(psi_c) @ z_c
    return mean, p_r, p_c


@torch.no_grad()
def moments(post, prior_path, n=400_000, chunk=100_000, sample_u=False, readout=None):
    """Monte Carlo mean and covariance of vec(dW) (row-major), and the excess kurtosis of one linear readout."""
    d = post.out_features * post.in_features
    s1, s2, r = torch.zeros(d), torch.zeros(d, d), []
    for _ in range(n // chunk):
        w = post.delta_weight(post.draw(chunk, sample_u=sample_u, prior_path=prior_path)).reshape(chunk, d)
        s1 += w.sum(0)
        s2 += w.t() @ w
        if readout is not None:
            r.append(w @ readout)
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    kurt = None
    if readout is not None:
        r = torch.cat(r)
        r = r - r.mean()
        kurt = float((r**4).mean() / (r**2).mean() ** 2 - 3.0)
    return mean.reshape(post.out_features, post.in_features), cov, kurt


def conditional_cov(post):
    """lambda^2 sigma^2 (I kron I - P_r kron P_c) for the row-major vec; P_r = I for the input-side version."""
    _, p_r, p_c = closed_form(post)
    eye = torch.eye(post.out_features * post.in_features)
    return (float(post.lambda_().detach()) * post.prior_sd) ** 2 * (eye - torch.kron(p_r, p_c))


@cases(*[(s, p, k) for s in SIDES for p, k in PATHS])
def test_conditional_mean_and_covariance(sides, prior_path, k):
    post = make(sides, k=k)
    torch.manual_seed(1)
    mean, cov, _ = moments(post, prior_path)
    want_mean, _, _ = closed_form(post)
    assert (mean - want_mean).abs().max() < 0.01
    assert (cov - conditional_cov(post)).abs().max() < 0.012


@cases(*SIDES)
def test_covariance_check_would_catch_a_missing_correction(sides):
    """The tolerance above is far below the size of the term the correction removes."""
    post = make(sides)
    _, p_r, p_c = closed_form(post)
    removed = (float(post.lambda_().detach()) * post.prior_sd) ** 2 * torch.kron(p_r, p_c)
    assert removed.abs().max() > 4 * 0.012


@cases(*[(s, p) for s in SIDES for p in ("sketch", "dense")])
def test_without_the_correction_the_noise_is_isotropic(sides, prior_path):
    """The control of gate G1: same mean, covariance lambda^2 sigma^2 I."""
    post = make(sides)
    post.correction = False
    torch.manual_seed(1)
    mean, cov, _ = moments(post, prior_path)
    want_mean, _, _ = closed_form(post)
    want_cov = (float(post.lambda_().detach()) * post.prior_sd) ** 2 * torch.eye(cov.shape[0])
    assert (mean - want_mean).abs().max() < 0.01
    assert (cov - want_cov).abs().max() < 0.012


def test_scope_limits_which_layers_are_wrapped():
    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

    model = nn.ModuleDict({"language_model": Tower(), "visual": Tower()})
    assert wrap_linears(model, ["q_proj"], scope="language_model", inducing_cols=2, sketch_rank=2, sides="input") == 1
    assert isinstance(model["language_model"].q_proj, PathwiseLinear) and isinstance(model["visual"].q_proj, nn.Linear)


@cases(*[(s, p, k) for s in SIDES for p, k in PATHS])
def test_prior_is_recovered_when_q_is_the_prior(sides, prior_path, k):
    """q(V) = N(0, I) and lambda = 1 must give back the prior of dW: zero mean, covariance sigma^2 I."""
    post = make(sides, k=k, lam=1.0)
    with torch.no_grad():
        post.inducing_mean.zero_()
        post._inducing_sd.fill_(0.5413248546129181)  # softplus^-1(1)
    torch.manual_seed(2)
    mean, cov, _ = moments(post, prior_path, sample_u=True)
    assert mean.abs().max() < 0.01
    assert (cov - post.prior_sd**2 * torch.eye(cov.shape[0])).abs().max() < 0.02


@cases(*SIDES)
def test_excess_kurtosis_is_at_most_six_over_k(sides):
    torch.manual_seed(3)
    readout = torch.randn(42)
    for prior_path, k in PATHS:
        post = make(sides, k=k)
        _, _, kurt = moments(post, prior_path, readout=readout)
        if prior_path == "dense":
            assert abs(kurt) < 0.1
        else:
            assert -0.1 < kurt < 6.0 / k + (0.6 if k == 1 else 0.15)
    post = make(sides, k=1)
    _, _, kurt = moments(post, "sketch", readout=readout)
    assert kurt > 1.0  # the sketch is visibly non-Gaussian at k = 1, so the bound above is not vacuous


@cases(*[(s, p) for s in SIDES for p in ("sketch", "dense")])
def test_probe_covariance_in_a_few_hundred_dimensions(sides, prior_path):
    """Covariance of v_i^T dW x_i over 24 probes against the closed form
    lambda^2 sigma^2 ((v_i.v_j)(x_i.x_j) - (v_i^T P_r v_j)(x_i^T P_c x_j)); half the probes lie in the inducing
    directions, where the correction removes most of the variance."""
    d_out, d_in, n, chunk = 96, 128, 20_000, 2_000
    post = make(sides, d_out=d_out, d_in=d_in, m_out=8, m_in=12, k=8)
    mean_w, p_r, p_c = closed_form(post)
    torch.manual_seed(4)
    v, x = torch.randn(24, d_out), torch.randn(24, d_in)
    x[:12] = post.z_col.detach()
    if sides == "both":
        v[:8] = post.z_row.detach()
    v, x = F.normalize(v, dim=1), F.normalize(x, dim=1)
    want = (float(post.lambda_().detach()) * post.prior_sd) ** 2 * ((v @ v.t()) * (x @ x.t()) - (v @ p_r @ v.t()) * (x @ p_c @ x.t()))
    s1, s2 = torch.zeros(24), torch.zeros(24, 24)
    with torch.no_grad():
        for _ in range(n // chunk):
            w = post.delta_weight(post.draw(chunk, sample_u=False, prior_path=prior_path))
            r = torch.einsum("pi,nij,pj->np", v, w, x)
            s1 += r.sum(0)
            s2 += r.t() @ r
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    assert (mean - torch.einsum("pi,ij,pj->p", v, mean_w, x)).abs().max() < 0.02
    assert (cov - want).abs().max() < 0.02
    assert want.diagonal()[:8].max() < 0.5 * want.diagonal()[12:].min()  # the probes do separate the two regimes


@cases(("both", 3 + 2), ("input", 5 + 2))
def test_every_sample_is_a_lora(sides, rank):
    post = make(sides, d_out=20, d_in=24, m_out=3, m_in=5, k=2)
    sample = post.draw(4)
    b, a = post.factors(sample)
    w = post.delta_weight(sample)
    assert torch.allclose(b @ a, w)
    assert b.shape[2] == a.shape[1] == rank
    assert all(int(torch.linalg.matrix_rank(w[i])) == rank for i in range(4))
    # the low-rank form is the same matrix that the forward pass applies
    x = torch.randn(4, 9, 24)
    assert torch.allclose(post.apply(x, sample), torch.einsum("nij,ntj->nti", w, x))
    assert raises(ValueError, lambda: post.factors(post.draw(1, prior_path="dense")))


@cases(*[(s, p) for s in SIDES for p in ("sketch", "dense")])
def test_forward_uses_one_weight_per_sequence(sides, prior_path):
    torch.manual_seed(5)
    base = nn.Linear(7, 6)
    layer = PathwiseLinear(base, prior_path=prior_path, inducing_rows=2, inducing_cols=3, sketch_rank=4, sides=sides,
                           init_lambda=0.5, max_lambda=1.0).double()
    with torch.no_grad():
        layer.posterior.inducing_mean.normal_()
    x = torch.randn(4, 5, 7)
    w = layer.posterior.delta_weight(layer.hold(4))
    want = base(x) + torch.einsum("nij,ntj->nti", w, x)
    assert torch.allclose(layer(x), want)
    # decoding with a cache: the tokens arrive one at a time and must see the same weight
    steps = torch.cat([layer(x[:, t:t + 1]) for t in range(5)], dim=1)
    assert torch.allclose(steps, want)
    assert torch.allclose(layer(x[:, 0]), want[:, 0])  # 2D input
    layer.release()
    assert not torch.allclose(layer(x), layer(x))  # fresh draws without hold
    layer.hold(3)
    assert raises(ValueError, lambda: layer(x))  # 3 samples for a batch of 4
    layer.release()
    layer.mode = "mean"
    mean_w = layer.posterior.delta_weight(layer.posterior.draw(1, noise=False, sample_u=False))[0]
    assert torch.allclose(layer(x), base(x) + x @ mean_w.t())
    layer.mode = "off"
    assert torch.equal(layer(x), base(x))


def test_samples_in_a_batch_are_independent():
    post = make("both")
    w = post.delta_weight(post.draw(3))
    assert not torch.allclose(w[0], w[1]) and not torch.allclose(w[1], w[2])
    shared = post.draw(1)
    x = torch.randn(3, 2, 7)
    out = post.apply(x, shared)
    assert torch.allclose(out, x @ post.delta_weight(shared)[0].t())


@cases(*SIDES)
def test_gradients_reach_every_parameter_and_the_start_is_the_base_model(sides):
    torch.manual_seed(6)
    base = nn.Linear(7, 6)
    layer = PathwiseLinear(base, inducing_rows=2, inducing_cols=3, sketch_rank=4, sides=sides).double()
    x = torch.randn(4, 5, 7)
    layer.mode = "mean"
    assert torch.equal(layer(x), base(x))  # zero-mean start
    layer.mode = "sample"
    (layer(x).pow(2).sum() + 1e-3 * layer.posterior.kl_divergence()).backward()
    for name, p in layer.posterior.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    assert all(p.grad is None for p in base.parameters())


@cases(*SIDES)
def test_kl_matches_torch_distributions(sides):
    post = make(sides)
    q = torch.distributions.Normal(post.inducing_mean, post.inducing_sd())
    p = torch.distributions.Normal(torch.zeros_like(post.inducing_mean), torch.ones_like(post.inducing_mean))
    lam, n = post.lambda_(), post.in_features * post.out_features
    # KL(N(m, lam^2 S) || N(m, S)) in n dimensions
    conditional = 0.5 * n * (lam**2 - 1.0 - (lam**2).log())
    want = torch.distributions.kl_divergence(q, p).sum() + conditional.sum()
    assert torch.allclose(post.kl_divergence(), want)
    assert post.kl_divergence() > 0


def test_float32_and_half_precision_inputs():
    torch.manual_seed(7)
    base = nn.Linear(32, 24).float()
    layer = PathwiseLinear(base, inducing_rows=4, inducing_cols=4, sketch_rank=4).float()
    x = torch.randn(2, 3, 32, dtype=torch.float32)
    assert layer(x).dtype == torch.float32
    layer16 = PathwiseLinear(nn.Linear(32, 24).to(torch.bfloat16), inducing_rows=4, inducing_cols=4, sketch_rank=4)
    layer16.to(torch.bfloat16)
    out = layer16(x.to(torch.bfloat16))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()


def test_model_helpers():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.v_proj, self.o_proj = nn.Linear(16, 16), nn.Linear(16, 16), nn.Linear(16, 16)

        def forward(self, x):
            return x + self.o_proj(self.q_proj(x) + self.v_proj(x))

    model = nn.Sequential(Block(), Block()).double()
    assert wrap_linears(model, ["q_proj", "v_proj"], inducing_rows=3, inducing_cols=3, sketch_rank=2,
                        init_lambda=0.5, max_lambda=1.0) == 4
    model.double()
    assert len(list(pathwise_layers(model))) == 4 and isinstance(model[0].o_proj, nn.Linear)
    x = torch.randn(3, 4, 16)
    hold_samples(model, 3)
    assert torch.allclose(model(x), model(x))
    release_samples(model)
    assert not torch.allclose(model(x), model(x))
    set_mode(model, "mean")
    assert torch.allclose(model(x), model(x))
    assert kl_divergence(model).ndim == 0 and kl_divergence(model) > 0


@torch.no_grad()
def table():
    """Moments of the weight samples for every prior path, against the closed forms."""
    torch.manual_seed(0)
    readout = torch.randn(42)
    for sides in ("both", "input"):
        print(f"\nsides = {sides}: d_out 6, d_in 7, M_out 2, M_in 3, lambda 0.6, 400k samples")
        print(f"{'prior path':<12}{'mean err':>10}{'cov err':>10}{'ex. kurt':>10}{'rank':>6}")
        for prior_path, k in PATHS + [("sketch", 64)]:
            post = make(sides, k=k)
            mean, cov, kurt = moments(post, prior_path, readout=readout)
            want_mean, _, _ = closed_form(post)
            rank = int(torch.linalg.matrix_rank(post.delta_weight(post.draw(1, prior_path=prior_path))[0]))
            label = "dense" if prior_path == "dense" else f"k = {k}"
            print(f"{label:<12}{float((mean - want_mean).abs().max()):>10.4f}"
                  f"{float((cov - conditional_cov(post)).abs().max()):>10.4f}{kurt:>10.2f}{rank:>6}")


@cases(*SIDES)
def test_bank_gives_the_same_output_as_apply(sides):
    """The three fast paths (one sample per batch, blocks of samples, merged weight) against the plain apply()."""
    torch.manual_seed(0)
    layer = PathwiseLinear(nn.Linear(7, 6), inducing_rows=2, inducing_cols=3, sketch_rank=4, sides=sides,
                           init_lambda=0.6, max_lambda=1.0, init_inducing_sd=0.3)
    x = torch.randn(5, 3, 7)
    with torch.no_grad():
        layer.posterior.inducing_mean.normal_()
        s = layer.posterior.draw(4, generator=torch.Generator().manual_seed(3))
        want = [layer.base(x) + layer.posterior.apply(x, WeightSample(s.core[i:i + 1], s.scale, s.g1[i:i + 1], s.g2[i:i + 1]))
                for i in range(4)]
        layer.mode = "mean"
        want_mean = layer(x)
        layer.bank(4, generator=torch.Generator().manual_seed(3))
        assert (layer(x) - want_mean).abs().max() < 1e-12  # the mean is picked first
        for i in range(4):
            layer.pick(i)
            assert (layer(x) - want[i]).abs().max() < 1e-12
            layer.merge(i)
            assert (layer(x) - want[i]).abs().max() < 1e-12
        layer.pick((1, 4))  # three blocks: samples 1, 2, 3
        out = layer(x.repeat(3, 1, 1)).view(3, 5, 3, 6)
        assert max((out[j] - want[1 + j]).abs().max() for j in range(3)) < 1e-12
        assert raises(ValueError, lambda: layer(x))  # 5 rows are not 3 blocks
        layer.pick("mean")
        assert (layer(x) - want_mean).abs().max() < 1e-12
    layer.pick(2)
    assert (layer(x) - want[2]).abs().max() < 1e-12  # with autograd on: the out-of-place branch
    layer.release_bank()
    assert (layer(x) - want_mean).abs().max() < 1e-12


def test_bank_helpers():
    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.v_proj = nn.Linear(8, 8), nn.Linear(8, 4)

        def forward(self, x):
            return self.v_proj(torch.tanh(self.q_proj(x)))

    torch.manual_seed(0)
    model = Tower()
    assert wrap_linears(model, ["q_proj", "v_proj"], inducing_cols=2, sketch_rank=3, sides="input", init_lambda=0.5,
                        max_lambda=1.0, init_inducing_sd=0.3) == 2
    x = torch.randn(4, 5, 8)
    with torch.no_grad():
        for layer in pathwise_layers(model):
            layer.posterior.inducing_mean.normal_()
        set_mode(model, "mean")
        want_mean = model(x)
        bank_samples(model, 4, generator=torch.Generator().manual_seed(1))
        assert (model(x) - want_mean).abs().max() < 1e-12
        outs = []
        for i in range(4):
            pick_sample(model, i)
            outs.append(model(x))
            merge_sample(model, i)
            assert (model(x) - outs[i]).abs().max() < 1e-12
        pick_sample(model, (0, 4))
        assert (model(x.repeat(4, 1, 1)).view(4, 4, 5, 4) - torch.stack(outs)).abs().max() < 1e-12
        # only the last layer sampled: the output differs from the one with every layer sampled
        pick_sample(model, "mean")
        pick_sample(model, 0, layers=[model.v_proj])
        assert (model(x) - outs[0]).abs().max() > 1e-6 and (model(x) - want_mean).abs().max() > 1e-6
        release_bank(model)
        assert (model(x) - want_mean).abs().max() < 1e-12


def run(pattern=""):
    failed = 0
    for name, fn in list(globals().items()):
        if not name.startswith("test_") or pattern not in name:
            continue
        for args in getattr(fn, "cases", [()]):
            start = time.time()
            try:
                fn(*args)
                status = "OK"
            except Exception:
                status, failed = "FAIL", failed + 1
                traceback.print_exc()
            print(f"[{status}] {name}{args if args else ''}  {time.time() - start:.1f}s", flush=True)
    print(f"RESULT {'all checks passed' if not failed else f'{failed} checks FAILED'}", flush=True)
    return failed


if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    n_failed = run(pattern)
    if not pattern:
        table()
    sys.exit(1 if n_failed else 0)
