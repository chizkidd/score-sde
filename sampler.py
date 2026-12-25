"""Sampling / inference (reverse-time generation).

The samplers of Song et al. (2021), all driven by a model that predicts noise:

* ``euler_maruyama_sample``  reverse-time Euler-Maruyama predictor (what the
  paper reports for sub-VP / VP).
* ``pc_sample``              Predictor-Corrector: reverse-diffusion predictor +
  annealed Langevin corrector (what the paper uses for VE, ``snr=0.16``).
* ``ode_sample``             probability-flow ODE solved with RK45
  (``rtol = atol = 1e-5``), the deterministic sampler of Section 4.3.

Every sampler returns images in roughly [-1, 1] and ends with the paper's
"noise removal" step (the final denoised mean is returned, not the noisy x).
"""

import numpy as np
import torch


def _score_fn(model, process):
    def score_fn(x, t):
        out = model(x, process.time_cond(t))
        return process.score(out, t)
    return score_fn


def _bcast(v, x):
    return v.view(-1, *([1] * (x.dim() - 1)))


def _predictor_em(score_fn, process, x, t, n_steps):
    drift, diffusion = process.sde(x, t)
    drift = drift - _bcast(diffusion, x) ** 2 * score_fn(x, t)
    dt = -1.0 / n_steps
    x_mean = x + drift * dt
    return x_mean + _bcast(diffusion, x) * (-dt) ** 0.5 * torch.randn_like(x), x_mean


def _predictor_reverse_diffusion(score_fn, process, x, t, n_steps):
    f, g = process.discretize(x, t, n_steps)
    rev_f = f - _bcast(g, x) ** 2 * score_fn(x, t)
    x_mean = x - rev_f
    return x_mean + _bcast(g, x) * torch.randn_like(x), x_mean


def _corrector_langevin(score_fn, process, x, t, n_steps, snr, n_corrector_steps):
    alpha = process.corrector_alpha(t, n_steps)
    x_mean = x
    for _ in range(n_corrector_steps):
        grad = score_fn(x, t)
        noise = torch.randn_like(x)
        grad_norm = grad.reshape(grad.shape[0], -1).norm(dim=-1).mean()
        noise_norm = noise.reshape(noise.shape[0], -1).norm(dim=-1).mean()
        if grad_norm < 1e-8:
            step = torch.zeros((), device=x.device, dtype=x.dtype)  # zero score: no correction (avoids 0/0 -> inf)
        else:
            step = (snr * noise_norm / grad_norm) ** 2 * 2 * alpha
        x_mean = x + _bcast(step, x) * grad
        x = x_mean + torch.sqrt(_bcast(step * 2, x)) * noise
    return x, x_mean


@torch.no_grad()
def pc_sample(model, process, shape, device, n_steps=1000, eps=1e-3,
              predictor="euler_maruyama", corrector="none", snr=0.16,
              n_corrector_steps=1):
    """Predictor-Corrector sampler (Algorithm 1). ``corrector='none'`` is plain PC-less."""
    was_training = model.training
    model.eval()
    score_fn = _score_fn(model, process)
    pred_fn = {"euler_maruyama": _predictor_em,
               "reverse_diffusion": _predictor_reverse_diffusion}[predictor]

    x = process.prior_sampling(shape, device)
    x_mean = x
    timesteps = torch.linspace(1.0, eps, n_steps, device=device)
    for i in range(n_steps):
        t = torch.full((shape[0],), timesteps[i].item(), device=device)
        if corrector == "langevin":
            x, x_mean = _corrector_langevin(score_fn, process, x, t, n_steps, snr, n_corrector_steps)
        x, x_mean = pred_fn(score_fn, process, x, t, n_steps)

    if was_training:
        model.train()
    return x_mean.clamp(-1.0, 1.0)


def euler_maruyama_sample(model, process, shape, device, n_steps=1000, eps=1e-3):
    """Reverse-time Euler-Maruyama from t=1 to t=eps (no corrector)."""
    return pc_sample(model, process, shape, device, n_steps, eps, "euler_maruyama", "none")


@torch.no_grad()
def ode_sample(model, process, shape, device, eps=1e-3, rtol=1e-5, atol=1e-5, return_nfe=False,
               denoise=True, n_steps=1000):
    """Probability-flow ODE ``dx = [f - 0.5 g^2 score] dt`` integrated with RK45, followed by the
    official noise-removal step (one noise-free reverse-diffusion step at ``eps``; one extra network call
    that the returned solver NFE does not count)."""
    from scipy import integrate

    was_training = model.training
    model.eval()
    score_fn = _score_fn(model, process)

    def ode_func(t, x_flat):
        x = torch.from_numpy(x_flat.reshape(shape)).to(device=device, dtype=torch.float32)
        tt = torch.full((shape[0],), float(t), device=device)
        drift, diffusion = process.sde(x, tt)
        drift = drift - 0.5 * _bcast(diffusion, x) ** 2 * score_fn(x, tt)
        return drift.cpu().numpy().reshape(-1).astype(np.float64)

    x0 = process.prior_sampling(shape, device).cpu().numpy().reshape(-1).astype(np.float64)
    sol = integrate.solve_ivp(ode_func, (1.0, eps), x0, rtol=rtol, atol=atol, method="RK45")
    x = torch.from_numpy(sol.y[:, -1].reshape(shape)).to(device=device, dtype=torch.float32)
    if denoise:
        t_end = torch.full((shape[0],), eps, device=device)
        _, x = _predictor_reverse_diffusion(score_fn, process, x, t_end, n_steps)
    if was_training:
        model.train()
    x = x.clamp(-1.0, 1.0)
    return (x, int(sol.nfev)) if return_nfe else x
