"""Forward process / dynamics (domain-specific).

The three SDEs of Song et al. (2021): VP, sub-VP and VE, in the continuous-time
parameterization of the official code (``t in [0, 1]``). Swap this file to
change the forward process without touching the model or the training loop.
Everything else only relies on the interface below:

    marginal_prob(x0, t) -> (mean, std)      perturbation kernel p_t(x_t | x_0)
    sde(x, t)            -> (drift, diffusion)
    prior_sampling(shape, device)            sample from the prior p_T
    time_cond(t)                             what the network is conditioned on
    score(model_out, t)                      noise prediction -> grad log p_t
    discretize(x, t, n)                      one step of the *reverse diffusion* predictor
"""

import math

import torch


def _expand(t, ndim):
    """View a per-sample 1-D tensor so it broadcasts over an ``ndim`` tensor."""
    return t.view(-1, *([1] * (ndim - 1)))


class SDE:
    embedding_type = "positional"
    default_sampling_eps = 1e-3

    def marginal_std(self, t):
        raise NotImplementedError

    def marginal_mean_coeff(self, t):
        raise NotImplementedError

    def marginal_prob(self, x0, t):
        mean = _expand(self.marginal_mean_coeff(t), x0.dim()) * x0
        return mean, self.marginal_std(t)

    def sde(self, x, t):
        raise NotImplementedError

    def prior_sampling(self, shape, device):
        raise NotImplementedError

    def time_cond(self, t):
        """Conditioning scalar fed to the network (official: ``999 * t`` for VP/sub-VP)."""
        return t * 999.0

    def score(self, model_out, t):
        """Convert a noise prediction into the score ``grad log p_t(x)``."""
        return -model_out / _expand(self.marginal_std(t), model_out.dim())

    def discretize(self, x, t, n_steps):
        """Euler discretization of the forward SDE over one reverse step (f, G)."""
        drift, diffusion = self.sde(x, t)
        return drift / n_steps, diffusion / math.sqrt(n_steps)


class VPSDE(SDE):
    r"""``dx = -0.5 beta(t) x dt + sqrt(beta(t)) dW`` (continuous DDPM)."""

    def __init__(self, beta_min=0.1, beta_max=20.0):
        self.beta_min, self.beta_max = beta_min, beta_max

    def beta(self, t):
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def integral_beta(self, t):
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t ** 2

    def marginal_mean_coeff(self, t):
        return torch.exp(-0.5 * self.integral_beta(t))

    def marginal_std(self, t):
        return torch.sqrt(1.0 - torch.exp(-self.integral_beta(t)))

    def sde(self, x, t):
        beta_t = self.beta(t)
        return -0.5 * _expand(beta_t, x.dim()) * x, torch.sqrt(beta_t)

    def prior_sampling(self, shape, device):
        return torch.randn(*shape, device=device)

    def corrector_alpha(self, t, n_steps):
        """Langevin step-size scale used by the official PC sampler (1 - beta_i)."""
        return 1.0 - self.beta(t) / n_steps

    def discretize(self, x, t, n_steps):
        """Official VP discretization (DDPM ancestral form): f = sqrt(1 - beta_i) x - x, G = sqrt(beta_i)."""
        beta_i = self.beta(t) / n_steps
        return (torch.sqrt(1.0 - beta_i).view(-1, *([1] * (x.dim() - 1))) - 1.0) * x, torch.sqrt(beta_i)


class SubVPSDE(VPSDE):
    r"""Sub-VP SDE: ``g(t)^2 = beta(t) (1 - exp(-2 B(t)))``, ``std = 1 - exp(-B(t))``."""

    def marginal_std(self, t):
        return 1.0 - torch.exp(-self.integral_beta(t))

    def sde(self, x, t):
        beta_t = self.beta(t)
        drift = -0.5 * _expand(beta_t, x.dim()) * x
        discount = 1.0 - torch.exp(-2.0 * self.integral_beta(t))
        return drift, torch.sqrt(beta_t * discount)

    # The official sub-VP discretization is the generic Euler form, not the VP DDPM form.
    discretize = SDE.discretize


class VESDE(SDE):
    r"""``dx = sqrt(d sigma^2(t)/dt) dW`` with ``sigma(t) = s_min (s_max/s_min)^t``."""

    embedding_type = "fourier"
    default_sampling_eps = 1e-5

    def __init__(self, sigma_min=0.01, sigma_max=50.0):
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def sigma(self, t):
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

    def marginal_mean_coeff(self, t):
        return torch.ones_like(t)

    def marginal_std(self, t):
        return self.sigma(t)

    def sde(self, x, t):
        diffusion = self.sigma(t) * math.sqrt(2 * math.log(self.sigma_max / self.sigma_min))
        return torch.zeros_like(x), diffusion

    def prior_sampling(self, shape, device):
        return torch.randn(*shape, device=device) * self.sigma_max

    def time_cond(self, t):
        return torch.log(self.sigma(t))

    def discretize(self, x, t, n_steps):
        # Official VE discretization: G^2 = sigma(t)^2 - sigma(t - 1/N)^2.
        sigma = self.sigma(t)
        adj = torch.where(t > 1.0 / n_steps, self.sigma(t - 1.0 / n_steps), torch.zeros_like(sigma))
        return torch.zeros_like(x), torch.sqrt(sigma ** 2 - adj ** 2)

    def corrector_alpha(self, t, n_steps):
        return torch.ones_like(t)


SDES = {"subvp": SubVPSDE, "vp": VPSDE, "ve": VESDE}
