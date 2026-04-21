"""
I-LIF Family: Information-Theoretic LIF
Axis: When is it informative to spike?
Models: Surprise-LIF (#18), FE-LIF (#19), MI-LIF (#20)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import BaseNeuron, spike_hard, spike_stochastic


class SurpriseLIF(BaseNeuron):
    """#18 Bayesian Surprise LIF. Spikes when input deviates from running prior (KL proxy)."""
    _family = "i_lif"
    _description = "Bayesian surprise: spikes when input diverges from learned prior."

    def __init__(self, size, beta=0.95, threshold=1.0, alpha=0.05):
        super().__init__(size, beta, threshold)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.log_theta_s = nn.Parameter(torch.full((size,), 0.0))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "mu_run": torch.zeros(batch_size, self.size, device=device),
            "var_run": torch.ones(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t
        mu, var = state["mu_run"], state["var_run"]

        alpha = torch.sigmoid(self.alpha)
        mu_new = (1 - alpha) * mu + alpha * x_t
        var_new = (1 - alpha) * var + alpha * (x_t - mu_new) ** 2 + 1e-6

        surprise = 0.5 * ((x_t - mu) ** 2 / var + (var_new / var) - 1 + (var / var_new).log())
        theta_s = F.softplus(self.log_theta_s)
        spk = spike_hard(surprise, theta_s)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "mu_run": mu_new, "var_run": var_new}


class FELIF(BaseNeuron):
    """#19 Free Energy LIF. Active inference: spike = prediction error report."""
    _family = "i_lif"
    _description = "Active inference: spikes when prediction error exceeds precision-weighted threshold."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.predictor = nn.Linear(size, size)
        self.log_precision = nn.Parameter(torch.full((size,), 0.0))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "x_prev": torch.zeros(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t
        prediction = self.predictor(state["x_prev"])
        precision = self.log_precision.exp()
        pred_error = precision * (x_t - prediction) ** 2
        free_energy = pred_error.sum(dim=-1, keepdim=True).expand_as(mem)
        spk = spike_hard(free_energy, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "x_prev": x_t}


class MILIF(BaseNeuron):
    """#20 Mutual Information LIF. Spike probability maximizes input-output MI."""
    _family = "i_lif"
    _description = "Information bottleneck at neuron level: spike rate maximizes MI."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.mi_proj = nn.Linear(size, size)
        self.log_beta_ib = nn.Parameter(torch.tensor(1.0))
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t
        relevance = torch.sigmoid(self.mi_proj(mem))
        beta_ib = F.softplus(self.log_beta_ib)
        temp = self.log_temperature.exp().clamp(min=0.01)
        prob = torch.sigmoid((relevance - 0.5 * beta_ib) / temp)
        spk = spike_stochastic(prob, self.training)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem}


REGISTRY = {
    "Surprise-LIF": SurpriseLIF,
    "FE-LIF": FELIF,
    "MI-LIF": MILIF,
}
