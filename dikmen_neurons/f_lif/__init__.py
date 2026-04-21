"""
F-LIF Family: Fractional-Order LIF
Axis: How deep is temporal memory? (power-law instead of exponential decay)
Models: Falpha-LIF (#21), Levy-LIF (#22), Hawkes-LIF (#23)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ..base import BaseNeuron, spike_hard, spike_stochastic


def _grunwald_letnikov_weights(alpha, N):
    """Compute Grunwald-Letnikov fractional derivative weights."""
    w = torch.zeros(N)
    w[0] = 1.0
    for k in range(1, N):
        w[k] = w[k - 1] * (1 - (alpha + 1) / k)
    return w


class FalphaLIF(BaseNeuron):
    """#21 Fractional-alpha LIF. Non-integer order membrane derivative -> power-law memory."""
    _family = "f_lif"
    _description = "Fractional-order membrane: power-law memory instead of exponential decay."

    def __init__(self, size, beta=0.95, threshold=1.0, memory_depth=32):
        super().__init__(size, beta, threshold)
        self.memory_depth = memory_depth
        self.log_alpha = nn.Parameter(torch.full((size,), math.log(0.7)))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "history": torch.zeros(batch_size, self.memory_depth, self.size, device=device),
        }

    def single_step(self, x_t, state):
        alpha = torch.sigmoid(self.log_alpha) * 0.9 + 0.1
        hist = state["history"]

        w_k = torch.ones_like(alpha)
        mem = w_k * state["mem"]
        for k in range(1, self.memory_depth):
            w_k = w_k * (1 - (alpha + 1) / k)
            mem = mem + w_k * hist[:, k - 1, :]

        mem = -mem + x_t
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold

        new_hist = torch.cat([mem.unsqueeze(1), hist[:, :-1, :]], dim=1)
        return spk, {"mem": mem, "history": new_hist}


class LevyLIF(BaseNeuron):
    """#22 Levy-Flight LIF. Heavy-tailed noise (alpha-stable) for rare event detection."""
    _family = "f_lif"
    _description = "Levy alpha-stable noise: heavy-tailed spikes for rare but severe events."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.log_alpha_levy = nn.Parameter(torch.full((size,), math.log(1.5)))
        self.log_sigma = nn.Parameter(torch.full((size,), -1.0))

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t

        alpha_l = torch.sigmoid(self.log_alpha_levy) * 1.8 + 0.2
        sigma = self.log_sigma.exp()

        if self.training:
            u = torch.randn_like(mem)
            v = torch.randn_like(mem).abs().clamp(min=1e-6)
            noise = sigma * u / v.pow(1.0 / alpha_l.clamp(min=0.5))
            noise = noise.clamp(-5, 5)
        else:
            noise = 0.0

        mem = mem + noise
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem}


class HawkesLIF(BaseNeuron):
    """#23 Hawkes Process LIF. Self-exciting: each spike increases future spike probability."""
    _family = "f_lif"
    _description = "Self-exciting point process: each spike increases future spike probability."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.log_mu = nn.Parameter(torch.full((size,), -1.0))
        self.log_alpha_h = nn.Parameter(torch.full((size,), -0.5))
        self.log_beta_h = nn.Parameter(torch.full((size,), 0.5))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "intensity": torch.zeros(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t
        mu = F.softplus(self.log_mu)
        alpha_h = F.softplus(self.log_alpha_h)
        beta_h = F.softplus(self.log_beta_h)

        intensity = state["intensity"] * torch.exp(-beta_h) + mu
        lam = intensity + alpha_h * torch.sigmoid(mem - self.threshold * 0.5)
        prob = (1.0 - torch.exp(-lam)).clamp(0, 1)
        spk = spike_stochastic(prob, self.training)

        new_intensity = intensity + spk * alpha_h
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "intensity": new_intensity}


REGISTRY = {
    "Falpha-LIF": FalphaLIF,
    "Levy-LIF": LevyLIF,
    "Hawkes-LIF": HawkesLIF,
}
