"""
W-LIF Family: Transform-Domain LIF
Axis: Which mathematical transform does the neuron compute? (Beyond simple integration)
Models: Gabor-LIF (#27), Hilbert-LIF (#28), Wavelet-LIF (#29)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ..base import BaseNeuron, spike_hard


class GaborLIF(BaseNeuron):
    """#27 Gabor Filter LIF. Band-pass + localized: spikes on Gabor response exceeding threshold."""
    _family = "w_lif"
    _description = "Gabor filter response triggers spike. Frequency + time selective."

    def __init__(self, size, beta=0.95, threshold=1.0, kernel_len=16):
        super().__init__(size, beta, threshold)
        self.kernel_len = kernel_len
        self.log_f0 = nn.Parameter(torch.randn(size) * 0.3)
        self.log_sigma = nn.Parameter(torch.full((size,), math.log(4.0)))
        self.phi = nn.Parameter(torch.zeros(size))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "buffer": torch.zeros(batch_size, self.kernel_len, self.size, device=device),
        }

    def _gabor_kernel(self):
        f0 = torch.sigmoid(self.log_f0) * 0.5
        sigma = self.log_sigma.exp().clamp(min=1.0)
        t = torch.arange(self.kernel_len, device=f0.device, dtype=f0.dtype)
        t = t - self.kernel_len / 2
        t = t.unsqueeze(1).expand(-1, self.size)
        envelope = torch.exp(-t ** 2 / (2 * sigma ** 2))
        carrier = torch.cos(2 * math.pi * f0 * t + self.phi)
        return envelope * carrier

    def single_step(self, x_t, state):
        buf = torch.cat([state["buffer"][:, 1:, :], x_t.unsqueeze(1)], dim=1)
        kernel = self._gabor_kernel()
        response = (buf * kernel.unsqueeze(0)).sum(dim=1)

        mem = self.beta * state["mem"] + response.abs()
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "buffer": buf}


class HilbertLIF(BaseNeuron):
    """#28 Analytic Signal LIF. Envelope detection via FIR Hilbert proxy. Spike on envelope peak."""
    _family = "w_lif"
    _description = "Hilbert transform proxy: envelope detection, spike on amplitude peaks."

    def __init__(self, size, beta=0.95, threshold=1.0, fir_len=15):
        super().__init__(size, beta, threshold)
        self.fir_len = fir_len
        h = torch.zeros(fir_len)
        for k in range(fir_len):
            n = k - fir_len // 2
            if n % 2 != 0:
                h[k] = 2.0 / (math.pi * n)
        self.hilbert_fir = nn.Parameter(h.unsqueeze(1).expand(-1, size), requires_grad=True)

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "buffer": torch.zeros(batch_size, self.fir_len, self.size, device=device),
        }

    def single_step(self, x_t, state):
        buf = torch.cat([state["buffer"][:, 1:, :], x_t.unsqueeze(1)], dim=1)
        hilbert_out = (buf * self.hilbert_fir.unsqueeze(0)).sum(dim=1)
        envelope = torch.sqrt(x_t ** 2 + hilbert_out ** 2 + 1e-8)

        mem = self.beta * state["mem"] + envelope
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "buffer": buf}


class WaveletLIF(BaseNeuron):
    """#29 Wavelet Mother LIF. Single-scale CWT slice. Learnable scale for multi-resolution."""
    _family = "w_lif"
    _description = "Morlet wavelet: learnable scale for multi-resolution spike generation."

    def __init__(self, size, beta=0.95, threshold=1.0, kernel_len=16):
        super().__init__(size, beta, threshold)
        self.kernel_len = kernel_len
        self.log_scale = nn.Parameter(torch.full((size,), math.log(4.0)))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "buffer": torch.zeros(batch_size, self.kernel_len, self.size, device=device),
        }

    def _morlet_kernel(self):
        s = self.log_scale.exp().clamp(min=0.5)
        t = torch.arange(self.kernel_len, device=s.device, dtype=s.dtype)
        t = (t - self.kernel_len / 2).unsqueeze(1).expand(-1, self.size)
        t_scaled = t / s
        psi = torch.exp(-0.5 * t_scaled ** 2) * torch.cos(5 * t_scaled)
        psi = psi / (s.sqrt() + 1e-8)
        return psi

    def single_step(self, x_t, state):
        buf = torch.cat([state["buffer"][:, 1:, :], x_t.unsqueeze(1)], dim=1)
        kernel = self._morlet_kernel()
        response = (buf * kernel.unsqueeze(0)).sum(dim=1)

        mem = self.beta * state["mem"] + response.abs()
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "buffer": buf}


REGISTRY = {
    "Gabor-LIF": GaborLIF,
    "Hilbert-LIF": HilbertLIF,
    "Wavelet-LIF": WaveletLIF,
}
