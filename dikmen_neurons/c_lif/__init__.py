"""
C-LIF Family: Cardiac / ECG-Grounded Spiking Neurons
Axis: Which cardiac biophysical or signal-processing property is encoded
      into the spike-generation mechanism?

Models:
    RaF-LIF   (#35) Resonate-and-Fire — complex eigenvalue subthreshold dynamics,
                    natural resonance with quasi-periodic cardiac rhythms
                    (Izhikevich 2001).
    Refr-LIF  (#36) Absolute + relative refractory period — biophysical
                    analogue of cardiac myocyte refractoriness.
    PM-LIF    (#37) Pacemaker LIF with intrinsic depolarizing (I_f "funny")
                    current — SA-node automaticity, fires without input.
    QRS-LIF   (#38) Derivative-gated LIF — Pan–Tompkins-style R-peak
                    detector via learnable difference kernel + envelope.
    HRV-LIF   (#39) Inter-spike-interval variance memory — spikes on
                    rhythm irregularity, heart-rate-variability anomaly
                    signal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ..base import BaseNeuron, spike_hard


class RaFLIF(BaseNeuron):
    """#35 Resonate-and-Fire LIF.

    Two-dimensional subthreshold dynamics with a damped oscillation:
        V[t+1] = V[t] + (b * V[t] - w * U[t]) + x
        U[t+1] = U[t] + (w * V[t] + b * U[t])
    where b < 0 (decay) and w > 0 (angular frequency). A spike is produced
    when V exceeds threshold; both V and U are reset. This is the discrete-
    time analogue of Izhikevich's resonate-and-fire neuron (2001). Unlike a
    pure leaky integrator, the neuron is selective to input *frequencies*
    near w/(2*pi), which fits the narrow-band rhythmic structure of ECG.
    """
    _family = "c_lif"
    _description = "Resonate-and-fire: complex-eigenvalue subthreshold, rhythm-selective."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        # b controls damping (negative), w controls angular frequency (positive).
        self.log_neg_b = nn.Parameter(torch.full((size,), math.log(0.05)))
        self.log_w     = nn.Parameter(torch.full((size,), math.log(0.30)))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "u":   torch.zeros(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        b = -self.log_neg_b.exp()                    # strictly negative
        w =  self.log_w.exp()                        # strictly positive
        v = state["mem"]
        u = state["u"]
        v_new = v + b * v - w * u + x_t
        u_new = u + w * v + b * u
        spk = spike_hard(v_new, self.threshold)
        v_new = v_new * (1.0 - spk)
        u_new = u_new * (1.0 - spk)
        return spk, {"mem": v_new, "u": u_new}


class RefrLIF(BaseNeuron):
    """#36 Refractory-Period LIF.

    Standard LIF membrane plus a refractory counter. After a spike the
    neuron enters an absolute refractory period (input ignored) followed
    by a relative refractory period in which the threshold is elevated.
    Cardiac myocytes have refractory periods long enough (~200-300 ms) to
    prevent re-entrant arrhythmias; this neuron carries that property as
    an inductive bias.
    """
    _family = "c_lif"
    _description = "Absolute + relative refractory period, cardiac-myocyte analogue."

    def __init__(self, size, beta=0.95, threshold=1.0,
                 abs_refr=3, rel_refr=5, rel_factor=0.6):
        super().__init__(size, beta, threshold)
        self.abs_refr  = abs_refr
        self.rel_refr  = rel_refr
        self.log_beta  = nn.Parameter(torch.full((size,), math.log(beta / (1 - beta))))
        # Learnable relative-refractory threshold boost (multiplicative).
        self.logit_rel_factor = nn.Parameter(torch.full((size,), math.log(rel_factor / (1 - rel_factor))))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem":   torch.zeros(batch_size, self.size, device=device),
            "refr":  torch.zeros(batch_size, self.size, device=device),  # counter
        }

    def single_step(self, x_t, state):
        beta = torch.sigmoid(self.log_beta)
        rel_factor = torch.sigmoid(self.logit_rel_factor)  # in (0, 1)

        refr = state["refr"]
        in_abs = (refr > self.rel_refr).float()            # within absolute period
        in_rel = ((refr > 0) & (refr <= self.rel_refr)).float()

        # Input gated off during absolute refractory period.
        drive = x_t * (1.0 - in_abs)
        mem = beta * state["mem"] + drive
        # Membrane clamped to rest during absolute refractory period — the
        # biophysical state after an action potential.
        mem = mem * (1.0 - in_abs)

        # Threshold boosted during relative refractory period.
        boost = 1.0 + rel_factor * in_rel
        thr = self.threshold * boost

        spk = spike_hard(mem, thr)
        mem = mem - spk * thr

        # Refractory counter: reset to abs+rel on spike, else decrement.
        new_refr = torch.where(
            spk.bool(),
            torch.full_like(refr, float(self.abs_refr + self.rel_refr)),
            torch.clamp(refr - 1.0, min=0.0),
        )
        return spk, {"mem": mem, "refr": new_refr}


class PMLIF(BaseNeuron):
    """#37 Pacemaker LIF (I_f funny-current analogue).

    Adds a slow intrinsic depolarizing current that is active whenever the
    membrane sits below threshold. Under zero external input the neuron
    still drifts upward and fires periodically, emulating SA-node
    automaticity. External input modulates the intrinsic rate.
    """
    _family = "c_lif"
    _description = "Intrinsic pacemaker: fires without input, models SA-node automaticity."

    def __init__(self, size, beta=0.95, threshold=1.0, i_funny=0.08, v_rest=0.0):
        super().__init__(size, beta, threshold)
        self.v_rest      = v_rest
        self.log_i_funny = nn.Parameter(torch.full((size,), math.log(i_funny)))
        self.log_beta    = nn.Parameter(torch.full((size,), math.log(beta / (1 - beta))))

    def single_step(self, x_t, state):
        beta = torch.sigmoid(self.log_beta)
        i_f  = self.log_i_funny.exp()                       # strictly positive
        v = state["mem"]
        # Funny current flows in the full subthreshold range, as in SA-node biophysics:
        # it is active while the membrane is below the firing threshold and vanishes
        # immediately after a spike through the reset.
        below = (v < self.threshold).float()
        i_drive = i_f * below
        mem = beta * v + x_t + i_drive
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem}


class QRSLIF(BaseNeuron):
    """#38 QRS-Derivative LIF.

    Short learnable difference kernel (FIR) that approximates the Pan–
    Tompkins QRS-detector front-end: bandpass-like derivative followed by
    squaring and a leaky integrator that fires on R-peaks. Useful as an
    R-peak-locked encoder in ECG pipelines and as an interpretable
    first-layer feature detector.
    """
    _family = "c_lif"
    _description = "Derivative + squaring: Pan-Tompkins-style R-peak spike detector."

    def __init__(self, size, beta=0.95, threshold=1.0, kernel_len=5):
        super().__init__(size, beta, threshold)
        self.kernel_len = kernel_len
        # Initialise as a 5-tap symmetric derivative: [-1, -2, 0, 2, 1] / 8.
        h = torch.tensor([-1.0, -2.0, 0.0, 2.0, 1.0]) / 8.0
        if kernel_len != 5:
            h = torch.linspace(-1.0, 1.0, kernel_len)
        self.diff_fir = nn.Parameter(h.unsqueeze(1).expand(-1, size).clone())

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem":    torch.zeros(batch_size, self.size, device=device),
            "buffer": torch.zeros(batch_size, self.kernel_len, self.size, device=device),
        }

    def single_step(self, x_t, state):
        buf = torch.cat([state["buffer"][:, 1:, :], x_t.unsqueeze(1)], dim=1)
        d = (buf * self.diff_fir.unsqueeze(0)).sum(dim=1)   # derivative estimate
        energy = d * d                                      # square
        mem = self.beta * state["mem"] + energy
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem, "buffer": buf}


class HRVLIF(BaseNeuron):
    """#39 Heart-Rate-Variability LIF.

    Tracks the running mean and variance of inter-spike intervals (ISI).
    The neuron integrates as a standard LIF, but its *output* spike is
    gated by a secondary variable that accumulates deviation of the
    latest ISI from the running mean. A spike therefore signals a rhythm
    anomaly — an ectopic beat, a missed beat, or an abrupt rate change.
    This model is closer to a detector than a primary encoder and is
    typically placed downstream of a QRS-LIF or similar R-peak source.
    """
    _family = "c_lif"
    _description = "ISI-variance tracker: spikes on heart-rhythm anomalies."

    def __init__(self, size, beta=0.95, threshold=1.0, ema_rate=0.05):
        super().__init__(size, beta, threshold)
        self.logit_ema = nn.Parameter(torch.full((size,), math.log(ema_rate / (1 - ema_rate))))
        self.log_sensitivity = nn.Parameter(torch.zeros(size))  # scaling of |ISI - mean|

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem":        torch.zeros(batch_size, self.size, device=device),
            "isi":        torch.zeros(batch_size, self.size, device=device),  # steps since last spike
            "isi_mean":   torch.zeros(batch_size, self.size, device=device),
            "dev_accum":  torch.zeros(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        # Standard LIF front-end to count "beats" from the upstream signal.
        mem = self.beta * state["mem"] + x_t
        beat = spike_hard(mem, self.threshold)
        mem = mem - beat * self.threshold

        # Update ISI counter: +1 each step, reset on beat (carry old ISI).
        isi_now = state["isi"] + 1.0
        ema = torch.sigmoid(self.logit_ema)

        # When a beat occurs, blend current ISI into running mean.
        isi_mean_new = torch.where(
            beat.bool(),
            (1 - ema) * state["isi_mean"] + ema * isi_now,
            state["isi_mean"],
        )

        # Deviation accumulator: grows proportional to |ISI - mean| at each beat.
        sens = F.softplus(self.log_sensitivity)
        dev_step = beat * sens * (isi_now - state["isi_mean"]).abs()
        dev_accum = self.beta * state["dev_accum"] + dev_step
        spk = spike_hard(dev_accum, self.threshold)
        dev_accum = dev_accum - spk * self.threshold

        # Reset ISI counter on beat.
        isi_new = torch.where(beat.bool(), torch.zeros_like(isi_now), isi_now)

        return spk, {
            "mem":       mem,
            "isi":       isi_new,
            "isi_mean":  isi_mean_new,
            "dev_accum": dev_accum,
        }


REGISTRY = {
    "RaF-LIF":  RaFLIF,
    "Refr-LIF": RefrLIF,
    "PM-LIF":   PMLIF,
    "QRS-LIF":  QRSLIF,
    "HRV-LIF":  HRVLIF,
}
