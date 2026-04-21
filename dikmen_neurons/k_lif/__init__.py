"""
K-LIF Family: Control-Theoretic LIF
Axis: Neuron as optimal controller. Spike = control action.
Models: PID-LIF (#24), Kalman-LIF (#25), MPC-LIF (#26)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import BaseNeuron, spike_hard, spike_stochastic


class PIDLIF(BaseNeuron):
    """#24 PID-Controller LIF. Membrane = PID error signal. Spike = correction command."""
    _family = "k_lif"
    _description = "PID control: proportional + integral + derivative error drives spike."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.K_p = nn.Parameter(torch.full((size,), 1.0))
        self.K_i = nn.Parameter(torch.full((size,), 0.1))
        self.K_d = nn.Parameter(torch.full((size,), 0.05))
        self.setpoint = nn.Parameter(torch.full((size,), 0.0))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "integral": torch.zeros(batch_size, self.size, device=device),
            "prev_error": torch.zeros(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        error = self.setpoint - x_t
        integral = state["integral"] + error
        derivative = error - state["prev_error"]

        mem = self.K_p * error + self.K_i * integral + self.K_d * derivative
        spk = spike_hard(mem, self.threshold)

        integral = integral * (1 - spk * 0.5)
        return spk, {"mem": mem, "integral": integral, "prev_error": error}


class KalmanLIF(BaseNeuron):
    """#25 Kalman Filter LIF. Internal state estimator. Spike on innovation exceeding threshold."""
    _family = "k_lif"
    _description = "Kalman filter inside neuron: spikes on statistically significant innovation."

    def __init__(self, size, beta=0.95, threshold=1.0):
        super().__init__(size, beta, threshold)
        self.A = nn.Parameter(torch.eye(size) * 0.95 + torch.randn(size, size) * 0.01)
        self.H = nn.Parameter(torch.eye(size) + torch.randn(size, size) * 0.01)
        self.log_Q = nn.Parameter(torch.full((size,), -2.0))
        self.log_R = nn.Parameter(torch.full((size,), -1.0))

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        return {
            "mem": torch.zeros(batch_size, self.size, device=device),
            "x_hat": torch.zeros(batch_size, self.size, device=device),
            "P_diag": torch.ones(batch_size, self.size, device=device),
        }

    def single_step(self, x_t, state):
        x_hat = state["x_hat"]
        P = state["P_diag"]
        Q = self.log_Q.exp()
        R = self.log_R.exp()

        x_pred = (self.A @ x_hat.unsqueeze(-1)).squeeze(-1)
        P_pred = P + Q

        S = P_pred + R
        K = P_pred / S.clamp(min=1e-6)
        innovation = x_t - (self.H @ x_pred.unsqueeze(-1)).squeeze(-1)

        x_hat_new = x_pred + K * innovation
        P_new = (1 - K) * P_pred

        normalized_innov = innovation.abs() / S.sqrt().clamp(min=1e-6)
        mem = self.beta * state["mem"] + normalized_innov
        spk = spike_hard(mem, self.threshold)
        mem = mem - spk * self.threshold

        return spk, {"mem": mem, "x_hat": x_hat_new, "P_diag": P_new}


class MPCLIF(BaseNeuron):
    """#26 Model Predictive Control LIF. Plans N steps ahead, spikes when predicted cost is high."""
    _family = "k_lif"
    _description = "MPC: looks N steps ahead, spikes when intervention is cost-optimal."

    def __init__(self, size, beta=0.95, threshold=1.0, horizon=4):
        super().__init__(size, beta, threshold)
        self.horizon = horizon
        self.log_Q = nn.Parameter(torch.full((size,), 0.0))
        self.log_R = nn.Parameter(torch.full((size,), -1.0))
        self.dynamics = nn.Linear(size, size)
        self.ref = nn.Parameter(torch.zeros(size))

    def single_step(self, x_t, state):
        mem = self.beta * state["mem"] + x_t
        Q = self.log_Q.exp()
        R = self.log_R.exp()

        cost_spike = torch.zeros_like(mem)
        cost_no_spike = torch.zeros_like(mem)
        x_s = mem - self.threshold
        x_n = mem

        for k in range(self.horizon):
            cost_spike = cost_spike + Q * (x_s - self.ref) ** 2
            cost_no_spike = cost_no_spike + Q * (x_n - self.ref) ** 2
            x_s = torch.sigmoid(self.dynamics(x_s)) * self.beta * x_s
            x_n = torch.sigmoid(self.dynamics(x_n)) * self.beta * x_n

        cost_spike = cost_spike + R
        advantage = cost_no_spike - cost_spike
        prob = torch.sigmoid(advantage)
        spk = spike_stochastic(prob, self.training)
        mem = mem - spk * self.threshold
        return spk, {"mem": mem}


REGISTRY = {
    "PID-LIF": PIDLIF,
    "Kalman-LIF": KalmanLIF,
    "MPC-LIF": MPCLIF,
}
