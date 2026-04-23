"""
C-LIF (Cardiac) family tests.

Verifies for every C-LIF model:
    1. forward pass returns correctly shaped spikes and a dict state
    2. spikes are binary (0 or 1)
    3. family tag equals "c_lif"
    4. gradient flows through at least one learnable parameter

Plus a few model-specific invariants:
    - PM-LIF fires periodically even with zero input (intrinsic pacemaker)
    - Refr-LIF never fires on two consecutive timesteps (absolute refractory)
    - QRS-LIF responds more strongly to a step transient than to a flat signal

Run with:
    python tests/test_c_lif.py
or:
    pytest tests/test_c_lif.py -v
"""

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dikmen_neurons import NeuronRegistry
from dikmen_neurons.c_lif import REGISTRY as C_LIF_REGISTRY


B, T, N = 4, 50, 32
torch.manual_seed(0)


def _forward_gradcheck(name, cls):
    neuron = cls(size=N)
    neuron.train()
    x = torch.randn(B, T, N, requires_grad=False)
    spikes, state = neuron(x)

    assert spikes.shape == (B, T, N), f"{name}: bad shape {spikes.shape}"
    assert isinstance(state, dict) and "mem" in state, f"{name}: state missing 'mem'"

    # Binary spikes (forward pass uses Heaviside).
    vals = torch.unique(spikes).tolist()
    assert set(v for v in vals).issubset({0.0, 1.0}), f"{name}: non-binary spikes {vals}"

    # Family tag.
    assert neuron.family == "c_lif", f"{name}: family='{neuron.family}', expected 'c_lif'"

    # Gradient flow: loss backward should populate at least one parameter grad.
    if neuron.learnable_param_count > 0:
        loss = spikes.sum()
        loss.backward()
        any_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in neuron.parameters()
        )
        assert any_grad, f"{name}: no gradient flowed to learnable parameters"


def test_pm_lif_intrinsic_firing():
    neuron = NeuronRegistry.create("PM-LIF", size=N)
    neuron.eval()
    x = torch.zeros(1, 200, N)
    with torch.no_grad():
        spikes, _ = neuron(x)
    assert spikes.sum().item() > 0, "PM-LIF should fire on zero input (intrinsic pacemaker)"


def test_refr_lif_absolute_refractory():
    # abs_refr=3, rel_refr=5 by default -> after a spike, at least the next step must be silent.
    neuron = NeuronRegistry.create("Refr-LIF", size=N)
    neuron.eval()
    # Strong constant drive that would fire every step in a plain LIF.
    x = torch.full((1, 40, N), 5.0)
    with torch.no_grad():
        spikes, _ = neuron(x)

    # No two consecutive timesteps may both contain a spike at the same neuron.
    consecutive = (spikes[:, :-1, :] * spikes[:, 1:, :]).sum().item()
    assert consecutive == 0, f"Refr-LIF fired on consecutive steps ({consecutive} violations)"


def test_qrs_lif_derivative_selectivity():
    neuron = NeuronRegistry.create("QRS-LIF", size=N)
    neuron.eval()

    flat = torch.ones(1, 60, N)
    step = torch.ones(1, 60, N)
    step[:, 30:, :] = 5.0                # sharp transient

    with torch.no_grad():
        s_flat, _ = neuron(flat)
        s_step, _ = neuron(step)

    assert s_step.sum().item() > s_flat.sum().item(), (
        "QRS-LIF should fire more on a step transient than on a flat signal"
    )


def main():
    print(f"Testing {len(C_LIF_REGISTRY)} C-LIF models...")
    for name, cls in C_LIF_REGISTRY.items():
        _forward_gradcheck(name, cls)
        print(f"  {name:<10} pass")

    print("\nModel-specific invariants:")
    test_pm_lif_intrinsic_firing();        print("  PM-LIF   intrinsic-firing       pass")
    test_refr_lif_absolute_refractory();   print("  Refr-LIF absolute-refractory    pass")
    test_qrs_lif_derivative_selectivity(); print("  QRS-LIF  derivative-selectivity pass")

    print("\nAll C-LIF tests passed.")


if __name__ == "__main__":
    main()
