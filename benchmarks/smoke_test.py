"""
Smoke test: instantiate every model, run a forward pass, report stats.
Usage: python benchmarks/smoke_test.py
"""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dikmen_neurons import NeuronRegistry


def smoke_test():
    print(NeuronRegistry.summary())
    print("\n" + "=" * 70)
    print("  SMOKE TEST: Forward pass for all models")
    print("=" * 70 + "\n")

    B, T, N = 4, 20, 64
    x = torch.randn(B, T, N)
    passed, failed = 0, 0
    results = []

    for name in NeuronRegistry.list_all():
        try:
            neuron = NeuronRegistry.create(name, size=N)
            neuron.train()
            spikes, state = neuron(x)
            assert spikes.shape == (B, T, N), f"Shape mismatch: {spikes.shape}"
            fr = spikes.mean().item()
            n_params = neuron.learnable_param_count
            results.append((name, neuron.family, n_params, fr, "ok"))
            passed += 1
        except Exception as e:
            results.append((name, "?", 0, 0, str(e)[:50]))
            failed += 1

    header = f"{'Model':<20} {'Family':<10} {'Params':>8} {'FR':>8} {'Status':<10}"
    print(header)
    print("-" * len(header))
    for name, fam, p, fr, status in results:
        sym = "pass" if status == "ok" else "FAIL"
        print(f"{name:<20} {fam:<10} {p:>8,} {fr:>8.4f} {sym:<10}")
        if status != "ok":
            print(f"  -> {status}")

    print(f"\n{'=' * 70}")
    print(f"  {passed} passed, {failed} failed, {passed + failed} total")
    print(f"{'=' * 70}")
    return failed == 0


if __name__ == "__main__":
    success = smoke_test()
    sys.exit(0 if success else 1)
