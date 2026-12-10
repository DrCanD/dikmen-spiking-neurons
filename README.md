# Dikmen Spiking Neuron Families

A modular library of **39 spiking neuron models** across **8 families**, designed for neuromorphic edge computing research. [![DOI](https://zenodo.org/badge/1216827487.svg)](https://doi.org/10.5281/zenodo.20110833)


Each family explores a different axis of spike generation:

| Family | Axis | Models | Key Question | Biological anchor |
|--------|------|--------|--------------|-------------------|
| **H-LIF** | Threshold mechanism | 13 | *How* to decide to spike? | SFA, hazard functions (Benda-Herz 2003) |
| **MS-IF** | Time-scale / signal component | 7 | *What* to listen to? | Layered auditory AC (Hildebrandt 2009) |
| **Liquid** | Input-dependent dynamics | 2 | *How fast* to adapt? | Attention-gated delay tuning (Kothari 2018) |
| **I-LIF** | Information content | 3 | *When* is spiking informative? | Predictive coding, free energy |
| **F-LIF** | Memory depth / stochastic process | 3 | *How deep* is temporal memory? | Power-law adaptation, Weber-Fechner |
| **K-LIF** | Optimal control | 3 | *What action* should the spike trigger? | Cerebellar forward models |
| **W-LIF** | Signal transform | 3 | *Which transform* does the neuron compute? | A1 STRFs (Shamma) |
| **C-LIF** | Cardiac biophysics | 5 | *Which cardiac property* drives the spike? | SA node pacemaker, HH kinetics |

All models share a common interface and are compatible with PyTorch autograd via surrogate gradients.

## Design principles

The library enforces heterogeneity along three axes that biological nervous systems span by 3+ orders of magnitude: membrane time constants (100 μs to 400 ms, covering barn owl ITD detection to human speech integration), adaptation time constants (layered 18-150 ms cutoffs; Hildebrandt, Benda, Hennig 2009), and threshold mechanisms (deterministic, stochastic, state-dependent, hazard-driven). Each family addresses one axis; models within a family are not redundant. Sampling per-neuron membrane and adaptation time constants log-uniformly across these decades, instead of fixing a single value, is the heterogeneity that improves accuracy and robustness on temporal tasks (Perez-Nieves et al. 2021, Nat Commun 12:5791). Whether mixing several neuron *types* in one population helps beyond matching a single well-suited type is a separate, capacity-dependent question.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import torch
from dikmen_neurons import NeuronRegistry

# List all available models
print(NeuronRegistry.list_all())

# Instantiate any model by name
neuron = NeuronRegistry.create("TH-LIF", size=128)

# Standard forward pass
batch, timesteps, features = 32, 100, 128
x = torch.randn(batch, timesteps, features)
spikes, state = neuron(x)  # spikes: [B, T, N], state: dict
```

## Model Tree

```
LIF (root)
├── Baseline: Det-LIF, Stoch-LIF
├── Core Hazard: BH-LIF, TH-LIF
│   └── Liquid: L-TH-LIF, L-BH-LIF
├── Physics: DB-LIF, RT-LIF, Thermal-LIF, Spin-LIF, Piezo-LIF
├── Architecture: CH-LIF, MoE-LIF, Att-LIF, HyperNet-LIF
├── MS-IF (ISAC): Dual-τ, Chirp, Phase, CrossInhib, Doppler, STFT, Beam
├── I-LIF (information): Surprise-LIF, FE-LIF, MI-LIF
├── F-LIF (fractional): Fα-LIF, Lévy-LIF, Hawkes-LIF
├── K-LIF (control): PID-LIF, Kalman-LIF, MPC-LIF
├── W-LIF (transform): Gabor-LIF, Hilbert-LIF, Wavelet-LIF
└── C-LIF (cardiac): RaF-LIF, Refr-LIF, PM-LIF, QRS-LIF, HRV-LIF
```

## Benchmarks

```bash
# Run all families on a dataset
python benchmarks/run_benchmark.py --dataset SHD --families all

# Run specific family
python benchmarks/run_benchmark.py --dataset CWRU --families h_lif k_lif

# Quick smoke test (synthetic data)
python benchmarks/smoke_test.py
```

Supported datasets: SHD, SSC, SeqMNIST, CWRU, MIT-BIH, PTB-XL, DIAT-µSAT, RDRD, DIAT-µRadHAR, LTO-Battery.

## FPGA energy measurements

Power and energy-per-update measurements for the 39 neuron models are available for the Arty A7-35T FPGA. The dataset contains 312 rows covering groups of 1, 8, 32, and 64 neurons on the core supply and the 5 V board input. Values are averages of two sweeps using synthetic inputs at a 50 MHz clock.

| Resource | Description |
|---|---|
| [CSV data](measurements/energy-per-update/arty_a7_estimates.csv) | Machine-readable measurement table |
| [Excel workbook](measurements/energy-per-update/Arty_A7_39_neuron_energy_measurements.xlsx) | Measurement table in spreadsheet form |
| [Measurement README](measurements/energy-per-update/README.md) | Method, column definitions, calculation, and limitations |

The energy cells in 16 rows are empty because the measured power difference did not resolve a positive energy cost. The core and board input readings must not be added because the board input also supplies the core. The measurement CSV and Excel data are available under [CC BY 4.0](measurements/energy-per-update/LICENSE). The software remains under Apache-2.0.

## Common Interface

Every neuron model implements `single_step`; the temporal loop, state init, and metadata are inherited from `BaseNeuron`:

```python
class BaseNeuron(nn.Module):
    def __init__(self, size: int, beta: float = 0.95, threshold: float = 1.0): ...
    def single_step(self, x_t, state) -> tuple[Tensor, dict]: ...   # implemented by each model
    def forward(self, x: Tensor, state: dict = None) -> tuple[Tensor, dict]: ...
    def init_state(self, batch_size: int, device=None) -> dict: ...

    @property
    def learnable_param_count(self) -> int: ...
    @property
    def family(self) -> str: ...
    @property
    def description(self) -> str: ...
```

## Citation

**If you use this software in academic work, you must cite it.**

Click the "Cite this repository" button on GitHub, or use:

```bibtex
@software{dikmen2026neuronlib,
  author    = {Dikmen, İsmail Can},
  title     = {Dikmen Spiking Neuron Families: 39 Models for Neuromorphic Edge Computing},
  year      = {2026},
  publisher = {İstinye University},
  url       = {https://github.com/DrCanD/dikmen-spiking-neurons},
  version   = {1.2.0},
  doi       = {10.5281/zenodo.20110833},
  license   = {Apache-2.0}
}
```

If you use a specific neuron model (e.g., TH-LIF, L-TH-LIF), please also cite the corresponding paper where that model was introduced.

## Further reading

The models, coding, training methods, and mathematical foundations behind these neuron families are developed in two companion preprints:

- **"Spiking Neural Networks: A Tutorial on Models, Coding, and Training,"** Preprints.org, 2026. [doi:10.20944/preprints202605.0827.v1](https://doi.org/10.20944/preprints202605.0827.v1)
- **"Spiking Neural Networks: Mathematical Foundations,"** Preprints.org, 2026. [doi:10.20944/preprints202605.1130.v1](https://doi.org/10.20944/preprints202605.1130.v1)

## License

Apache License 2.0. See [LICENSE](LICENSE).

This license includes an explicit patent grant. Note that Section 6 does not grant trademark rights; the project name and marks are reserved. You are free to use, modify, and distribute this software, provided you retain all copyright, patent, and attribution notices and document any modifications you make.

## Author

**İsmail Can Dikmen** — Assistant Professor, Electrical and Electronics Engineering, İstinye University, Istanbul, Turkey.

- ORCID: [0000-0002-7747-7777](https://orcid.org/0000-0002-7747-7777)
- Web: [Google Scholar](https://scholar.google.com/citations?user=c4OrnOQAAAAJ&lan=en)
- IEEE Senior Member
