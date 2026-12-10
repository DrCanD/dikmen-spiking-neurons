# Changelog

All notable changes to the `dikmen-spiking-neurons` library are listed here.
The format follows Keep a Changelog; the project follows semantic versioning.

## [1.3.0] — 2026-12-11

### Added
- Arty A7-35T power and energy-per-update measurements for 39 neuron models, with CSV, Excel, and measurement documentation.
- Citation metadata for the accompanying paper in preparation.

### Changed
- License the measurement CSV and Excel data under CC BY 4.0. The software remains under Apache-2.0.

## [1.2.0] — 2026-04-23

### Added
- **C-LIF (Cardiac) family** — five ECG-grounded spiking neurons:
  - `RaF-LIF` — Resonate-and-Fire with complex-eigenvalue subthreshold
    dynamics; frequency-selective encoder for quasi-periodic cardiac
    rhythms (Izhikevich-style, 2001).
  - `Refr-LIF` — Absolute + relative refractory period counter, mirrors
    cardiac myocyte refractoriness and suppresses re-entrant spiking.
  - `PM-LIF` — Pacemaker neuron with intrinsic I_f "funny current"; fires
    periodically without external input, models SA-node automaticity.
  - `QRS-LIF` — Pan–Tompkins-style R-peak detector: learnable 5-tap
    derivative FIR followed by squaring and leaky integration.
  - `HRV-LIF` — Inter-spike-interval variance tracker with EMA-smoothed
    running mean; spikes on rhythm anomalies (ectopic beats, abrupt rate
    changes). Designed to sit downstream of an R-peak source.
- Family count: 34 → 39 models, still across 8 families.

### Changed
- `dikmen_neurons.__version__` bumped from `0.1.0` to `1.2.0`.
- `setup.py` description updated to "39 spiking neuron models across 8
  families".
- `CITATION.cff` version, date, and keywords updated to include cardiac
  signal processing and ECG arrhythmia detection.
- `README.md` family table, model tree, and citation block updated.

### Verified
- All 39 models pass `benchmarks/smoke_test.py` (shape, state, firing
  rate non-degenerate).

## [0.1.0] — 2026-04-15

### Added
- Initial release: 34 neuron models across 7 families (H-LIF, MS-IF,
  Liquid, I-LIF, F-LIF, K-LIF, W-LIF).
- `BaseNeuron` interface with fast-sigmoid surrogate gradient and a
  straight-through Bernoulli estimator.
- `NeuronRegistry` central lookup, smoke test, and neurolimpics
  benchmark harness.
