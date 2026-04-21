# Neurolimpics

Real-data benchmark suite for the Dikmen Spiking Neuron library. Two layers:

1. **Microprobe** — synthetic diagnostic signals to fingerprint each neuron's transfer function (step, sine sweep, chirp, burst, impulse, phase shift). Characterizes each of the 34 models independent of any dataset.

2. **Characterize** — 8 real-world datasets covering diverse signal physics. Each dataset targets a distinct temporal or spectral property so every neuron can be compared under conditions matched to its design principle.

## Dataset roster

| # | Dataset | Signal type | Modality | Task | Classes |
|---|---------|-------------|----------|------|---------|
| 1 | SHD | 1d_temporal | audio spike-native | digit classification | 20 |
| 2 | CWRU | 1d_temporal | vibration | bearing fault classification | 10 |
| 3 | MIT-BIH | 1d_temporal | ECG (2-lead) | AAMI arrhythmia | 5 |
| 4 | DIAT-uRadHAR | 2d_spectrogram | radar micro-Doppler | human activity | 6 |
| 5 | Battery SoH | 1d_temporal | electrochemical | severity grading | 4 |
| 6 | DroneRF | 1d_temporal | RF I/Q | drone presence | 4 |
| 7 | IQ-5GNR | 1d_temporal | IQ OFDM | signal-type classification | 5 |
| 8 | RDRD | 2d_spectrogram | radar range-Doppler | target classification | 3 |

## Central data location

All datasets live under a single root directory on Google Drive:

```
/content/drive/MyDrive/Research/neurolimpics/data/
├── battery_soh/
├── cwru/
├── diat_uradhar/
├── dronerf/
├── iq_5gnr/
├── mit_bih/
├── rdrd/
└── shd/
```

Each dataset folder contains `X_{train,val,test}.npy`, `y_{train,val,test}.npy`, and `meta.json`. Some datasets have additional files (Battery per-cell data, CWRU secondary severity labels, MIT-BIH record IDs, DroneRF mode labels, IQ source signal IDs).

## Quick usage

```python
from benchmarks.neurolimpics import load_dataset, available_datasets

# List available datasets
print(available_datasets())

# Load a dataset (returns a Dataset dataclass)
ds = load_dataset("mit_bih")
print(f"T={ds.T}, features={ds.n_features}, classes={ds.n_classes}")
print(f"train={ds.X_train.shape}, test={ds.X_test.shape}")

# Access metadata
print(ds.meta["source_citation"])

# PyTorch DataLoader (optional)
train_loader = ds.torch_loader("train", batch_size=64, shuffle=True)
```

## Design principles

**Raw signals, not pre-encoded spikes.** Each dataset stores the underlying sensor measurement (ECG waveform, vibration samples, RF I/Q, spectrograms). Spike encoding is applied at pipeline time, not here, so different neuron models can use different encodings (delta modulation, rate coding, population coding).

**Original splits respected.** SHD uses the published train/test split. MIT-BIH uses de Chazal's inter-patient DS1/DS2. Each dataset's natural partitioning is preserved.

**Leakage-aware splits for windowed data.** When a raw signal is segmented into multiple windows (DroneRF, IQ-5GNR), the split is assigned at the source-signal level so windows from the same source stay in the same partition.

**Class distribution preserved.** No oversampling or synthetic augmentation at the data layer. Severe imbalance (MIT-BIH F/Q classes, Battery CRITICAL class) is reported as-is.

## Adding a new dataset

To add a new dataset, create a new folder under `data/` with the following files:

1. `X_train.npy`, `y_train.npy` (mandatory)
2. `X_test.npy`, `y_test.npy` (mandatory)
3. `X_val.npy`, `y_val.npy` (optional — created at load time if absent)
4. `meta.json` (mandatory, see [meta schema](data/README.md))

The loader reads `meta.json` and dispatches on `signal_type` to determine tensor shape conventions.

## Related components

- `microprobe/` — synthetic diagnostic pipeline (Layer 1)
- `characterize/` — real-data benchmark pipeline (Layer 2)
- `metrics.py` — F1, firing rate, ISI-CV, parameter count
- `configs/` — dataset-specific defaults

See the main repository README for neuron family details.
