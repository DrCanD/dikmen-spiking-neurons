# Neurolimpics Data Layout

## Central root

```
$NEUROLIMPICS_DATA_ROOT
├── battery_soh/
├── cwru/
├── diat_uradhar/
├── dronerf/
├── iq_5gnr/
├── mit_bih/
├── rdrd/
└── shd/
```

Default root on Colab: `/content/drive/MyDrive/Research/neurolimpics/data`

To override: set `NEUROLIMPICS_DATA_ROOT` before importing the loader.

## Per-dataset folder layout

Each folder contains at minimum:

```
<dataset_name>/
├── X_train.npy    # (N, ...) float or int
├── y_train.npy    # (N,)     int64
├── X_test.npy
├── y_test.npy
└── meta.json      # describes shape, classes, source, split policy
```

Optional:

```
├── X_val.npy      # some datasets (DIAT-uRadHAR, DroneRF, IQ-5GNR, RDRD)
├── y_val.npy
├── rec_id_train.npy / rec_id_test.npy        # MIT-BIH record IDs (inter-patient grouping)
├── y4_train.npy / y4_test.npy                # CWRU 4-class severity (secondary task)
├── y_mode_train.npy / y_mode_val.npy / ...   # DroneRF mode classification (secondary)
├── src_id_train.npy / src_id_val.npy / ...   # IQ-5GNR source signal IDs (windowing origin)
├── combined.npz                              # Battery SoH all-in-one (for non-LOBO use)
├── per_cell/                                 # Battery SoH per-cell files (for LOBO CV)
├── source_metadata.json                      # Battery SoH original preprocessing metadata
```

The loader's `load_extras=True` flag reads all auxiliary `.npy` files into the `Dataset.extras` dict, keyed by filename stem.

## meta.json schema

Required fields:

| Field | Type | Description |
|-------|------|-------------|
| `name` | str | Dataset folder name (must match directory) |
| `full_name` | str | Human-readable title |
| `signal_type` | str | One of: `1d_temporal`, `2d_spectrogram`, `complex_iq`, `rf_timeseries` |
| `modality` | str | Free text: `vibration`, `ecg`, `radar_micro_doppler`, etc. |
| `T` | int or null | Timesteps in one example |
| `n_features` | int or null | Feature count per timestep |
| `n_classes` | int | Number of classes in the primary task |
| `split_policy` | str | Human-readable description of how train/val/test were assigned |
| `source_citation` | str | Dataset origin citation |
| `preprocessing` | str | Pipeline applied before saving |
| `files` | dict | Per-file shape and dtype inventory |
| `train_size`, `test_size` | int | Sample counts per split |
| `train_class_distribution`, `test_class_distribution` | dict | Per-class sample counts |
| `copied_at` | str | ISO timestamp of preprocessing |

Optional fields:

| Field | Type | Description |
|-------|------|-------------|
| `val_size`, `val_class_distribution` | int, dict | If val split exists |
| `classes` | list or dict | Human-readable class names |
| `sampling_rate_hz` | float or null | For time-domain datasets |
| `val_policy` | str | How val is obtained if no explicit val files |
| `tasks` | dict | Multi-task metadata (CWRU, DroneRF have secondary tasks) |
| `notes` | str | Free-form notes |

## Storage conventions

**Raw signals, not pre-encoded spikes.** Each dataset stores sensor measurements in their native form. Spike encoding (delta, rate, population) is applied at the neuron pipeline level, not here.

**Original splits respected.** Where a dataset has an authoritative train/test split (SHD's official split, MIT-BIH's inter-patient DS1/DS2), it is preserved byte-exact. Where the dataset has no standard split, stratified 70/15/15 with seed=42 is used.

**Leakage-aware splits for windowed data.** For DroneRF and IQ-5GNR, each raw signal is segmented into multiple windows. The split is assigned at the source-signal level so all windows from one source stay in the same partition. The source IDs are saved alongside X/y so downstream code can aggregate predictions per source if needed.

**No class balancing at storage time.** Imbalanced distributions (MIT-BIH F/Q, Battery CRITICAL-heavy) are stored as-is. Class weights or resampling belong in the training pipeline, not the data layer.

## Dataset-specific notes

### shd
Spike-native, no encoding applied. Each example is `(100, 700)` event counts per 10-ms cochleagram frame. Official train/test split from Cramer et al. 2020.

### cwru
`(1024,)` drive-end accelerometer window. Two labels available: 10-class fault type (`y_*.npy`, primary) and 4-class severity (`y4_*.npy`, secondary). Split follows pilot H-LIF convention (stratified 80/20, seed=42).

### mit_bih
`(200, 2)` beat window, z-score normalized per record. 5-class AAMI mapping. Inter-patient DS1/DS2 split (de Chazal et al. 2004). Record IDs saved separately for record-aware cross-validation.

### diat_uradhar
`(64, 64)` micro-Doppler spectrogram, 6 military activity classes. NISAC pipeline preprocessing. Includes pre-computed val split.

### battery_soh
Two storage formats:
- `combined.npz` — all 14,750 cycles with `X` `(N, 3, 300)` (V/I/P channels), `y`, `soh`, `cell_id`. Used for non-LOBO protocols.
- `per_cell/LTO-{1..8}.npz` and `LMO-1.npz` — one file per cell, for LOBO cross-validation.

Loader uses `combined.npz` by default (stratified 70/15/15 at load time).

### dronerf
`(4096,)` RF I/Q window, 100 random windows per source CSV, per-window z-score. 4-class drone presence (Background/AR/Bebop/Phantom). Mode classification available as secondary task (`y_mode_*.npy`). Segment-level split policy (whole CSVs assigned to one split).

### iq_5gnr
`(1760,)` OFDM-like signal, no framing (each sample is one short signal). 5-class balanced. Per-sample z-score. Stratified 70/15/15. Source signal IDs `src_id_*.npy` are present (trivially equal to sample index for this dataset; kept for API consistency across datasets that do windowing).

### rdrd
`(64, 64)` range-Doppler map, 3 classes (Car/Drone/Person). FMCW 8.75 GHz. NISAC pipeline preprocessing. Includes pre-computed val split.

## Adding a new dataset

1. Create `<dataset_name>/` under the central root.
2. Save `X_{train,test}.npy`, `y_{train,test}.npy` (and optionally val) as numpy arrays.
3. Write `meta.json` with at least the required fields above.
4. Verify with:
   ```python
   from benchmarks.neurolimpics import load_dataset
   ds = load_dataset("<dataset_name>")
   print(ds.summary())
   ```
