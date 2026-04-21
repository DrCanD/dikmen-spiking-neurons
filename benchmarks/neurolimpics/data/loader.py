"""
Unified dataset loader for Neurolimpics.

Reads each dataset's meta.json from a central root directory and returns
a Dataset dataclass with X/y splits and metadata. A single generic loader
handles all eight datasets by dispatching on `signal_type` from the meta file.

Usage:
    from benchmarks.neurolimpics import load_dataset, available_datasets

    print(available_datasets())           # ['battery_soh', 'cwru', ...]
    ds = load_dataset("mit_bih")          # Dataset(X_train, y_train, ..., meta)
    print(ds.T, ds.n_features, ds.n_classes)

The root directory is resolved in this order:
    1. environment variable NEUROLIMPICS_DATA_ROOT
    2. /content/drive/MyDrive/Research/neurolimpics/data (Colab default)
    3. ~/neurolimpics-data
    4. ./neurolimpics-data

To override, set NEUROLIMPICS_DATA_ROOT before importing this module.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np


# ───── Root resolution ─────

def _resolve_root() -> Path:
    """Return the first existing candidate data root."""
    env = os.environ.get("NEUROLIMPICS_DATA_ROOT")
    candidates = [
        env,
        "/content/drive/MyDrive/Research/neurolimpics/data",
        os.path.expanduser("~/neurolimpics-data"),
        "./neurolimpics-data",
    ]
    for c in candidates:
        if c and os.path.isdir(c):
            return Path(c)
    # Return the Colab default even if missing; load_dataset will error with
    # a useful message downstream
    return Path("/content/drive/MyDrive/Research/neurolimpics/data")


DATASETS_ROOT: Path = _resolve_root()


# ───── Dataset container ─────

@dataclass
class Dataset:
    """
    Container for a loaded Neurolimpics dataset.

    All tensors are numpy arrays in raw sensor format (not encoded to spikes).
    Shape conventions depend on signal_type:
        1d_temporal     : X has shape (N, T) or (N, T, F) or (N, F, T)
        2d_spectrogram  : X has shape (N, H, W) or (N, C, H, W)
        complex_iq      : X has shape (N, T) complex-valued
        rf_timeseries   : X has shape (N, T) float

    See ds.meta['files'][key]['shape'] for the actual on-disk shape per split.
    """
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    meta: dict

    # Optional — may be None if dataset has no pre-defined val split
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None

    # Extra arrays loaded on demand (record IDs, source signal IDs, cell IDs,
    # secondary labels). Keys: filename stem (e.g. "rec_id_train", "y4_test").
    extras: dict = field(default_factory=dict)

    # ---- Convenience accessors derived from meta ----

    @property
    def T(self) -> Optional[int]:
        return self.meta.get("T")

    @property
    def n_features(self) -> Optional[int]:
        return self.meta.get("n_features")

    @property
    def n_classes(self) -> int:
        return self.meta["n_classes"]

    @property
    def signal_type(self) -> str:
        return self.meta["signal_type"]

    @property
    def modality(self) -> str:
        return self.meta.get("modality", "unknown")

    @property
    def has_val(self) -> bool:
        return self.X_val is not None

    def summary(self) -> str:
        lines = [
            f"Dataset: {self.name} ({self.meta.get('full_name', '')})",
            f"  signal_type : {self.signal_type}",
            f"  modality    : {self.modality}",
            f"  T x features: {self.T} x {self.n_features}",
            f"  n_classes   : {self.n_classes}",
            f"  train       : X={self.X_train.shape}, y={self.y_train.shape}",
        ]
        if self.has_val:
            lines.append(f"  val         : X={self.X_val.shape}, y={self.y_val.shape}")
        lines.append(f"  test        : X={self.X_test.shape}, y={self.y_test.shape}")
        if self.extras:
            lines.append(f"  extras      : {sorted(self.extras.keys())}")
        return "\n".join(lines)

    def torch_loader(
        self,
        split: str,
        batch_size: int = 64,
        shuffle: Optional[bool] = None,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        """
        Return a torch DataLoader for the given split.

        Requires PyTorch. Raises ImportError if torch is unavailable.
        """
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as e:
            raise ImportError(
                "PyTorch not installed; torch_loader() requires torch"
            ) from e

        if split == "train":
            X, y = self.X_train, self.y_train
            if shuffle is None:
                shuffle = True
        elif split == "val":
            if not self.has_val:
                raise ValueError(
                    f"Dataset '{self.name}' has no val split; "
                    f"create one manually from the train set."
                )
            X, y = self.X_val, self.y_val
            if shuffle is None:
                shuffle = False
        elif split == "test":
            X, y = self.X_test, self.y_test
            if shuffle is None:
                shuffle = False
        else:
            raise ValueError(f"Unknown split '{split}'. Use train/val/test.")

        X_t = torch.from_numpy(X).float() if np.issubdtype(X.dtype, np.floating) \
            else torch.from_numpy(X)
        y_t = torch.from_numpy(y).long()
        return DataLoader(
            TensorDataset(X_t, y_t),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )


# ───── Public API ─────

def available_datasets(root: Optional[Path | str] = None) -> list[str]:
    """Return the names of datasets present under the data root."""
    root = Path(root) if root is not None else DATASETS_ROOT
    if not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "meta.json").exists():
            out.append(child.name)
    return out


def load_dataset(
    name: str,
    root: Optional[Path | str] = None,
    load_extras: bool = True,
) -> Dataset:
    """
    Load a Neurolimpics dataset by name.

    Parameters
    ----------
    name : str
        Dataset folder name (e.g. "mit_bih", "cwru", "shd").
    root : Path or str, optional
        Override the central data root. If None, uses DATASETS_ROOT.
    load_extras : bool
        If True, also load auxiliary arrays mentioned in meta['files']
        beyond the standard X_{train,val,test}/y_{train,val,test} set.

    Returns
    -------
    Dataset
        Dataclass with X/y splits, metadata, and optional extras.
    """
    root = Path(root) if root is not None else DATASETS_ROOT
    ds_dir = root / name
    if not ds_dir.is_dir():
        available = available_datasets(root)
        raise FileNotFoundError(
            f"Dataset '{name}' not found under {root}. "
            f"Available: {available}"
        )

    meta_path = ds_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta.json in {ds_dir}")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    # Two storage conventions:
    #   (a) X_{split}.npy / y_{split}.npy per split (most datasets)
    #   (b) combined.npz with X, y, (soh, cell_id, ...) for LOBO datasets
    #       (battery_soh uses this for the all-in-one option)
    combined_path = ds_dir / "combined.npz"
    has_split_files = (ds_dir / "X_train.npy").exists()

    if has_split_files:
        X_train = np.load(ds_dir / "X_train.npy")
        y_train = np.load(ds_dir / "y_train.npy")
        X_test = np.load(ds_dir / "X_test.npy")
        y_test = np.load(ds_dir / "y_test.npy")

        # val is optional
        X_val = y_val = None
        if (ds_dir / "X_val.npy").exists() and (ds_dir / "y_val.npy").exists():
            X_val = np.load(ds_dir / "X_val.npy")
            y_val = np.load(ds_dir / "y_val.npy")

    elif combined_path.exists():
        # Combined archive (e.g. battery_soh for non-LOBO use)
        with np.load(combined_path, allow_pickle=True) as z:
            if "X" not in z.files or "y" not in z.files:
                raise ValueError(
                    f"{combined_path} has no X/y keys; found {list(z.files)}"
                )
            X_full = z["X"]
            y_full = z["y"].astype(np.int64)

        # Naive stratified split at load time (seed=42, 70/15/15)
        X_train, y_train, X_val, y_val, X_test, y_test = _stratified_split(
            X_full, y_full, ratios=(0.70, 0.15, 0.15), seed=42
        )
    else:
        raise FileNotFoundError(
            f"Neither X_train.npy nor combined.npz found in {ds_dir}"
        )

    extras: dict = {}
    if load_extras:
        # Auxiliary arrays: anything in the folder that isn't standard
        standard = {
            "X_train.npy", "X_val.npy", "X_test.npy",
            "y_train.npy", "y_val.npy", "y_test.npy",
            "combined.npz", "meta.json", "source_metadata.json",
        }
        for f in ds_dir.iterdir():
            if f.is_file() and f.suffix == ".npy" and f.name not in standard:
                try:
                    extras[f.stem] = np.load(f)
                except Exception as e:
                    # Non-fatal; just skip
                    extras[f"{f.stem}__error"] = str(e)

    return Dataset(
        name=name,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        meta=meta,
        extras=extras,
    )


# ───── Internal helpers ─────

def _stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    ratios: tuple = (0.70, 0.15, 0.15),
    seed: int = 42,
):
    """Simple stratified 3-way split used for combined.npz datasets."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        train_idx.extend(idx[:n_tr])
        val_idx.extend(idx[n_tr:n_tr + n_val])
        test_idx.extend(idx[n_tr + n_val:])
    train_idx = np.array(train_idx); rng.shuffle(train_idx)
    val_idx = np.array(val_idx);     rng.shuffle(val_idx)
    test_idx = np.array(test_idx);   rng.shuffle(test_idx)
    return (
        X[train_idx], y[train_idx],
        X[val_idx],   y[val_idx],
        X[test_idx],  y[test_idx],
    )
