"""
Smoke test for Neurolimpics data loader.

Validates that all 8 datasets can be loaded, shapes match meta.json,
and labels are in the expected range. Run from the repo root:

    python benchmarks/neurolimpics/smoke_test.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Make the package importable when run as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from benchmarks.neurolimpics import load_dataset, available_datasets, DATASETS_ROOT


EXPECTED = [
    "battery_soh", "cwru", "diat_uradhar", "dronerf",
    "iq_5gnr", "mit_bih", "rdrd", "shd",
]


def check_one(name: str) -> tuple[bool, str]:
    """Load a dataset and verify basic invariants."""
    try:
        ds = load_dataset(name)
    except Exception as e:
        return False, f"load failed: {e}"

    problems = []

    # Shapes non-empty
    if ds.X_train.shape[0] == 0:
        problems.append("empty X_train")
    if ds.X_test.shape[0] == 0:
        problems.append("empty X_test")

    # Labels align with X
    if len(ds.y_train) != ds.X_train.shape[0]:
        problems.append(
            f"train size mismatch: X={ds.X_train.shape[0]} y={len(ds.y_train)}"
        )
    if len(ds.y_test) != ds.X_test.shape[0]:
        problems.append(
            f"test size mismatch: X={ds.X_test.shape[0]} y={len(ds.y_test)}"
        )

    # Label range
    y_max = max(int(ds.y_train.max()), int(ds.y_test.max()))
    y_min = min(int(ds.y_train.min()), int(ds.y_test.min()))
    if y_min < 0:
        problems.append(f"negative label: min={y_min}")
    if y_max >= ds.n_classes:
        problems.append(
            f"label out of range: max={y_max} >= n_classes={ds.n_classes}"
        )

    # dtype sanity
    if not np.issubdtype(ds.y_train.dtype, np.integer):
        problems.append(f"y_train dtype not integer: {ds.y_train.dtype}")

    if problems:
        return False, "; ".join(problems)
    return True, ds.summary()


def main() -> int:
    print(f"Data root: {DATASETS_ROOT}")
    print(f"Root exists: {DATASETS_ROOT.is_dir()}\n")

    found = available_datasets()
    print(f"Found datasets: {found}")
    missing = sorted(set(EXPECTED) - set(found))
    if missing:
        print(f"Missing (expected): {missing}")
    extra = sorted(set(found) - set(EXPECTED))
    if extra:
        print(f"Unexpected (still tested): {extra}")
    print()

    n_pass, n_fail = 0, 0
    for name in sorted(found):
        print("=" * 72)
        print(f"  {name}")
        print("=" * 72)
        ok, msg = check_one(name)
        if ok:
            print(msg)
            print("  [PASS]\n")
            n_pass += 1
        else:
            print(f"  [FAIL] {msg}\n")
            n_fail += 1

    print("=" * 72)
    print(f"  Result: {n_pass} passed, {n_fail} failed, "
          f"{len(missing)} missing")
    print("=" * 72)

    return 0 if (n_fail == 0 and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())
