"""
Neurolimpics data loading.

The public API is `load_dataset(name)`, which reads `meta.json` from the
central datasets root and returns a Dataset dataclass with X/y splits
and metadata.
"""

from .loader import load_dataset, available_datasets, Dataset, DATASETS_ROOT

__all__ = ["load_dataset", "available_datasets", "Dataset", "DATASETS_ROOT"]
