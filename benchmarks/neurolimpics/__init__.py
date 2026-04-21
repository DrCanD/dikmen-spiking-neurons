"""
Neurolimpics
============
Real-data benchmark suite for the Dikmen Spiking Neuron library.

Two layers:
  1. Microprobe: synthetic diagnostic signals to fingerprint each neuron's
     transfer function (step, sine sweep, chirp, burst, impulse, phase shift).
  2. Characterize: real-world datasets covering diverse signal physics.

Datasets (8):
  SHD           audio spike-native
  CWRU          vibration
  MIT-BIH       biomedical ECG (multi-lead)
  DIAT-uRadHAR  radar micro-Doppler (2D)
  Battery SoH   electrochemical drift
  DroneRF       RF I/Q timeseries
  IQ-5GNR       OFDM-like with noise
  RDRD          radar range-Doppler (2D)

Author: İsmail Can Dikmen
Affiliation: İstinye University, Istanbul, Turkey
"""

__version__ = "0.1.0"

from .data.loader import load_dataset, available_datasets, DATASETS_ROOT

__all__ = ["load_dataset", "available_datasets", "DATASETS_ROOT"]
