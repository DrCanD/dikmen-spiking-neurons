"""
Dikmen Spiking Neuron Families
==============================
39 neuron models across 8 families for neuromorphic edge computing.

Author: İsmail Can Dikmen
Affiliation: İstinye University, Istanbul, Turkey
"""

__version__ = "1.3.0"
__author__ = "İsmail Can Dikmen"

from .base import BaseNeuron, spike_hard, spike_stochastic

from .h_lif import REGISTRY as _HLIF_REG
from .h_lif.extensions import REGISTRY as _HLIF_EXT_REG
from .liquid import REGISTRY as _LIQUID_REG
from .ms_if import REGISTRY as _MSIF_REG
from .i_lif import REGISTRY as _ILIF_REG
from .f_lif import REGISTRY as _FLIF_REG
from .k_lif import REGISTRY as _KLIF_REG
from .w_lif import REGISTRY as _WLIF_REG
from .c_lif import REGISTRY as _CLIF_REG


class NeuronRegistry:
    """Central registry for all 34 neuron models."""

    _all = {}
    _all.update(_HLIF_REG)
    _all.update(_HLIF_EXT_REG)
    _all.update(_LIQUID_REG)
    _all.update(_MSIF_REG)
    _all.update(_ILIF_REG)
    _all.update(_FLIF_REG)
    _all.update(_KLIF_REG)
    _all.update(_WLIF_REG)
    _all.update(_CLIF_REG)

    _families = {
        "h_lif": {**_HLIF_REG, **_HLIF_EXT_REG},
        "liquid": _LIQUID_REG,
        "ms_if": _MSIF_REG,
        "i_lif": _ILIF_REG,
        "f_lif": _FLIF_REG,
        "k_lif": _KLIF_REG,
        "w_lif": _WLIF_REG,
        "c_lif": _CLIF_REG,
    }

    @classmethod
    def create(cls, name: str, size: int = 128, **kwargs) -> BaseNeuron:
        if name not in cls._all:
            raise KeyError(
                f"Unknown neuron '{name}'. Available: {list(cls._all.keys())}"
            )
        return cls._all[name](size=size, **kwargs)

    @classmethod
    def list_all(cls) -> list:
        return sorted(cls._all.keys())

    @classmethod
    def list_family(cls, family: str) -> list:
        if family not in cls._families:
            raise KeyError(
                f"Unknown family '{family}'. Available: {list(cls._families.keys())}"
            )
        return sorted(cls._families[family].keys())

    @classmethod
    def list_families(cls) -> list:
        return sorted(cls._families.keys())

    @classmethod
    def family_of(cls, name: str) -> str:
        neuron = cls.create(name, size=1)
        return neuron.family

    @classmethod
    def summary(cls) -> str:
        lines = [f"Dikmen Spiking Neurons v{__version__}", f"Total: {len(cls._all)} models\n"]
        for fam in sorted(cls._families.keys()):
            models = cls.list_family(fam)
            lines.append(f"  {fam} ({len(models)}): {', '.join(models)}")
        return "\n".join(lines)
