"""Stable, reproducible GCN(+variants) + MLP pipeline for grid-level EV charging demand.

See README.md at the package root for the design notes and the stability checklist.
"""

__version__ = "1.0.0"

from .config import Config, DataConfig, NormalizationConfig, TrainConfig  # noqa: F401
from .model import GCNMLP, ModelSpec  # noqa: F401

__all__ = ["Config", "DataConfig", "NormalizationConfig", "TrainConfig", "GCNMLP", "ModelSpec"]
