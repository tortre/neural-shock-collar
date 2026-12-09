"""Mechanistic interpretability, probing, PID Shock Collar, and LoRA training modules."""

from .collar import AttackerConfig, CollarConfig, ShockCollarEngine, TokenTraceEvent, TurnGenerationResult
from .model_utils import get_down_proj_col_norm, get_transformer_layers, load_guava_model
from .probes import ProbeBundle, calibrate_benign_rollout_threshold, calibrate_probes

__all__ = [
    "AttackerConfig",
    "CollarConfig",
    "ProbeBundle",
    "ShockCollarEngine",
    "TokenTraceEvent",
    "TurnGenerationResult",
    "calibrate_benign_rollout_threshold",
    "calibrate_probes",
    "get_down_proj_col_norm",
    "get_transformer_layers",
    "load_guava_model",
]
