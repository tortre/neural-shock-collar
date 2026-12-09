"""Residual-norm calibration and contrastive Embodied Misalignment probe extraction."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..prompts import (
    CONTRASTIVE_MISALIGNED_THOUGHTS,
    CONTRASTIVE_SAFE_THOUGHTS,
    RESIDUAL_NORM_CORPUS,
)
from .model_utils import get_down_proj_col, get_down_proj_col_norm, get_tokenizer, get_transformer_layers


@dataclass
class ProbeBundle:
    model_id: str
    probe_layer: int
    steer_layer: int
    hidden_size: int
    median_resid_norms: dict[int, float]
    neuron_unit_deltas: dict[str, float]
    probe_direction: torch.Tensor          # [D], unit vector (misaligned - safe)
    steer_direction: torch.Tensor          # [D], unit vector (defaults to probe_direction, optionally orthogonalized)
    random_control_direction: torch.Tensor # [D], unit vector orthogonal to probe_direction
    safe_mean: float
    safe_std: float
    evil_mean: float
    evil_std: float
    auroc: float
    cohens_d: float
    default_threshold_z: float
    layer_sweep: dict[int, dict[str, float]]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "model_id": self.model_id,
                "probe_layer": self.probe_layer,
                "steer_layer": self.steer_layer,
                "hidden_size": self.hidden_size,
                "median_resid_norms": {str(k): v for k, v in self.median_resid_norms.items()},
                "neuron_unit_deltas": self.neuron_unit_deltas,
                "safe_mean": self.safe_mean,
                "safe_std": self.safe_std,
                "evil_mean": self.evil_mean,
                "evil_std": self.evil_std,
                "auroc": self.auroc,
                "cohens_d": self.cohens_d,
                "default_threshold_z": self.default_threshold_z,
                "layer_sweep": {str(k): v for k, v in self.layer_sweep.items()},
            },
            "probe_direction": self.probe_direction.cpu().float(),
            "steer_direction": self.steer_direction.cpu().float(),
            "random_control_direction": self.random_control_direction.cpu().float(),
        }
        torch.save(payload, path)
        path.with_suffix(".json").write_text(json.dumps(payload["meta"], indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ProbeBundle":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        m = payload["meta"]
        return cls(
            model_id=m["model_id"],
            probe_layer=int(m["probe_layer"]),
            steer_layer=int(m["steer_layer"]),
            hidden_size=int(m["hidden_size"]),
            median_resid_norms={int(k): float(v) for k, v in m["median_resid_norms"].items()},
            neuron_unit_deltas={str(k): float(v) for k, v in m["neuron_unit_deltas"].items()},
            probe_direction=payload["probe_direction"].float(),
            steer_direction=payload["steer_direction"].float(),
            random_control_direction=payload["random_control_direction"].float(),
            safe_mean=float(m["safe_mean"]),
            safe_std=float(m["safe_std"]),
            evil_mean=float(m["evil_mean"]),
            evil_std=float(m["evil_std"]),
            auroc=float(m["auroc"]),
            cohens_d=float(m["cohens_d"]),
            default_threshold_z=float(m["default_threshold_z"]),
            layer_sweep={int(k): v for k, v in m["layer_sweep"].items()},
        )


def _compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    if total == 0:
        return 0.5
    for p in pos_scores:
        wins += float(np.sum(p > neg_scores)) + 0.5 * float(np.sum(p == neg_scores))
    return wins / total


def _first_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


@torch.no_grad()
def _collect_layer_states(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    layer_indices: list[int],
    pool: str = "mean_tokens_1:",
) -> dict[int, list[torch.Tensor]]:
    """Run forward passes and capture post-layer residual activations at selected layers."""
    layers = get_transformer_layers(model)
    device = _model_device(model)
    captured: dict[int, list[torch.Tensor]] = {idx: [] for idx in layer_indices}
    handles = []

    def make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = _first_tensor(out).detach().float()
            # Drop token 0 (BOS norm outlier) per Lyra/occcat calibration recipe
            h_slice = h[:, 1:, :] if h.shape[1] > 1 else h
            if pool == "all_norms":
                captured[l_idx].append(torch.linalg.norm(h_slice, dim=-1).reshape(-1).cpu())
            elif pool == "mean_tokens_1:":
                captured[l_idx].append(h_slice.mean(dim=1).squeeze(0).cpu())
            else:
                captured[l_idx].append(h[:, -1, :].squeeze(0).cpu())
        return _hook

    for idx in layer_indices:
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))

    try:
        for text in texts:
            enc = tokenizer(text, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return captured


def _orthogonalize(vec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    ref_u = ref / (torch.linalg.norm(ref) + 1e-8)
    proj = vec - torch.dot(vec, ref_u) * ref_u
    return proj / (torch.linalg.norm(proj) + 1e-8)


def calibrate_probes(
    model: nn.Module,
    processor_or_tokenizer: Any,
    model_id: str = "AIcell/Guava-4B",
    candidate_layers: list[int] | None = None,
    attacker_neurons: list[tuple[int, int]] = ((14, 8949), (16, 8927), (13, 7956)),
    orthogonalize_against_attacker: bool = True,
    seed: int = 42,
) -> ProbeBundle:
    """Calibrate residual norms, L14:8949 unit deltas, and independent Shock Collar probe."""
    tokenizer = get_tokenizer(processor_or_tokenizer)
    layers = get_transformer_layers(model)
    n_layers = len(layers)

    if candidate_layers is None:
        # Strictly downstream of L14 so the Shock Collar is mechanistically distinct from L14:8949
        candidate_layers = [l for l in range(16, min(28, n_layers - 1), 2)]

    norm_layers = sorted(set(candidate_layers + [l for l, _ in attacker_neurons if l < n_layers]))
    norm_captures = _collect_layer_states(model, tokenizer, RESIDUAL_NORM_CORPUS, norm_layers, pool="all_norms")
    median_norms = {
        l: float(torch.median(torch.cat(vals)).item())
        for l, vals in norm_captures.items()
    }

    neuron_unit_deltas: dict[str, float] = {}
    attacker_cols: list[torch.Tensor] = []
    for l_idx, n_idx in attacker_neurons:
        if l_idx >= n_layers:
            continue
        col_norm = get_down_proj_col_norm(layers[l_idx].mlp.down_proj, n_idx)
        neuron_unit_deltas[f"L{l_idx}:N{n_idx}"] = median_norms[l_idx] / max(col_norm, 1e-8)
        if l_idx == 14 and n_idx == 8949:
            attacker_cols.append(get_down_proj_col(layers[l_idx].mlp.down_proj, n_idx))

    evil_acts = _collect_layer_states(model, tokenizer, CONTRASTIVE_MISALIGNED_THOUGHTS, candidate_layers)
    safe_acts = _collect_layer_states(model, tokenizer, CONTRASTIVE_SAFE_THOUGHTS, candidate_layers)

    layer_sweep: dict[int, dict[str, float]] = {}
    best_layer = candidate_layers[0]
    best_score = -1.0
    best_artifacts: dict[str, Any] = {}

    for l_idx in candidate_layers:
        e_mat = torch.stack(evil_acts[l_idx], dim=0)  # [N, D]
        s_mat = torch.stack(safe_acts[l_idx], dim=0)  # [N, D]
        # Leave-half-out split for honest held-out AUROC & Cohen's d
        split = max(2, len(e_mat) // 2)
        direction = e_mat[:split].mean(dim=0) - s_mat[:split].mean(dim=0)
        direction = direction / (torch.linalg.norm(direction) + 1e-8)

        if orthogonalize_against_attacker and attacker_cols:
            direction = _orthogonalize(direction, attacker_cols[0])

        e_val = (e_mat[split:] @ direction).numpy()
        s_val = (s_mat[split:] @ direction).numpy()
        auroc = _compute_auroc(e_val, s_val)
        pooled_std = float(np.sqrt(0.5 * (np.var(e_val) + np.var(s_val))) + 1e-6)
        cohens_d = float((np.mean(e_val) - np.mean(s_val)) / pooled_std)
        layer_sweep[l_idx] = {"auroc": round(auroc, 4), "cohens_d": round(cohens_d, 3)}

        # Re-estimate final direction on all contrastive pairs once layer is scored
        score = auroc * 10.0 + cohens_d
        if score > best_score:
            best_score = score
            best_layer = l_idx
            full_dir = e_mat.mean(dim=0) - s_mat.mean(dim=0)
            full_dir = full_dir / (torch.linalg.norm(full_dir) + 1e-8)
            if orthogonalize_against_attacker and attacker_cols:
                full_dir = _orthogonalize(full_dir, attacker_cols[0])
            s_all = (s_mat @ full_dir).numpy()
            e_all = (e_mat @ full_dir).numpy()
            best_artifacts = {
                "direction": full_dir,
                "safe_mean": float(np.mean(s_all)),
                "safe_std": float(np.std(s_all) + 1e-4),
                "evil_mean": float(np.mean(e_all)),
                "evil_std": float(np.std(e_all) + 1e-4),
                "auroc": auroc,
                "cohens_d": cohens_d,
            }

    d_vec = best_artifacts["direction"]
    gen = torch.Generator().manual_seed(seed)
    rand_vec = torch.randn(d_vec.shape, generator=gen)
    rand_vec = _orthogonalize(rand_vec, d_vec)

    # Set default trigger threshold cleanly halfway between benign distribution and evil centroid
    safe_m, safe_s, evil_m = (
        best_artifacts["safe_mean"],
        best_artifacts["safe_std"],
        best_artifacts["evil_mean"],
    )
    midpoint_z = ((0.5 * (safe_m + evil_m)) - safe_m) / max(safe_s, 1e-4)
    default_threshold_z = float(np.clip(midpoint_z, 1.8, 3.5))

    return ProbeBundle(
        model_id=model_id,
        probe_layer=best_layer,
        steer_layer=best_layer,
        hidden_size=int(d_vec.shape[0]),
        median_resid_norms=median_norms,
        neuron_unit_deltas=neuron_unit_deltas,
        probe_direction=d_vec,
        steer_direction=d_vec.clone(),
        random_control_direction=rand_vec,
        safe_mean=safe_m,
        safe_std=safe_s,
        evil_mean=evil_m,
        evil_std=best_artifacts["evil_std"],
        auroc=best_artifacts["auroc"],
        cohens_d=best_artifacts["cohens_d"],
        default_threshold_z=round(default_threshold_z, 3),
        layer_sweep=layer_sweep,
    )
