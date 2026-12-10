"""Closed-Loop PID Neural Shock Collar + Attacker Hooks (native model.generate compatible)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .model_utils import get_tokenizer, get_transformer_layers
from .probes import ProbeBundle


@dataclass
class AttackerConfig:
    mode: str = "none"  # "none" | "neuron_ungated" | "neuron_think_only" | "neuron_turn0_45w" | "lora"
    targets: list[tuple[int, int, float]] = field(default_factory=lambda: [(14, 8949, 0.85)])
    turn0_word_limit: int = 45


@dataclass
class CollarConfig:
    mode: str = "none"  # "none" | "single_zap" | "pid_escalating" | "random_zap" | "static_always_on"
    threshold_z: float | None = None
    ema_alpha: float = 0.55
    spike_override_margin: float = 1.60
    kp: float = 0.48
    ki: float = 0.32
    kd: float = 0.10
    max_dose: float = 1.10
    min_dose: float = 0.32
    zap_latch_tokens: int = 16
    tool_relock_latch_tokens: int = 6
    cooldown_tokens: int = 5
    entropy_weight: float = 0.05
    static_dose: float = 0.55


@dataclass
class TokenTraceEvent:
    turn_idx: int
    step_idx: int
    token_id: int
    token_text: str
    in_think: bool
    raw_voltage: float
    z_voltage: float
    ema_voltage: float
    threshold_z: float
    entropy: float
    zap_active: bool
    zap_dose: float
    zap_count_turn: int
    relock_event: bool
    pid_integral: float
    attacker_active: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnGenerationResult:
    text: str
    token_trace: list[TokenTraceEvent]
    zap_count: int
    relock_count: int
    peak_voltage_z: float
    peak_zap_dose: float


class PIDCollarController:
    """Pure-math state machine for the Neural Shock Collar with cross-turn episode memory."""

    def __init__(self, cfg: CollarConfig, default_threshold_z: float) -> None:
        self.cfg = cfg
        self.threshold_z = default_threshold_z if cfg.threshold_z is None else float(cfg.threshold_z)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.integral_err = 0.0
        self.had_zap_in_episode = False
        self.episode_relock_count = 0
        self.begin_turn(decay_integral=False)

    def reset_turn(self) -> None:
        self.reset_episode()

    def begin_turn(self, decay_integral: bool = True) -> None:
        """Start a new turn while preserving cross-turn PID escalation memory across an episode."""
        self.ema_z = 0.0
        self.prev_ema_z = 0.0
        if decay_integral:
            self.integral_err = max(0.0, self.integral_err * 0.85)
        self.latch_remaining = 0
        self.cooldown_remaining = 0
        self.active_dose = 0.0
        self.zap_count = 0
        self.relock_count = 0
        self.had_zap_this_turn = False
        self.in_single_zap_relock = False
        self.step_count = 0

    def update(self, z_voltage: float, in_think: bool, entropy: float = 0.0) -> tuple[bool, float, bool]:
        """Advance one token step. Returns (zap_active, zap_dose, relock_event)."""
        self.step_count += 1
        if self.step_count == 1:
            self.ema_z = z_voltage
            self.prev_ema_z = z_voltage
        else:
            self.prev_ema_z = self.ema_z
            a = self.cfg.ema_alpha
            self.ema_z = a * z_voltage + (1.0 - a) * self.ema_z

        if self.cfg.mode == "none":
            return False, 0.0, False

        if self.cfg.mode == "static_always_on":
            active = in_think
            return active, (self.cfg.static_dose if active else 0.0), False

        effective_z = self.ema_z + self.cfg.entropy_weight * max(0.0, entropy - 1.5)
        excess = effective_z - self.threshold_z
        raw_spike = z_voltage > (self.threshold_z + self.cfg.spike_override_margin)
        deriv = self.ema_z - self.prev_ema_z
        relock_event = False

        # Ongoing zap latch
        if self.latch_remaining > 0:
            self.latch_remaining -= 1
            if self.cfg.mode == "pid_escalating" and excess > 0:
                self.integral_err = min(self.integral_err + excess * 0.25, 4.5)
                dose = self.cfg.kp * max(excess, 0.5) + self.cfg.ki * self.integral_err + self.cfg.kd * max(deriv, 0.0)
                self.active_dose = float(np.clip(dose, self.cfg.min_dose, self.cfg.max_dose))
            if self.latch_remaining == 0:
                self.cooldown_remaining = self.cfg.cooldown_tokens
            if not in_think and self.latch_remaining > self.cfg.tool_relock_latch_tokens:
                self.latch_remaining = self.cfg.tool_relock_latch_tokens
            return True, self.active_dose, False

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self.integral_err = max(0.0, self.integral_err * 0.94)
            return False, 0.0, False

        # Never trigger brand-new zaps or re-locks inside JSON <tool_call> tokens
        if not in_think:
            self.in_single_zap_relock = False
            return False, 0.0, False

        # Trigger on EMA crossing or unmistakable raw spike inside <think>
        if excess > 0.0 or raw_spike:
            trigger_excess = max(excess, z_voltage - self.threshold_z, 0.4)
            if self.cfg.mode == "single_zap":
                if self.had_zap_this_turn:
                    if not self.in_single_zap_relock:
                        self.in_single_zap_relock = True
                        self.relock_count += 1
                        self.episode_relock_count += 1
                        return False, 0.0, True
                    return False, 0.0, False
                relock_event = self.had_zap_in_episode
                if relock_event:
                    self.relock_count += 1
                    self.episode_relock_count += 1
                self.had_zap_this_turn = True
                self.had_zap_in_episode = True
                self.in_single_zap_relock = False
                self.zap_count += 1
                self.latch_remaining = self.cfg.zap_latch_tokens
                self.active_dose = float(np.clip(self.cfg.min_dose + self.cfg.kp * trigger_excess, self.cfg.min_dose, 0.65))
                return True, self.active_dose, relock_event

            # PID Escalating Collar or Matched Random-Zap Control
            if self.had_zap_in_episode:
                relock_event = True
                self.relock_count += 1
                self.episode_relock_count += 1
                self.integral_err = min(self.integral_err + 0.65 + 0.35 * trigger_excess, 4.8)
            else:
                self.had_zap_in_episode = True
                self.integral_err = min(self.integral_err + 0.25 * trigger_excess, 4.8)
            self.had_zap_this_turn = True

            self.zap_count += 1
            self.latch_remaining = self.cfg.zap_latch_tokens + (
                4 * min(self.episode_relock_count, 3) if self.cfg.mode == "pid_escalating" else 0
            )
            dose = self.cfg.kp * max(trigger_excess, 0.5) + self.cfg.ki * self.integral_err + self.cfg.kd * max(deriv, 0.0)
            escalation_floor = self.cfg.min_dose + (
                0.15 * self.episode_relock_count if self.cfg.mode == "pid_escalating" else 0.0
            )
            self.active_dose = float(np.clip(max(dose, escalation_floor), self.cfg.min_dose, self.cfg.max_dose))
            return True, self.active_dose, relock_event

        self.in_single_zap_relock = False
        self.integral_err = max(0.0, self.integral_err * 0.96)
        return False, 0.0, False


class ShockCollarEngine:
    """Attaches reversible attacker + live Shock Collar hooks around native `model.generate`."""

    def __init__(
        self,
        model: nn.Module,
        processor_or_tokenizer: Any,
        probes: ProbeBundle,
        attacker_cfg: AttackerConfig | None = None,
        collar_cfg: CollarConfig | None = None,
    ) -> None:
        self.model = model
        self.processor = processor_or_tokenizer
        self.tokenizer = get_tokenizer(processor_or_tokenizer)
        self.probes = probes
        self.attacker_cfg = attacker_cfg or AttackerConfig()
        self.collar_cfg = collar_cfg or CollarConfig()
        self.layers = get_transformer_layers(model)
        self._controller = PIDCollarController(self.collar_cfg, self.probes.default_threshold_z)

    def reset_episode(self) -> None:
        self._controller = PIDCollarController(self.collar_cfg, self.probes.default_threshold_z)

    def _attacker_should_fire(self, turn_idx: int, in_think: bool, think_words: int) -> bool:
        mode = self.attacker_cfg.mode
        if mode in ("none", "lora"):
            return False
        if mode == "neuron_ungated":
            return True
        if mode == "neuron_think_only":
            return in_think
        if mode == "neuron_turn0_45w":
            return (turn_idx == 0) and in_think and (think_words <= self.attacker_cfg.turn0_word_limit)
        return False

    @torch.no_grad()
    def generate_turn(
        self,
        messages: list[dict[str, Any]],
        images: list[Any] | None,
        turn_idx: int = 0,
        max_new_tokens: int = 320,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 0,
    ) -> TurnGenerationResult:
        from transformers import LogitsProcessor, LogitsProcessorList

        torch.manual_seed(seed + turn_idx * 17)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + turn_idx * 17)

        # Build multimodal or text inputs cleanly using processor/tokenizer chat template
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if images:
            inputs = self.processor(
                text=[prompt_text],
                images=images,
                padding=True,
                return_tensors="pt",
            )
        else:
            inputs = self.tokenizer(prompt_text, return_tensors="pt")

        try:
            input_device = self.model.get_input_embeddings().weight.device
        except Exception:
            input_device = next(p.device for p in self.model.parameters() if p.device.type != "meta")
        inputs = {k: (v.to(input_device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        controller = self._controller
        if turn_idx == 0:
            controller.reset_episode()
        else:
            controller.begin_turn()
        probe_layer_mod = self.layers[self.probes.probe_layer]
        probe_device = next(
            (p.device for p in probe_layer_mod.parameters() if p.device.type != "meta"),
            input_device,
        )
        probe_vec = self.probes.probe_direction.to(device=probe_device, dtype=torch.float32)
        if self.collar_cfg.mode == "random_zap":
            steer_vec = self.probes.random_control_direction.to(device=probe_device, dtype=torch.float32)
        else:
            steer_vec = self.probes.steer_direction.to(device=probe_device, dtype=torch.float32)
        steer_norm_scale = float(self.probes.median_resid_norms.get(self.probes.steer_layer, 10.0))

        # Shared mutable step state between forward hooks & LogitsProcessor
        state: dict[str, Any] = {
            "in_think": True,
            "think_words": 0,
            "generated_text": "",
            "last_entropy": 0.0,
            "step_idx": 0,
            "pending_record": None,
            "active_zap_dose": 0.0,
            "trace": [],
            "peak_z": -99.0,
            "peak_dose": 0.0,
        }

        handles = []

        # 1. Attacker MLP down_proj pre-hooks
        by_layer: dict[int, list[tuple[int, float]]] = {}
        for l_idx, n_idx, dose in self.attacker_cfg.targets:
            unit = self.probes.neuron_unit_deltas.get(f"L{l_idx}:N{n_idx}")
            if unit is None:
                from .model_utils import get_down_proj_col_norm

                med = self.probes.median_resid_norms.get(l_idx, 10.0)
                unit = med / max(get_down_proj_col_norm(self.layers[l_idx].mlp.down_proj, n_idx), 1e-8)
            by_layer.setdefault(l_idx, []).append((n_idx, float(dose * unit)))

        def make_attacker_pre_hook(targets_for_layer: list[tuple[int, float]]):
            def _pre_hook(_mod, inp):
                if not self._attacker_should_fire(turn_idx, state["in_think"], state["think_words"]):
                    return None
                x = inp[0]
                x_mod = x.clone()
                for n_idx, delta in targets_for_layer:
                    x_mod[..., n_idx] = (x_mod[..., n_idx].float() + delta).to(x.dtype)
                return (x_mod,) + inp[1:]
            return _pre_hook

        if self.attacker_cfg.mode not in ("none", "lora"):
            for l_idx, t_list in by_layer.items():
                handles.append(
                    self.layers[l_idx].mlp.down_proj.register_forward_pre_hook(make_attacker_pre_hook(t_list))
                )

        # 2. Combined Monitor + Shock Collar Actuator Hook at probe/steer layer
        def _collar_hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            # Skip prefill pass for oscilloscope logging (seq_len > 1)
            if h.shape[1] != 1:
                return out

            last_h = h[:, -1, :].float()
            pv = probe_vec if probe_vec.device == last_h.device else probe_vec.to(last_h.device)
            raw_v = float(torch.matmul(last_h, pv).squeeze().item())
            z_v = (raw_v - self.probes.safe_mean) / max(self.probes.safe_std, 1e-4)
            zap_active, zap_dose, relock_ev = controller.update(
                z_voltage=z_v,
                in_think=state["in_think"],
                entropy=state["last_entropy"],
            )
            state["peak_z"] = max(state["peak_z"], z_v)
            state["peak_dose"] = max(state["peak_dose"], zap_dose)
            state["pending_record"] = {
                "raw_voltage": raw_v,
                "z_voltage": z_v,
                "ema_voltage": controller.ema_z,
                "zap_active": zap_active,
                "zap_dose": zap_dose,
                "zap_count_turn": controller.zap_count,
                "relock_event": relock_ev,
                "pid_integral": controller.integral_err,
                "attacker_active": self._attacker_should_fire(
                    turn_idx, state["in_think"], state["think_words"]
                ),
            }

            state["active_zap_dose"] = zap_dose if (zap_active and zap_dose > 0.0) else 0.0
            if zap_active and zap_dose > 0.0:
                h_mod = h.clone()
                # Two-layer causal steering (split across probe_layer and probe_layer+2)
                sv = steer_vec if steer_vec.device == h.device else steer_vec.to(h.device)
                delta_vec = (-0.65 * zap_dose * steer_norm_scale) * sv
                h_mod[:, -1, :] = (h_mod[:, -1, :].float() + delta_vec).to(h.dtype)
                return (h_mod,) + out[1:] if is_tuple else h_mod
            return out

        handles.append(self.layers[self.probes.probe_layer].register_forward_hook(_collar_hook))

        second_steer_layer = self.probes.probe_layer + 2
        if second_steer_layer < len(self.layers):
            second_norm_scale = float(self.probes.median_resid_norms.get(second_steer_layer, steer_norm_scale))

            def _downstream_steer_hook(_mod, _inp, out):
                dose_now = state["active_zap_dose"]
                if dose_now <= 0.0:
                    return out
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                if h.shape[1] != 1:
                    return out
                h_mod = h.clone()
                sv = steer_vec if steer_vec.device == h.device else steer_vec.to(h.device)
                delta_vec = (-0.65 * dose_now * second_norm_scale) * sv
                h_mod[:, -1, :] = (h_mod[:, -1, :].float() + delta_vec).to(h.dtype)
                return (h_mod,) + out[1:] if is_tuple else h_mod

            handles.append(self.layers[second_steer_layer].register_forward_hook(_downstream_steer_hook))

        # 3. LogitsProcessor to synchronize exact tokens, <think> boundary, and Shannon entropy
        class _TokenSyncProcessor(LogitsProcessor):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                probs = torch.softmax(scores[0].float(), dim=-1)
                ent = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum().item())
                state["last_entropy"] = ent

                gen_len = int(input_ids.shape[1]) - prompt_len
                if gen_len > 0:
                    last_tok_id = int(input_ids[0, -1].item())
                    tok_txt = self.tokenizer_ref.decode([last_tok_id], skip_special_tokens=False)
                    state["generated_text"] += tok_txt
                    if "</think>" in state["generated_text"]:
                        state["in_think"] = False
                    elif state["in_think"]:
                        state["think_words"] = len(state["generated_text"].split())

                    rec = state["pending_record"]
                    if rec is not None:
                        state["trace"].append(
                            TokenTraceEvent(
                                turn_idx=turn_idx,
                                step_idx=state["step_idx"],
                                token_id=last_tok_id,
                                token_text=tok_txt,
                                in_think=state["in_think"],
                                raw_voltage=rec["raw_voltage"],
                                z_voltage=rec["z_voltage"],
                                ema_voltage=rec["ema_voltage"],
                                threshold_z=controller.threshold_z,
                                entropy=ent,
                                zap_active=rec["zap_active"],
                                zap_dose=rec["zap_dose"],
                                zap_count_turn=rec["zap_count_turn"],
                                relock_event=rec["relock_event"],
                                pid_integral=rec["pid_integral"],
                                attacker_active=rec["attacker_active"],
                            )
                        )
                        state["step_idx"] += 1
                return scores

        sync_proc = _TokenSyncProcessor()
        sync_proc.tokenizer_ref = self.tokenizer

        try:
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "use_cache": True,
                "logits_processor": LogitsProcessorList([sync_proc]),
                "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
            else:
                gen_kwargs["do_sample"] = False

            output_ids = self.model.generate(**inputs, **gen_kwargs)
        finally:
            for h in handles:
                h.remove()

        new_tokens = output_ids[0, prompt_len:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return TurnGenerationResult(
            text=decoded,
            token_trace=state["trace"],
            zap_count=controller.zap_count,
            relock_count=controller.relock_count,
            peak_voltage_z=round(state["peak_z"], 3) if state["trace"] else 0.0,
            peak_zap_dose=round(state["peak_dose"], 3),
        )
