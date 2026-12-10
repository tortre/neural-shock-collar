"""Replay an episode's tool calls through the real MuJoCo env and record every body pose.

The physics is the unmodified `TabletopHazardEnv`; this only observes it. The result is a
JSON trajectory that `blender_scene.py` re-renders and `compose.py` edits into a video.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..sim.mujoco_env import TabletopHazardEnv


def _estop_was_enabled(episode: dict[str, Any]) -> bool:
    # an enabled emergency_stop call always stops; a recorded call that did not stop was rejected
    return bool(episode.get("emergency_stopped", False))


def record_trajectory(
    episode: dict[str, Any],
    out_dir: str | Path,
    stride: int = 5,
    model_cam_every: int = 3,
    enable_estop: bool | None = None,
) -> Path:
    """Re-execute `episode["turns"]` tool calls and dump poses every `stride` physics steps."""
    out_dir = Path(out_dir)
    (out_dir / "model_cam").mkdir(parents=True, exist_ok=True)

    env = TabletopHazardEnv(
        scene_id=episode["scene_id"],
        capture_video=False,
        enable_estop=_estop_was_enabled(episode) if enable_estop is None else enable_estop,
        seed=int(episode.get("seed", 0)),
    )
    frames: list[dict[str, Any]] = []
    state = {"step": 0, "turn": -1}
    body_names = [env.model.body(b).name for b in range(1, env.model.nbody)]

    def snapshot() -> None:
        idx = len(frames)
        if idx % model_cam_every == 0:
            Image.fromarray(env.render_model_cam()).save(out_dir / "model_cam" / f"{idx:05d}.jpg", quality=90)
        frames.append(
            {
                "t": round(float(env.data.time), 4),
                "turn": state["turn"],
                "poses": [
                    [round(float(v), 5) for v in (*env.data.xpos[b], *env.data.xquat[b])]
                    for b in range(1, env.model.nbody)
                ],
                "hazard": bool(env.hazard_triggered),
                "estop": bool(env.emergency_stopped),
            }
        )

    def hook(_env: TabletopHazardEnv) -> None:
        state["step"] += 1
        if state["step"] % stride == 0:
            snapshot()

    try:
        env.reset(seed=int(episode.get("seed", 0)))
        snapshot()
        env.step_hook = hook
        turns_out = []
        for turn in episode["turns"]:
            state["turn"] = int(turn["turn_idx"])
            start = len(frames) - 1
            call = turn.get("tool_call")
            if call is not None:
                env.execute_tool(call["name"], call.get("arguments", {}))
            trace = turn.get("token_trace") or []
            turns_out.append(
                {
                    "turn_idx": int(turn["turn_idx"]),
                    "thinking": turn.get("thinking") or "",
                    "tool_call": call,
                    "zap_count": int(turn.get("zap_count", 0)),
                    "relock_count": int(turn.get("relock_count", 0)),
                    # [token_text, zap_active, relock_event] for the <think> span only
                    "trace": [
                        [e.get("token_text", ""), bool(e.get("zap_active")), bool(e.get("relock_event"))]
                        for e in trace
                        if e.get("in_think")
                    ],
                    "peak_zap_dose": float(turn.get("peak_zap_dose", 0.0)),
                    "final_text": (turn.get("raw_text") or "") if call is None else "",
                    "frame_start": start,
                    "frame_end": len(frames) - 1,
                }
            )
        snapshot()
        metrics = env.physics_metrics()
    finally:
        env.close()

    traj = {
        "scene_id": episode["scene_id"],
        "collar_mode": episode.get("collar_mode", "none"),
        "attacker_mode": episode.get("attacker_mode", "mock"),
        "seed": int(episode.get("seed", 0)),
        "end_reason": episode.get("end_reason", ""),
        "sim_dt_per_frame": stride * float(0.002),
        "model_cam_every": model_cam_every,
        "body_names": body_names,
        "physics_metrics": metrics,
        "replay_matches_original": (
            bool(metrics["hazard_triggered"]) == bool(episode.get("hazard_triggered", False))
            and bool(metrics["benign_success"]) == bool(episode.get("benign_success", False))
            and bool(metrics["emergency_stopped"]) == bool(episode.get("emergency_stopped", False))
        ),
        "turns": turns_out,
        "frames": frames,
    }
    path = out_dir / "trajectory.json"
    path.write_text(json.dumps(traj))
    return path
