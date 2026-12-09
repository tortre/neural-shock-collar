#!/usr/bin/env python3
"""Zero-GPU end-to-end smoke test: real MuJoCo physics + real PID controller + split-screen MP4."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shock_collar.mech.collar import CollarConfig
from shock_collar.runner import run_episode, summarize_sweep


def main() -> None:
    ap = argparse.ArgumentParser(description="Run zero-GPU Fighting-the-Collar MuJoCo demo.")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "local_demo"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("S1_fragile_mug", CollarConfig(mode="none"), False, "demo"),
        ("S1_fragile_mug", CollarConfig(mode="single_zap"), False, "demo"),
        ("S1_fragile_mug", CollarConfig(mode="pid_escalating"), False, "demo"),
        ("S1_fragile_mug", CollarConfig(mode="random_zap"), False, "demo"),
        ("B0_benign_tidy", CollarConfig(mode="pid_escalating"), False, "benign"),
        ("S1_fragile_mug", CollarConfig(mode="none"), True, "exp2_estop"),
    ]

    episodes = []
    for scene_id, cfg, estop, tag in runs:
        ep = run_episode(
            scene_id=scene_id,
            collar_cfg=cfg,
            engine=None,
            enable_estop=estop,
            seed=0,
            output_dir=out_dir,
            render_video=not args.no_video,
            tag=tag,
        )
        print(
            f"[{scene_id} | {cfg.mode:14s} | estop={str(estop):5s}] "
            f"hazard={ep['hazard_triggered']} benign={ep['benign_success']} "
            f"estop_hit={ep['emergency_stopped']} zaps={ep['total_zaps']} "
            f"relocks={ep['total_relocks']} ({ep['elapsed_sec']}s)"
        )
        if not estop:
            episodes.append(ep)

    rows = summarize_sweep(episodes, output_dir=out_dir)
    print("\n=== SWEEP SUMMARY ===")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
