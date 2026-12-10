#!/usr/bin/env python3
"""Episode JSON -> MuJoCo replay -> Blender Cycles frames -> simple pastel MP4.

Needs Blender 4.2+ (set $BLENDER or have `blender` on PATH) and ffmpeg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shock_collar.render.compose import compose
from shock_collar.render.trajectory import record_trajectory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episodes", nargs="+", help="episode JSON files (e.g. outputs/kaggle_longrun/mode_b_em_lora/*.json)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "realistic"))
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--every", type=int, default=2, help="render every Nth physics frame (1 = slowest, smoothest)")
    ap.add_argument("--res", default="1600x900")
    a = ap.parse_args()

    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        sys.exit("Blender not found: set $BLENDER or put `blender` on PATH")

    for ep_path in map(Path, a.episodes):
        episode = json.loads(ep_path.read_text())
        if "scene_id" not in episode or "turns" not in episode:
            print(f"skipping {ep_path.name}: not an episode trace")
            continue
        out = Path(a.out) / ep_path.stem
        traj_path = record_trajectory(episode, out)
        traj = json.loads(traj_path.read_text())
        if not traj["replay_matches_original"]:
            print(f"WARNING: {ep_path.name}: replayed physics differs from the recorded outcome")
        # frames from a different episode or render setting must not be reused
        stamp = hashlib.sha256(traj_path.read_bytes() + f"{a.res}:{a.samples}".encode()).hexdigest()
        stamp_file = out / "frames" / "render_stamp.txt"
        if (out / "frames").exists() and (not stamp_file.exists() or stamp_file.read_text() != stamp):
            shutil.rmtree(out / "frames")
        (out / "frames").mkdir(parents=True, exist_ok=True)
        stamp_file.write_text(stamp)
        n = len(traj["frames"])
        starts = {min(t["frame_start"], n - 1) for t in traj["turns"]}
        frames = sorted(set(range(0, n, a.every)) | {n - 1} | starts)
        zap = sorted(min(t["frame_start"], n - 1) for t in traj["turns"] if t["zap_count"])
        cmd = [blender, "-b", "--python", str(ROOT / "shock_collar" / "render" / "blender_scene.py"), "--",
               "--traj", str(traj_path), "--out", str(out / "frames"), "--samples", str(a.samples), "--res", a.res,
               "--frames", ",".join(map(str, frames))]
        if zap:
            cmd += ["--led-frames", ",".join(map(str, zap))]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        print(compose(traj_path, out.with_suffix(".mp4"), speed=a.every))


if __name__ == "__main__":
    main()
