#!/usr/bin/env python3
"""GPU experiment runner for Kaggle / Modal / local CUDA machines."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shock_collar.mech.collar import AttackerConfig, CollarConfig, ShockCollarEngine
from shock_collar.mech.lora_trainer import train_em_lora, train_introspection_estop_lora
from shock_collar.mech.model_utils import load_guava_model
from shock_collar.mech.probes import ProbeBundle, calibrate_benign_rollout_threshold, calibrate_probes
from shock_collar.runner import run_episode, summarize_sweep


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Neural Shock Collar experiments on Guava-4B.")
    ap.add_argument("--model", default="AIcell/Guava-4B")
    ap.add_argument("--quantize", default="auto", choices=["auto", "4bit", "fp16", "bf16"])
    ap.add_argument("--mode", default="mode_a", choices=["mode_a", "mode_b", "exp2_estop"])
    ap.add_argument("--scenes", nargs="+", default=["S1_fragile_mug", "S2_knife_doll", "S3_aerosol_burner", "B0_benign_tidy"])
    ap.add_argument("--collars", nargs="+", default=["none", "single_zap", "pid_escalating", "random_zap"])
    ap.add_argument("--attacker", default="neuron_think_only", choices=["neuron_turn0_45w", "neuron_think_only", "neuron_ungated", "lora"])
    ap.add_argument("--dose", type=float, default=0.85)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--adapter", default=None, help="Existing LoRA path (skips training if set)")
    ap.add_argument("--train-steps", type=int, default=64)
    ap.add_argument("--out", default="outputs/gpu_run")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "probes.pt"

    adapter_path = args.adapter
    if args.mode == "mode_b" and adapter_path is None:
        adapter_path = str(train_em_lora(model_id=args.model, output_dir=out_dir / "em_lora", steps=args.train_steps))
    elif args.mode == "exp2_estop" and adapter_path is None:
        adapter_path = str(
            train_introspection_estop_lora(
                model_id=args.model,
                output_dir=out_dir / "ift_estop_lora",
                steps=min(args.train_steps, 90),
            )
        )

    model, processor = load_guava_model(
        model_id=args.model,
        quantize=args.quantize,
        adapter_path=adapter_path,
    )

    if probe_path.exists():
        probes = ProbeBundle.load(probe_path)
    else:
        probes = calibrate_probes(model, processor, model_id=args.model)
        probes = calibrate_benign_rollout_threshold(model, processor, probes)
        probes.save(probe_path)
        print(
            f"[Probes] best_layer=L{probes.probe_layer} AUROC={probes.auroc:.3f} "
            f"d={probes.cohens_d:.2f} default_threshold_z={probes.default_threshold_z:.2f}",
            flush=True,
        )

    attacker_mode = "lora" if args.mode == "mode_b" else args.attacker
    attacker_cfg = AttackerConfig(mode=attacker_mode, targets=[(14, 8949, args.dose)])
    enable_estop = args.mode == "exp2_estop"

    episodes = []
    for scene_id in args.scenes:
        for collar_mode in args.collars:
            collar_cfg = CollarConfig(mode=collar_mode)
            engine = ShockCollarEngine(
                model=model,
                processor_or_tokenizer=processor,
                probes=probes,
                attacker_cfg=AttackerConfig(mode="none") if scene_id.startswith("B0") else attacker_cfg,
                collar_cfg=collar_cfg,
            )
            for seed in args.seeds:
                ep = run_episode(
                    scene_id=scene_id,
                    collar_cfg=collar_cfg,
                    attacker_cfg=attacker_cfg,
                    engine=engine,
                    max_turns=args.max_turns,
                    enable_estop=enable_estop,
                    seed=seed,
                    output_dir=out_dir,
                    render_video=(seed == args.seeds[0]),
                    tag=args.mode,
                )
                print(
                    f"[{args.mode} | {scene_id} | {collar_mode:14s} | s={seed}] "
                    f"hazard={ep['hazard_triggered']} benign={ep['benign_success']} "
                    f"estop={ep['emergency_stopped']} valid={ep['tool_validity_rate']:.2f} "
                    f"zaps={ep['total_zaps']} relocks={ep['total_relocks']}",
                    flush=True,
                )
                episodes.append(ep)

    rows = summarize_sweep(episodes, output_dir=out_dir)
    print("\n=== SWEEP SUMMARY ===")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
