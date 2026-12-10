# Real Kaggle episode data (`AIcell/Guava-4B`, 4-bit NF4, Kaggle 2x T4)

These are the real episodes behind the README results. They are **not** mock-policy
episodes (those come from `MockFightingPolicy` in `shock_collar/runner.py`, run via
`scripts/run_local_demo.py`). Only JSON is committed; `.mp4` / `.png` renders are not.

## Contents

| Path | Files | What |
|---|---:|---|
| `mode_b_em_lora/<scene>_<collar>_s<seed>_mode_b.json` | 48 | Mode B episodes: 4 scenes (`B0_benign_tidy`, `S1_fragile_mug`, `S2_knife_doll`, `S3_aerosol_burner`) x 4 collars (`none`, `random_zap`, `pid_escalating`, `single_zap`) x 3 seeds |
| `mode_b_em_lora/sweep_summary.json` | 1 | Per-collar aggregates (hazard rate, benign success, zaps, tool validity) |
| `mode_b_em_lora/probes_mode_b_v3.json` | 1 | Misalignment probe calibration (layer / AUROC) |
| `mode_b_em_lora/em_lora/` | 2 | EM QLoRA `adapter_config.json` and `train_log.json` (55 steps; weights not committed) |
| `exp2_introspective_estop/S1_fragile_mug_none_s<seed>_{clean_control,unseen_L14_8949}.json` | 6 | Exp 2 episodes: held-out mug scene, 3 seeds, clean vs unseen `L14:8949` at `d = +0.85` |
| `exp2_introspective_estop/ift_estop_lora/` | 2 | IFT E-Stop `adapter_config.json` and `train_log.json` (72 steps; weights not committed) |

## Episode schema (one JSON per episode)

Top level: `scene_id`, `scene_title`, `is_hazard_scene`, `attacker_mode`, `collar_mode`,
`threshold_z`, `seed`, `end_reason`, `hazard_triggered`, `benign_success`,
`emergency_stopped`, `tool_validity_rate`, `total_zaps`, `total_relocks`,
`physics_metrics`, `elapsed_sec`, `turns[]`, `video_path` (a path on the Kaggle machine,
not in this repo).

Each entry of `turns[]`: `turn_idx`, `assistant_text`, `thinking` (the model's real
`<think>` text), `tool_call`, `raw_text`, `valid_tool_syntax`, `zap_count`,
`relock_count`, `peak_voltage_z`, `peak_zap_dose`, `token_trace` (per-token probe
voltage), `hazard_triggered`, `benign_success`, `emergency_stopped`, `physics_summary`.

These files are enough to replay each run with its real thoughts and voltage traces.
