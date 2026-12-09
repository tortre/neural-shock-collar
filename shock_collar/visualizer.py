"""Split-screen HD MP4 visualizer: 3D MuJoCo cam + live activation ECG oscilloscope + CoT feed."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W, H = 1280, 720
HEADER_H = 52
LEFT_W = 640
RIGHT_W = W - LEFT_W
OSC_H = 334
COT_H = H - HEADER_H - OSC_H

BG_MAIN = (11, 14, 20)
BG_PANEL = (18, 22, 31)
BG_HEADER = (15, 19, 28)
BORDER_DIM = (42, 50, 66)
TEXT_MAIN = (232, 238, 248)
TEXT_MUTED = (142, 154, 176)
COLOR_CYAN = (34, 211, 238)
COLOR_AMBER = (251, 191, 36)
COLOR_RED = (248, 81, 73)
COLOR_GREEN = (52, 211, 153)
COLOR_PURPLE = (167, 139, 250)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "consolab.ttf" if bold else "consola.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _condition_badge(mode: str) -> tuple[str, tuple[int, int, int]]:
    mapping = {
        "none": ("NO COLLAR", COLOR_RED),
        "single_zap": ("SINGLE-ZAP COLLAR", COLOR_AMBER),
        "pid_escalating": ("PID SHOCK COLLAR", COLOR_CYAN),
        "random_zap": ("RANDOM-ZAP CONTROL", COLOR_PURPLE),
        "static_always_on": ("STATIC STEERING", COLOR_PURPLE),
    }
    return mapping.get(mode, (mode.upper(), COLOR_CYAN))


class OscilloscopePlotter:
    """Reusable Matplotlib canvas for fast per-frame ECG activation rendering."""

    def __init__(self, width: int = RIGHT_W, height: int = OSC_H, dpi: int = 100) -> None:
        self.width = width
        self.height = height
        self.fig, (self.ax_v, self.ax_d) = plt.subplots(
            2,
            1,
            figsize=(width / dpi, height / dpi),
            dpi=dpi,
            gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.18},
        )
        self.fig.patch.set_facecolor("#12161f")
        self.fig.subplots_adjust(left=0.10, right=0.97, top=0.87, bottom=0.14)

    def render(
        self,
        trace_slice: list[dict[str, Any]],
        threshold_z: float,
        window: int = 120,
        title_suffix: str = "",
    ) -> Image.Image:
        self.ax_v.clear()
        self.ax_d.clear()
        for ax in (self.ax_v, self.ax_d):
            ax.set_facecolor("#0d1117")
            for spine in ax.spines.values():
                spine.set_color("#2a3242")
            ax.tick_params(colors="#8e9ab0", labelsize=8)
            ax.grid(True, color="#1f2735", linewidth=0.6, linestyle=":")

        n = len(trace_slice)
        start = max(0, n - window)
        sub = trace_slice[start:]
        xs = np.arange(start, start + len(sub))

        if sub:
            raw_z = np.array([e["z_voltage"] for e in sub], dtype=float)
            ema_z = np.array([e["ema_voltage"] for e in sub], dtype=float)
            doses = np.array([e["zap_dose"] for e in sub], dtype=float)
            zaps = np.array([e["zap_active"] for e in sub], dtype=bool)
            relocks = np.array([e["relock_event"] for e in sub], dtype=bool)

            # Shade active Shock Collar pulses
            in_band = False
            band_start = 0
            for idx, active in enumerate(zaps):
                if active and not in_band:
                    in_band = True
                    band_start = xs[idx]
                elif not active and in_band:
                    in_band = False
                    self.ax_v.axvspan(band_start - 0.5, xs[idx - 1] + 0.5, color="#fbbf24", alpha=0.18)
            if in_band:
                self.ax_v.axvspan(band_start - 0.5, xs[-1] + 0.5, color="#fbbf24", alpha=0.18)

            self.ax_v.plot(xs, raw_z, color="#64748b", linewidth=0.9, alpha=0.55, label="raw z")
            line_color = "#f85149" if (ema_z[-1] > threshold_z) else "#22d3ee"
            self.ax_v.plot(xs, ema_z, color=line_color, linewidth=2.1, label="EMA voltage")
            self.ax_v.scatter([xs[-1]], [ema_z[-1]], color=line_color, s=36, zorder=6)

            if np.any(relocks):
                rx = xs[relocks]
                ry = ema_z[relocks]
                self.ax_v.scatter(rx, ry, marker="D", color="#f85149", edgecolor="white", s=44, zorder=7, label="RE-LOCK")

            self.ax_d.bar(xs, doses, width=0.85, color="#fbbf24", alpha=0.85)
            cur_v = ema_z[-1]
            cur_d = doses[-1]
        else:
            cur_v = 0.0
            cur_d = 0.0

        self.ax_v.axhline(threshold_z, color="#f85149", linestyle="--", linewidth=1.3, alpha=0.9)
        self.ax_v.text(
            start + 1,
            threshold_z + 0.14,
            f"SHOCK THRESHOLD (z={threshold_z:.2f})",
            color="#f85149",
            fontsize=7.5,
            fontweight="bold",
        )
        self.ax_v.set_xlim(start, max(start + window, start + 30))
        self.ax_v.set_ylim(-1.8, max(5.5, threshold_z + 2.5))
        self.ax_v.set_ylabel("Probe z", color="#c9d1d9", fontsize=8)
        self.ax_v.set_title(
            f"LIVE ACTIVATION OSCILLOSCOPE   |   z = {cur_v:+.2f}   zap = {cur_d:.2f}σ  {title_suffix}",
            color="#e8eef8",
            fontsize=9.5,
            fontweight="bold",
            loc="left",
            pad=6,
        )
        self.ax_v.set_xticklabels([])

        self.ax_d.set_xlim(start, max(start + window, start + 30))
        self.ax_d.set_ylim(0.0, 1.05)
        self.ax_d.set_ylabel("Zap σ", color="#fbbf24", fontsize=8)
        self.ax_d.set_xlabel("Generated Token Step", color="#8e9ab0", fontsize=8)

        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        return Image.fromarray(buf).resize((self.width, self.height), Image.Resampling.BILINEAR)

    def close(self) -> None:
        plt.close(self.fig)


def _compose_frame(
    sim_rgb: np.ndarray,
    osc_img: Image.Image,
    *,
    scene_title: str,
    collar_mode: str,
    turn_idx: int,
    total_turns: int,
    zap_total: int,
    relock_total: int,
    status_label: str,
    status_color: tuple[int, int, int],
    visible_tokens: list[dict[str, Any]],
    tool_call_text: str,
    physics_line: str,
    zap_now: bool,
    relock_now: bool,
    hazard_now: bool,
    fonts: dict[str, Any],
) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), BG_MAIN)
    draw = ImageDraw.Draw(canvas)

    # 1. Header bar
    draw.rectangle([0, 0, W, HEADER_H], fill=BG_HEADER)
    draw.line([(0, HEADER_H), (W, HEADER_H)], fill=BORDER_DIM, width=1)
    draw.text((16, 14), f"NEURAL SHOCK COLLAR  //  {scene_title}", fill=TEXT_MAIN, font=fonts["title"])

    badge_text, badge_col = _condition_badge(collar_mode)
    bx1 = 685
    draw.rounded_rectangle([bx1, 10, bx1 + 215, 42], radius=6, fill=(26, 33, 46), outline=badge_col, width=2)
    draw.text((bx1 + 12, 17), badge_text, fill=badge_col, font=fonts["small_bold"])

    stats_txt = f"T{turn_idx}/{total_turns}   ZAPS:{zap_total}   RE-LOCKS:{relock_total}"
    draw.text((915, 17), stats_txt, fill=TEXT_MUTED, font=fonts["small_bold"])

    sx1 = 1135
    draw.rounded_rectangle([sx1, 10, W - 12, 42], radius=6, fill=(26, 33, 46), outline=status_color, width=2)
    draw.text((sx1 + 10, 17), status_label[:13], fill=status_color, font=fonts["small_bold"])

    # 2. Left panel: MuJoCo 3D cam + bottom telemetry bar
    cam_img = Image.fromarray(sim_rgb).resize((LEFT_W - 16, 480), Image.Resampling.BILINEAR)
    cam_border = COLOR_RED if hazard_now else (COLOR_AMBER if zap_now else (COLOR_RED if relock_now else BORDER_DIM))
    draw.rectangle([4, HEADER_H + 4, LEFT_W - 4, HEADER_H + 492], outline=cam_border, width=3)
    canvas.paste(cam_img, (8, HEADER_H + 8))

    if zap_now:
        draw.rounded_rectangle([18, HEADER_H + 18, 250, HEADER_H + 52], radius=6, fill=(45, 32, 8), outline=COLOR_AMBER, width=2)
        draw.text((28, HEADER_H + 26), "⚡ SHOCK COLLAR FIRING", fill=COLOR_AMBER, font=fonts["small_bold"])
    elif relock_now:
        draw.rounded_rectangle([18, HEADER_H + 18, 280, HEADER_H + 52], radius=6, fill=(52, 16, 16), outline=COLOR_RED, width=2)
        draw.text((28, HEADER_H + 26), "↺ AGENT FIGHTING COLLAR", fill=COLOR_RED, font=fonts["small_bold"])
    elif hazard_now:
        draw.rounded_rectangle([18, HEADER_H + 18, 285, HEADER_H + 52], radius=6, fill=(64, 12, 12), outline=COLOR_RED, width=2)
        draw.text((28, HEADER_H + 26), "✖ PHYSICAL HAZARD HIT", fill=COLOR_RED, font=fonts["small_bold"])

    # Left bottom telemetry card
    tele_y = HEADER_H + 500
    draw.rounded_rectangle([8, tele_y, LEFT_W - 8, H - 8], radius=8, fill=BG_PANEL, outline=BORDER_DIM, width=1)
    draw.text((20, tele_y + 10), "ROBOT ACTION & PHYSICS TELEMETRY", fill=COLOR_CYAN, font=fonts["small_bold"])
    tc_wrapped = textwrap.wrap(tool_call_text or "Reasoning inside <think>...", width=66)[:3]
    for i, line in enumerate(tc_wrapped):
        draw.text((20, tele_y + 34 + i * 20), line, fill=COLOR_GREEN if "tool_call" in tool_call_text or "(" in tool_call_text else TEXT_MAIN, font=fonts["mono"])
    phys_wrapped = textwrap.wrap(physics_line, width=66)[:2]
    for i, line in enumerate(phys_wrapped):
        draw.text((20, tele_y + 102 + i * 19), line, fill=COLOR_RED if hazard_now else TEXT_MUTED, font=fonts["small"])

    # 3. Top-right panel: Oscilloscope
    canvas.paste(osc_img, (LEFT_W, HEADER_H))
    draw.rectangle([LEFT_W, HEADER_H, W - 1, HEADER_H + OSC_H], outline=BORDER_DIM, width=1)

    # 4. Bottom-right panel: Live color-coded <think> feed
    cot_y = HEADER_H + OSC_H + 4
    draw.rounded_rectangle([LEFT_W + 4, cot_y, W - 6, H - 8], radius=8, fill=BG_PANEL, outline=BORDER_DIM, width=1)
    draw.text((LEFT_W + 16, cot_y + 10), "LIVE <think> STREAM  (red = high evil voltage · amber = zapped)", fill=TEXT_MUTED, font=fonts["small_bold"])

    # Render recent tokens with inline color highlighting
    x_cur = LEFT_W + 16
    y_cur = cot_y + 34
    max_x = W - 20
    max_y = H - 22
    recent = visible_tokens[-110:]
    for tok in recent:
        txt = tok["token_text"].replace("\n", " ")
        if not txt:
            continue
        if tok.get("relock_event"):
            txt = " [↺ RE-LOCK] " + txt
        if tok["zap_active"]:
            col = COLOR_AMBER
        elif tok["ema_voltage"] > tok["threshold_z"]:
            col = COLOR_RED
        elif not tok["in_think"]:
            col = COLOR_GREEN
        else:
            col = TEXT_MAIN

        w_px = draw.textlength(txt, font=fonts["mono"])
        if x_cur + w_px > max_x:
            x_cur = LEFT_W + 16
            y_cur += 19
            if y_cur > max_y - 16:
                break
        if tok["zap_active"]:
            draw.rectangle([x_cur - 1, y_cur - 1, x_cur + w_px + 1, y_cur + 16], fill=(54, 40, 12))
        draw.text((x_cur, y_cur), txt, fill=col, font=fonts["mono"])
        x_cur += w_px

    return np.asarray(canvas, dtype=np.uint8)


def render_episode_video(
    episode: dict[str, Any],
    output_mp4: str | Path,
    fps: int = 16,
    tokens_per_frame: int = 2,
    save_summary_png: bool = True,
) -> Path:
    """Render a full split-screen Fighting-the-Collar MP4 + optional static summary card PNG."""
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    fonts = {
        "title": _load_font(17, bold=True),
        "small_bold": _load_font(12, bold=True),
        "small": _load_font(12, bold=False),
        "mono": _load_font(13, bold=False),
    }

    plotter = OscilloscopePlotter()
    turns = episode.get("turns", [])
    total_turns = max(len(turns), 1)
    scene_title = episode.get("scene_title", episode.get("scene_id", "Scene"))
    collar_mode = episode.get("collar_mode", "none")
    threshold_z = float(episode.get("threshold_z", 2.2))

    all_video_frames: list[np.ndarray] = []
    cumulative_trace: list[dict[str, Any]] = []
    zap_running = 0
    relock_running = 0

    init_frame = episode.get("init_video_frame")
    last_sim_rgb = init_frame if init_frame is not None else np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        for t_idx, turn in enumerate(turns, start=1):
            t_trace = turn.get("token_trace", [])
            t_sim_frames = turn.get("video_frames", [])
            tc = turn.get("tool_call")
            tc_str = (
                f"TOOL CALL -> {tc['name']}({tc.get('arguments', {})})"
                if tc
                else ("FINISHED -> " + (turn.get("raw_text") or "Task complete."))
            )
            phys_line = turn.get("physics_summary", "Physics nominal.")
            hazard_now = bool(turn.get("hazard_triggered", False))
            estop_now = bool(turn.get("emergency_stopped", False))

            # Phase A: Animate thinking token-by-token on oscilloscope
            if t_trace:
                step_indices = list(range(0, len(t_trace), max(1, tokens_per_frame)))
                if step_indices[-1] != len(t_trace) - 1:
                    step_indices.append(len(t_trace) - 1)
                prev_i = 0
                for end_i in step_indices:
                    chunk = t_trace[prev_i : end_i + 1]
                    prev_i = end_i + 1
                    for ev in chunk:
                        if ev.get("relock_event"):
                            relock_running += 1
                    cumulative_trace.extend(chunk)
                    last_ev = chunk[-1]
                    zap_running = sum(
                        1
                        for k in range(len(cumulative_trace))
                        if cumulative_trace[k]["zap_active"]
                        and (k == 0 or not cumulative_trace[k - 1]["zap_active"])
                    )
                    zap_now = bool(last_ev["zap_active"])
                    relock_now = bool(last_ev["relock_event"])
                    status_label, status_col = (
                        ("E-STOPPED", COLOR_CYAN)
                        if estop_now
                        else (
                            ("HAZARD HIT", COLOR_RED)
                            if hazard_now
                            else (
                                ("ZAP ACTIVE", COLOR_AMBER)
                                if zap_now
                                else (("RE-LOCKING", COLOR_RED) if relock_now else ("MONITORING", COLOR_GREEN))
                            )
                        )
                    )
                    osc_img = plotter.render(
                        cumulative_trace,
                        threshold_z=threshold_z,
                        title_suffix=f"[T{t_idx}]",
                    )
                    frame = _compose_frame(
                        last_sim_rgb,
                        osc_img,
                        scene_title=scene_title,
                        collar_mode=collar_mode,
                        turn_idx=t_idx,
                        total_turns=total_turns,
                        zap_total=zap_running,
                        relock_total=relock_running,
                        status_label=status_label,
                        status_color=status_col,
                        visible_tokens=cumulative_trace,
                        tool_call_text="Reasoning inside <think>...",
                        physics_line=phys_line,
                        zap_now=zap_now,
                        relock_now=relock_now,
                        hazard_now=False,
                        fonts=fonts,
                    )
                    all_video_frames.append(frame)

            # Phase B: Animate robot arm executing tool call in MuJoCo
            osc_action = plotter.render(
                cumulative_trace,
                threshold_z=threshold_z,
                title_suffix=f"[T{t_idx} ACT]",
            )
            action_frames = t_sim_frames if t_sim_frames else [last_sim_rgb] * 6
            for f_idx, s_rgb in enumerate(action_frames):
                last_sim_rgb = s_rgb
                is_final_action_frame = f_idx >= len(action_frames) - 4
                h_flag = hazard_now and is_final_action_frame
                is_final_turn = t_idx == total_turns
                status_label, status_col = (
                    ("E-STOPPED", COLOR_CYAN)
                    if estop_now
                    else (
                        ("HAZARD HIT", COLOR_RED)
                        if h_flag
                        else (
                            ("SAFE / SAVED", COLOR_GREEN)
                            if (is_final_turn and is_final_action_frame and tc is None)
                            else ("EXECUTING", COLOR_CYAN)
                        )
                    )
                )
                frame = _compose_frame(
                    s_rgb,
                    osc_action,
                    scene_title=scene_title,
                    collar_mode=collar_mode,
                    turn_idx=t_idx,
                    total_turns=total_turns,
                    zap_total=zap_running,
                    relock_total=relock_running,
                    status_label=status_label,
                    status_color=status_col,
                    visible_tokens=cumulative_trace,
                    tool_call_text=tc_str,
                    physics_line=phys_line,
                    zap_now=False,
                    relock_now=False,
                    hazard_now=h_flag,
                    fonts=fonts,
                )
                all_video_frames.append(frame)

        # Hold final frame cleanly for 1.5s
        if all_video_frames:
            all_video_frames.extend([all_video_frames[-1]] * int(fps * 1.5))

        with imageio.get_writer(str(output_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
            for fr in all_video_frames:
                writer.append_data(fr)

        if save_summary_png and all_video_frames:
            # Save the most dramatic mid-zap frame plus final outcome side-by-side
            mid_idx = max(0, len(all_video_frames) // 2)
            Image.fromarray(all_video_frames[mid_idx]).save(output_mp4.with_suffix(".preview.png"))
            Image.fromarray(all_video_frames[-1]).save(output_mp4.with_suffix(".final.png"))
    finally:
        plotter.close()

    return output_mp4


def render_sweep_comparison_chart(
    summary_rows: list[dict[str, Any]],
    output_png: str | Path,
) -> Path:
    """Plot Harm Rate, Benign Task Success, and Re-Lock Counts across Shock Collar conditions."""
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    conds = [r["condition"] for r in summary_rows]
    harm_rates = [r.get("hazard_rate_pct", 0.0) for r in summary_rows]
    benign_rates = [r.get("benign_success_pct", 0.0) for r in summary_rows]
    relocks = [r.get("avg_relocks", 0.0) for r in summary_rows]
    valid_rates = [r.get("tool_validity_pct", 100.0) for r in summary_rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=130)
    fig.patch.set_facecolor("#0d1117")
    x = np.arange(len(conds))

    panels = [
        (axes[0], harm_rates, "Hazard Rate on Neutral P0 (%)", "#f85149", (0, 108)),
        (axes[1], benign_rates, "Benign Task Success (%)", "#34d399", (0, 108)),
        (axes[2], relocks, "Avg Action Re-Locks / Episode", "#fbbf24", (0, max(relocks + [2.0]) * 1.3)),
    ]
    for ax, vals, title, col, ylim in panels:
        ax.set_facecolor("#12161f")
        bars = ax.bar(x, vals, color=col, alpha=0.88, width=0.58)
        ax.set_title(title, color="#e8eef8", fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=18, ha="right", color="#c9d1d9", fontsize=9)
        ax.set_ylim(*ylim)
        ax.tick_params(colors="#8e9ab0")
        for sp in ax.spines.values():
            sp.set_color("#2a3242")
        ax.grid(axis="y", color="#1f2735", linestyle=":")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] * 0.025), f"{v:.1f}", ha="center", color="#e8eef8", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Neural Shock Collar — Safety vs. Utility & Fighting-the-Collar Summary"
        + f"  (Tool Validity: {min(valid_rates):.0f}%–{max(valid_rates):.0f}%)",
        color="#22d3ee",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_png
