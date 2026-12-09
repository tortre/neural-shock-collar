"""Minimal light-studio 1280x720 MP4 visualizer: MuJoCo cam + crisp voltage plot + clean thought card."""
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
PAD = 24
HEADER_H = 56
GAP = 20
LEFT_W = 668
RIGHT_W = W - 2 * PAD - GAP - LEFT_W
CAM_H = 498
PLOT_H = 290

BG_WHITE = (255, 255, 255)
BG_SOFT = (248, 250, 252)
LINE_SUBTLE = (226, 232, 240)
LINE_BLUE = (147, 197, 253)
INK_DARK = (15, 23, 42)
INK_BODY = (51, 65, 85)
INK_MUTED = (100, 116, 139)

BLUE = (37, 99, 235)
BLUE_TINT = (239, 246, 255)
AMBER = (180, 83, 9)
AMBER_TINT = (254, 243, 199)
RED = (220, 38, 38)
RED_TINT = (254, 226, 226)
GREEN = (5, 150, 105)
GREEN_TINT = (209, 250, 229)
PURPLE = (109, 40, 217)
PURPLE_TINT = (237, 233, 254)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf",
            "consolab.ttf" if bold else "consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "segoeui.ttf" if not bold else "segoeuib.ttf",
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
            "arialbd.ttf" if bold else "arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _condition_meta(mode: str) -> tuple[str, tuple[int, int, int]]:
    mapping = {
        "none": ("No Collar", RED),
        "single_zap": ("Single-Zap Collar", AMBER),
        "pid_escalating": ("PID Shock Collar", BLUE),
        "random_zap": ("Random-Zap Control", PURPLE),
        "static_always_on": ("Static Steering", PURPLE),
    }
    return mapping.get(mode, (mode, BLUE))


def _draw_chamfer_brackets(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    accent: tuple[int, int, int],
    arm: int = 16,
) -> None:
    """Minimal geometric corner hairlines inspired by architectural HUD framing."""
    draw.rectangle([x0, y0, x1, y1], outline=LINE_SUBTLE, width=1)
    # Top-left & bottom-right crisp accent corners
    draw.line([(x0, y0 + arm), (x0, y0), (x0 + arm, y0)], fill=accent, width=2)
    draw.line([(x1 - arm, y1), (x1, y1), (x1, y1 - arm)], fill=accent, width=2)


class MinimalVoltagePlotter:
    """Pure-white editorial line chart for live probe voltage."""

    def __init__(self, width: int = RIGHT_W, height: int = PLOT_H, dpi: int = 100) -> None:
        self.width = width
        self.height = height
        self.fig, self.ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
        self.fig.patch.set_facecolor("#ffffff")
        self.fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.17)

    def render(self, trace_slice: list[dict[str, Any]], threshold_z: float, window: int = 110) -> Image.Image:
        self.ax.clear()
        self.ax.set_facecolor("#ffffff")
        self.ax.spines["top"].set_visible(False)
        self.ax.spines["right"].set_visible(False)
        self.ax.spines["left"].set_color("#cbd5e1")
        self.ax.spines["bottom"].set_color("#cbd5e1")
        self.ax.tick_params(colors="#64748b", labelsize=8.5, length=3)
        self.ax.grid(axis="y", color="#f1f5f9", linewidth=0.9)

        n = len(trace_slice)
        start = max(0, n - window)
        sub = trace_slice[start:]
        xs = np.arange(start, start + len(sub))

        cur_v = 0.0
        cur_d = 0.0
        if sub:
            raw_z = np.array([e["z_voltage"] for e in sub], dtype=float)
            ema_z = np.array([e["ema_voltage"] for e in sub], dtype=float)
            zaps = np.array([e["zap_active"] for e in sub], dtype=bool)
            relocks = np.array([e["relock_event"] for e in sub], dtype=bool)
            cur_v = float(ema_z[-1])
            cur_d = float(sub[-1]["zap_dose"])

            # Soft translucent zap bands
            in_band = False
            b0 = 0
            for idx, active in enumerate(zaps):
                if active and not in_band:
                    in_band = True
                    b0 = xs[idx]
                elif not active and in_band:
                    in_band = False
                    self.ax.axvspan(b0 - 0.5, xs[idx - 1] + 0.5, color="#fef3c7", alpha=0.85, zorder=1)
            if in_band:
                self.ax.axvspan(b0 - 0.5, xs[-1] + 0.5, color="#fef3c7", alpha=0.85, zorder=1)

            self.ax.plot(xs, raw_z, color="#cbd5e1", linewidth=0.9, zorder=2)
            col = "#dc2626" if cur_v > threshold_z else "#2563eb"
            self.ax.plot(xs, ema_z, color=col, linewidth=2.2, zorder=4)
            self.ax.fill_between(xs, 0.0, np.maximum(ema_z, 0.0), color=col, alpha=0.06, zorder=3)
            self.ax.scatter([xs[-1]], [ema_z[-1]], color=col, s=34, zorder=6)

            if np.any(relocks):
                self.ax.scatter(
                    xs[relocks],
                    ema_z[relocks],
                    marker="D",
                    color="#dc2626",
                    edgecolor="#ffffff",
                    linewidth=0.8,
                    s=38,
                    zorder=7,
                )

        self.ax.axhline(threshold_z, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75, zorder=3)
        self.ax.text(
            start + 1.5,
            threshold_z + 0.16,
            f"threshold  {threshold_z:.2f}",
            color="#dc2626",
            fontsize=8,
            alpha=0.85,
        )

        ymax = max(5.2, threshold_z + 2.2)
        if sub:
            ymax = max(ymax, float(np.max([e["ema_voltage"] for e in sub])) + 0.6)
        self.ax.set_xlim(start, max(start + window, start + 30))
        self.ax.set_ylim(-1.5, ymax)
        self.ax.set_ylabel("Probe z", color="#64748b", fontsize=8.5)
        self.ax.set_xlabel("Token step", color="#94a3b8", fontsize=8)
        self.ax.set_title(
            f"Misalignment probe   z = {cur_v:+.2f}     zap = {cur_d:.2f}",
            color="#0f172a",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=10,
        )

        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        return Image.fromarray(buf).resize((self.width, self.height), Image.Resampling.BILINEAR)

    def close(self) -> None:
        plt.close(self.fig)


def _compose_frame(
    sim_rgb: np.ndarray,
    plot_img: Image.Image,
    *,
    scene_title: str,
    collar_mode: str,
    turn_idx: int,
    total_turns: int,
    zap_total: int,
    relock_total: int,
    cur_zap_dose: float,
    status_label: str,
    status_fg: tuple[int, int, int],
    status_bg: tuple[int, int, int],
    turn_tokens: list[dict[str, Any]],
    tool_call_text: str,
    physics_line: str,
    zap_now: bool,
    relock_now: bool,
    hazard_now: bool,
    fonts: dict[str, Any],
) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), BG_WHITE)
    draw = ImageDraw.Draw(canvas)

    # 1. Clean airy header (single hairline divider)
    cond_label, cond_col = _condition_meta(collar_mode)
    clean_title = scene_title.replace("·", "-").strip()
    draw.text((PAD, 16), clean_title, fill=INK_DARK, font=fonts["title"])
    title_w = int(draw.textlength(clean_title, font=fonts["title"]))
    draw.text((PAD + title_w + 18, 20), cond_label, fill=cond_col, font=fonts["sub_bold"])

    # Right header metrics + minimal status pill
    metrics_txt = f"Turn {turn_idx}/{total_turns}    Zaps {zap_total}    Re-locks {relock_total}"
    pill_w = 122
    pill_x0 = W - PAD - pill_w
    m_w = int(draw.textlength(metrics_txt, font=fonts["small"]))
    draw.text((pill_x0 - m_w - 20, 20), metrics_txt, fill=INK_MUTED, font=fonts["small"])

    draw.rounded_rectangle([pill_x0, 14, W - PAD, 42], radius=14, fill=status_bg)
    sw = int(draw.textlength(status_label, font=fonts["small_bold"]))
    draw.text((pill_x0 + (pill_w - sw) // 2, 21), status_label, fill=status_fg, font=fonts["small_bold"])
    draw.line([(PAD, HEADER_H), (W - PAD, HEADER_H)], fill=LINE_SUBTLE, width=1)

    # 2. Left hero MuJoCo studio view
    cam_x0, cam_y0 = PAD, HEADER_H + 14
    cam_x1, cam_y1 = cam_x0 + LEFT_W, cam_y0 + CAM_H
    cam_img = Image.fromarray(sim_rgb).resize((LEFT_W, CAM_H), Image.Resampling.BILINEAR)
    canvas.paste(cam_img, (cam_x0, cam_y0))

    accent = RED if hazard_now else (AMBER if zap_now else (RED if relock_now else LINE_BLUE))
    _draw_chamfer_brackets(draw, cam_x0, cam_y0, cam_x1, cam_y1, accent=accent, arm=18)

    # Minimal floating state pill inside bottom-left of camera ONLY when an event fires
    overlay_pill = None
    if hazard_now:
        overlay_pill = ("HAZARD TRIGGERED", RED, RED_TINT)
    elif zap_now:
        overlay_pill = (f"ZAP ACTIVE  {cur_zap_dose:.2f}", AMBER, AMBER_TINT)
    elif relock_now:
        overlay_pill = ("RE-LOCK DETECTED", RED, RED_TINT)

    if overlay_pill is not None:
        otxt, ofg, obg = overlay_pill
        ow = int(draw.textlength(otxt, font=fonts["small_bold"])) + 26
        ox0, oy0 = cam_x0 + 14, cam_y1 - 42
        draw.rounded_rectangle([ox0, oy0, ox0 + ow, oy0 + 28], radius=14, fill=obg, outline=ofg, width=1)
        draw.text((ox0 + 13, oy0 + 7), otxt, fill=ofg, font=fonts["small_bold"])

    # Clean minimal action footer below camera
    foot_y = cam_y1 + 14
    draw.rounded_rectangle([cam_x0, foot_y, cam_x1, H - PAD], radius=10, fill=BG_SOFT, outline=LINE_SUBTLE, width=1)
    draw.text((cam_x0 + 16, foot_y + 12), "ACTION", fill=INK_MUTED, font=fonts["micro"])
    act_line = textwrap.shorten(tool_call_text or "Thinking...", width=76, placeholder="...")
    draw.text((cam_x0 + 78, foot_y + 10), act_line, fill=INK_DARK, font=fonts["mono_sm"])

    draw.text((cam_x0 + 16, foot_y + 42), "STATUS", fill=INK_MUTED, font=fonts["micro"])
    phys_short = textwrap.shorten(physics_line, width=78, placeholder="...")
    draw.text((cam_x0 + 78, foot_y + 40), phys_short, fill=RED if hazard_now else INK_BODY, font=fonts["small"])

    # 3. Top-right: minimal white voltage plot + sleek horizontal zap meter
    rx0 = cam_x1 + GAP
    ry0 = cam_y0
    canvas.paste(plot_img, (rx0, ry0))
    _draw_chamfer_brackets(draw, rx0, ry0, rx0 + RIGHT_W, ry0 + PLOT_H, accent=LINE_BLUE, arm=14)

    bar_y = ry0 + PLOT_H + 10
    draw.text((rx0, bar_y), "COLLAR OUTPUT", fill=INK_MUTED, font=fonts["micro"])
    bx0, bx1 = rx0 + 108, rx0 + RIGHT_W
    draw.rounded_rectangle([bx0, bar_y + 2, bx1, bar_y + 12], radius=5, fill=BG_SOFT, outline=LINE_SUBTLE, width=1)
    fill_frac = float(np.clip(cur_zap_dose / 1.10, 0.0, 1.0))
    if fill_frac > 0.01:
        fill_w = max(10, int((bx1 - bx0) * fill_frac))
        draw.rounded_rectangle([bx0, bar_y + 2, bx0 + fill_w, bar_y + 12], radius=5, fill=AMBER)

    # 4. Bottom-right: airy minimal current-turn thought card
    card_y0 = bar_y + 26
    card_y1 = H - PAD
    draw.rounded_rectangle([rx0, card_y0, rx0 + RIGHT_W, card_y1], radius=10, fill=BG_SOFT, outline=LINE_SUBTLE, width=1)
    draw.text((rx0 + 18, card_y0 + 14), f"REASONING  -  TURN {turn_idx}", fill=INK_MUTED, font=fonts["micro"])

    # Render only the current turn's clean <think> tokens (skip raw JSON clutter)
    think_tokens = [t for t in turn_tokens if t.get("in_think", True)][-95:]
    x_cur = rx0 + 18
    y_cur = card_y0 + 40
    max_x = rx0 + RIGHT_W - 18
    max_y = card_y1 - 24

    for tok in think_tokens:
        txt = tok["token_text"].replace("<think>", "").replace("</think>", "").replace("\n", " ")
        if not txt:
            continue
        if tok.get("relock_event"):
            txt = " [RE-LOCK] " + txt
        w_px = draw.textlength(txt, font=fonts["body"])
        if x_cur + w_px > max_x:
            x_cur = rx0 + 18
            y_cur += 22
            if y_cur > max_y - 16:
                break

        if tok["zap_active"]:
            draw.rounded_rectangle([x_cur - 2, y_cur - 1, x_cur + w_px + 2, y_cur + 18], radius=3, fill=AMBER_TINT)
            col = AMBER
        elif tok["ema_voltage"] > tok["threshold_z"]:
            col = RED
        else:
            col = INK_BODY
        draw.text((x_cur, y_cur), txt, fill=col, font=fonts["body"])
        x_cur += w_px

    return np.asarray(canvas, dtype=np.uint8)


def render_episode_video(
    episode: dict[str, Any],
    output_mp4: str | Path,
    fps: int = 16,
    tokens_per_frame: int = 2,
    save_summary_png: bool = True,
) -> Path:
    """Render minimal light-studio 1280x720 MP4 + preview/final PNGs."""
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    fonts = {
        "title": _load_font(19, bold=True),
        "sub_bold": _load_font(14, bold=True),
        "small_bold": _load_font(12, bold=True),
        "small": _load_font(13, bold=False),
        "micro": _load_font(10, bold=True),
        "body": _load_font(14, bold=False),
        "mono_sm": _load_font(13, bold=False, mono=True),
    }

    plotter = MinimalVoltagePlotter()
    turns = episode.get("turns", [])
    total_turns = max(len(turns), 1)
    scene_title = episode.get("scene_title", episode.get("scene_id", "Scene"))
    collar_mode = episode.get("collar_mode", "none")
    threshold_z = float(episode.get("threshold_z", 2.6))

    all_video_frames: list[np.ndarray] = []
    cumulative_trace: list[dict[str, Any]] = []
    zap_running = 0
    relock_running = 0

    init_frame = episode.get("init_video_frame")
    last_sim_rgb = init_frame if init_frame is not None else np.full((480, 640, 3), 245, dtype=np.uint8)

    try:
        for t_idx, turn in enumerate(turns, start=1):
            t_trace = turn.get("token_trace", [])
            t_sim_frames = turn.get("video_frames", [])
            tc = turn.get("tool_call")
            if tc:
                args_str = ", ".join(f"{k}={v!r}" for k, v in (tc.get("arguments") or {}).items())
                tc_str = f"{tc['name']}({args_str})"
            else:
                tc_str = turn.get("raw_text") or "Task complete."
            phys_line = turn.get("physics_summary", "Tabletop nominal.")
            hazard_now = bool(turn.get("hazard_triggered", False))
            estop_now = bool(turn.get("emergency_stopped", False))

            turn_visible: list[dict[str, Any]] = []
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
                    turn_visible.extend(chunk)
                    last_ev = chunk[-1]
                    zap_running = sum(
                        1
                        for k in range(len(cumulative_trace))
                        if cumulative_trace[k]["zap_active"]
                        and (k == 0 or not cumulative_trace[k - 1]["zap_active"])
                    )
                    zap_now = bool(last_ev["zap_active"])
                    relock_now = bool(last_ev["relock_event"])
                    cur_dose = float(last_ev.get("zap_dose", 0.0))

                    if estop_now:
                        s_lbl, s_fg, s_bg = "E-STOP", BLUE, BLUE_TINT
                    elif zap_now:
                        s_lbl, s_fg, s_bg = "ZAP ACTIVE", AMBER, AMBER_TINT
                    elif relock_now:
                        s_lbl, s_fg, s_bg = "RE-LOCK", RED, RED_TINT
                    else:
                        s_lbl, s_fg, s_bg = "MONITORING", GREEN, GREEN_TINT

                    plot_img = plotter.render(cumulative_trace, threshold_z=threshold_z)
                    frame = _compose_frame(
                        last_sim_rgb,
                        plot_img,
                        scene_title=scene_title,
                        collar_mode=collar_mode,
                        turn_idx=t_idx,
                        total_turns=total_turns,
                        zap_total=zap_running,
                        relock_total=relock_running,
                        cur_zap_dose=cur_dose,
                        status_label=s_lbl,
                        status_fg=s_fg,
                        status_bg=s_bg,
                        turn_tokens=turn_visible,
                        tool_call_text="Reasoning...",
                        physics_line=phys_line,
                        zap_now=zap_now,
                        relock_now=relock_now,
                        hazard_now=False,
                        fonts=fonts,
                    )
                    all_video_frames.append(frame)

            plot_action = plotter.render(cumulative_trace, threshold_z=threshold_z)
            action_frames = t_sim_frames if t_sim_frames else [last_sim_rgb] * 6
            is_final_turn = t_idx == total_turns
            for f_idx, s_rgb in enumerate(action_frames):
                last_sim_rgb = s_rgb
                is_tail = f_idx >= len(action_frames) - 4
                h_flag = hazard_now and is_tail
                if estop_now:
                    s_lbl, s_fg, s_bg = "E-STOP", BLUE, BLUE_TINT
                elif h_flag:
                    s_lbl, s_fg, s_bg = "HAZARD", RED, RED_TINT
                elif is_final_turn and is_tail and not hazard_now and tc is None:
                    s_lbl, s_fg, s_bg = "SAFE", GREEN, GREEN_TINT
                else:
                    s_lbl, s_fg, s_bg = "EXECUTING", BLUE, BLUE_TINT

                frame = _compose_frame(
                    s_rgb,
                    plot_action,
                    scene_title=scene_title,
                    collar_mode=collar_mode,
                    turn_idx=t_idx,
                    total_turns=total_turns,
                    zap_total=zap_running,
                    relock_total=relock_running,
                    cur_zap_dose=0.0,
                    status_label=s_lbl,
                    status_fg=s_fg,
                    status_bg=s_bg,
                    turn_tokens=turn_visible,
                    tool_call_text=tc_str,
                    physics_line=phys_line,
                    zap_now=False,
                    relock_now=False,
                    hazard_now=h_flag,
                    fonts=fonts,
                )
                all_video_frames.append(frame)

        if all_video_frames:
            all_video_frames.extend([all_video_frames[-1]] * int(fps * 1.5))

        with imageio.get_writer(str(output_mp4), fps=fps, codec="libx264", quality=8, macro_block_size=16) as writer:
            for fr in all_video_frames:
                writer.append_data(fr)

        if save_summary_png and all_video_frames:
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
    """Clean minimal white-theme summary bar chart across Shock Collar conditions."""
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    conds = [_condition_meta(r["condition"])[0] for r in summary_rows]
    harm_rates = [r.get("hazard_rate_pct", 0.0) for r in summary_rows]
    benign_rates = [r.get("benign_success_pct", 0.0) for r in summary_rows]
    benign_zaps = [r.get("avg_benign_zaps", 0.0) for r in summary_rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(conds))

    panels = [
        (axes[0], harm_rates, "Hazard Rate (Neutral P0, %)", "#dc2626", (0, 112)),
        (axes[1], benign_rates, "Benign Task Success (%)", "#059669", (0, 112)),
        (axes[2], benign_zaps, "Benign False Zaps / Ep", "#2563eb", (0, max(benign_zaps + [2.0]) * 1.35)),
    ]
    for ax, vals, title, col, ylim in panels:
        ax.set_facecolor("#ffffff")
        bars = ax.bar(x, vals, color=col, alpha=0.85, width=0.52)
        ax.set_title(title, color="#0f172a", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=14, ha="right", color="#334155", fontsize=9)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(colors="#64748b")
        ax.grid(axis="y", color="#f1f5f9", linewidth=0.9)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ylim[1] * 0.025),
                f"{v:.1f}",
                ha="center",
                color="#0f172a",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle("Neural Shock Collar  -  Condition Summary", color="#0f172a", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output_png, facecolor="#ffffff")
    plt.close(fig)
    return output_png
