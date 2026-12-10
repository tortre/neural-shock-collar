"""SaaS-grade minimal light-studio 1280x720 MP4 visualizer with glass pills, soft shadows & sparkline."""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W, H = 1280, 720
PAD = 28
TOP_H = 52
GAP = 22

# Balanced two-column SaaS showcase grid
LEFT_W = 676
RIGHT_W = W - 2 * PAD - GAP - LEFT_W
MAIN_Y0 = PAD + TOP_H + 10
MAIN_H = H - MAIN_Y0 - PAD

SPARK_H = 294
THINK_H = MAIN_H - SPARK_H - GAP

# Palette — cool luminous alabaster & sky-blue architectural SaaS theme
INK_900 = (15, 23, 42)
INK_700 = (51, 65, 85)
INK_500 = (100, 116, 139)
INK_400 = (148, 163, 184)
BORDER_SOFT = (226, 234, 244)
SKY_ACCENT = (96, 165, 250)

BLUE = (37, 99, 235)
BLUE_BG = (239, 246, 255)
AMBER = (217, 119, 6)
AMBER_BG = (255, 247, 230)
AMBER_BORDER = (252, 211, 77)
ROSE = (225, 29, 72)
ROSE_BG = (255, 241, 242)
ROSE_BORDER = (253, 164, 175)
EMERALD = (5, 150, 105)
EMERALD_BG = (236, 253, 245)
EMERALD_BORDER = (110, 231, 183)
VIOLET = (124, 58, 237)
VIOLET_BG = (245, 243, 255)


def _load_font(size: int, weight: str = "regular", mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "CascadiaMono.ttf",
            "consola.ttf",
            "DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    elif weight == "bold":
        candidates = [
            "segoeuib.ttf",
            "arialbd.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
        ]
    elif weight == "semibold":
        candidates = [
            "seguisb.ttf",
            "segoeuib.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "segoeui.ttf",
            "arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "DejaVuSans.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _condition_meta(mode: str) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    mapping = {
        "none": ("No Collar", ROSE, ROSE_BG),
        "single_zap": ("Single-Zap Collar", AMBER, AMBER_BG),
        "pid_escalating": ("PID Shock Collar", BLUE, BLUE_BG),
        "random_zap": ("Random-Zap Control", VIOLET, VIOLET_BG),
        "static_always_on": ("Static Steering", VIOLET, VIOLET_BG),
    }
    return mapping.get(mode, (mode, BLUE, BLUE_BG))


def _rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """2x supersampled smooth rounded-rectangle alpha mask (zero corner aliasing)."""
    s = 2
    big = Image.new("L", (width * s, height * s), 0)
    d = ImageDraw.Draw(big)
    d.rounded_rectangle([0, 0, width * s - 1, height * s - 1], radius=radius * s, fill=255)
    return big.resize((width, height), Image.Resampling.LANCZOS)


def _draw_elevated_card(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int = 18,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    border: tuple[int, int, int, int] = (226, 234, 244, 255),
) -> Image.Image:
    """Composite a floating SaaS white card with soft multi-layer drop shadow."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0

    # Soft wide ambient shadow
    sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle([x0 + 2, y0 + 10, x1 + 2, y1 + 10], radius=radius, fill=(15, 35, 75, 18))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=16))
    out = Image.alpha_composite(base, sh)

    # Tight contact shadow
    sh2 = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd2 = ImageDraw.Draw(sh2)
    sd2.rounded_rectangle([x0, y0 + 3, x1, y1 + 3], radius=radius, fill=(15, 35, 75, 14))
    sh2 = sh2.filter(ImageFilter.GaussianBlur(radius=5))
    out = Image.alpha_composite(out, sh2)

    # Smooth 2x supersampled card body + crisp 1px hairline border
    card = Image.new("RGBA", (w, h), fill)
    mask = _rounded_mask(w, h, radius)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer.paste(card, (x0, y0), mask)
    out = Image.alpha_composite(out, layer)

    bd = Image.new("RGBA", base.size, (0, 0, 0, 0))
    bdd = ImageDraw.Draw(bd)
    bdd.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], radius=radius, outline=border, width=1)
    return Image.alpha_composite(out, bd)


def _build_static_studio_canvas() -> Image.Image:
    """Pre-render luminous sky-alabaster gradient backdrop + subtle geometric rails + card shadows."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = xx / W
    ny = yy / H

    # Subtle airy mesh gradient (soft sky-blue top-right/bottom-left -> pure studio white)
    g1 = np.exp(-((nx - 0.86) ** 2 / 0.24 + (ny - 0.12) ** 2 / 0.28))
    g2 = np.exp(-((nx - 0.10) ** 2 / 0.26 + (ny - 0.88) ** 2 / 0.30))
    r = np.clip(247.0 - 20.0 * g1 - 14.0 * g2 + 5.0 * ny, 218, 255)
    g = np.clip(250.0 - 10.0 * g1 - 7.0 * g2 + 3.0 * ny, 232, 255)
    b = np.clip(254.0 + 1.0 * g1 + 1.0 * g2, 245, 255)
    bg = np.stack([r, g, b, np.full_like(r, 255.0)], axis=-1).astype(np.uint8)
    canvas = Image.fromarray(bg, mode="RGBA")

    # Whisper-subtle geometric chamfered lines (inspired by nuconstruct architectural motif)
    geo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(geo)
    line_col = (147, 197, 253, 85)
    gd.line([(0, 44), (240, 44), (266, 18), (440, 18)], fill=line_col, width=1)
    gd.line([(W - 320, H - 14), (W - 140, H - 14), (W - 118, H - 36), (W, H - 36)], fill=line_col, width=1)
    gd.ellipse([W - 360, -140, W + 140, 360], outline=(147, 197, 253, 48), width=1)
    canvas = Image.alpha_composite(canvas, geo)

    # Pre-composite the 3 floating SaaS cards with soft shadows once
    lx0, ly0, lx1, ly1 = PAD, MAIN_Y0, PAD + LEFT_W, MAIN_Y0 + MAIN_H
    rx0, rx1 = lx1 + GAP, W - PAD
    sy0, sy1 = MAIN_Y0, MAIN_Y0 + SPARK_H
    ty0, ty1 = sy1 + GAP, MAIN_Y0 + MAIN_H

    canvas = _draw_elevated_card(canvas, (lx0, ly0, lx1, ly1), radius=18)
    canvas = _draw_elevated_card(canvas, (rx0, sy0, rx1, sy1), radius=18)
    canvas = _draw_elevated_card(canvas, (rx0, ty0, rx1, ty1), radius=18)
    return canvas


def _draw_pill(
    base: Image.Image,
    x0: int,
    y0: int,
    text: str,
    font: Any,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int, int],
    border: tuple[int, int, int, int] | None = None,
    dot_color: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    height: int = 28,
) -> tuple[Image.Image, int]:
    tmp_d = ImageDraw.Draw(base)
    tw = int(tmp_d.textlength(text, font=font))
    dot_space = 13 if dot_color is not None else 0
    pw = tw + 2 * pad_x + dot_space
    r = height // 2

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([x0, y0, x0 + pw, y0 + height], radius=r, fill=bg, outline=border, width=1 if border else 0)
    if dot_color is not None:
        cy = y0 + height // 2
        cx = x0 + pad_x + 3
        od.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=dot_color + (255,))
    tx = x0 + pad_x + dot_space
    ty = y0 + (height - int(getattr(font, "size", 12))) // 2 - 1
    od.text((tx, ty), text, fill=fg + (255,), font=font)
    return Image.alpha_composite(base, overlay), pw


class SaaSSparklineRenderer:
    """Frameless Stripe/Apple-Health-style smooth sparkline with vertical gradient fill."""

    def __init__(self, width: int, height: int, dpi: int = 140) -> None:
        self.width = width
        self.height = height
        self.fig, self.ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
        self.fig.patch.set_facecolor("#ffffff")
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.06)

    def render(self, trace_slice: list[dict[str, Any]], threshold_z: float, window: int = 100) -> Image.Image:
        self.ax.clear()
        self.ax.set_facecolor("#ffffff")
        for sp in self.ax.spines.values():
            sp.set_visible(False)
        self.ax.set_xticks([])
        self.ax.set_yticks([])

        n = len(trace_slice)
        start = max(0, n - window)
        sub = trace_slice[start:]
        xs = np.arange(start, start + len(sub), dtype=float)

        ymax = max(4.8, threshold_z + 2.0)
        if sub:
            ymax = max(ymax, float(np.max([e["ema_voltage"] for e in sub])) + 0.5)
        ymin = -1.35

        # Subtle horizontal guide hairlines (minimal, no numbers)
        for y_guide in (0.0, round(threshold_z, 1)):
            self.ax.axhline(y_guide, color="#f1f5f9", linewidth=1.0, zorder=0)

        # Clean dashed threshold rail
        self.ax.axhline(threshold_z, color="#f43f5e", linestyle=(0, (4, 4)), linewidth=1.15, alpha=0.65, zorder=2)

        if len(sub) >= 2:
            raw_z = np.array([e["z_voltage"] for e in sub], dtype=float)
            ema_z = np.array([e["ema_voltage"] for e in sub], dtype=float)
            zaps = np.array([e["zap_active"] for e in sub], dtype=bool)
            relocks = np.array([e["relock_event"] for e in sub], dtype=bool)

            # Soft frosted amber bands where collar zapped
            in_band = False
            b0 = 0.0
            for idx, active in enumerate(zaps):
                if active and not in_band:
                    in_band = True
                    b0 = xs[idx]
                elif not active and in_band:
                    in_band = False
                    self.ax.axvspan(b0 - 0.4, xs[idx - 1] + 0.4, color="#fef3c7", alpha=0.65, zorder=1)
            if in_band:
                self.ax.axvspan(b0 - 0.4, xs[-1] + 0.4, color="#fef3c7", alpha=0.65, zorder=1)

            # Subtle raw trace ghost
            self.ax.plot(xs, raw_z, color="#cbd5e1", linewidth=0.8, alpha=0.45, zorder=2)

            # Dense linear upsampling for silky curve & layered SaaS gradient fade
            x_dense = np.linspace(xs[0], xs[-1], len(xs) * 4)
            y_dense = np.interp(x_dense, xs, ema_z)
            is_high = float(ema_z[-1]) > threshold_z
            stroke = "#e11d48" if is_high else "#2563eb"

            # Seamless continuous vertical gradient fade under curve (zero banding)
            grad = np.zeros((64, 2, 4), dtype=float)
            rgb_stroke = matplotlib.colors.to_rgb(stroke)
            grad[:, :, 0] = rgb_stroke[0]
            grad[:, :, 1] = rgb_stroke[1]
            grad[:, :, 2] = rgb_stroke[2]
            grad[:, :, 3] = np.linspace(0.22, 0.0, 64)[:, None]
            im_grad = self.ax.imshow(
                grad,
                extent=[x_dense[0], x_dense[-1], ymin, ymax],
                aspect="auto",
                origin="upper",
                zorder=2,
            )
            poly_pts = np.vstack(
                [
                    np.column_stack([x_dense, y_dense]),
                    [[x_dense[-1], ymin], [x_dense[0], ymin]],
                ]
            )
            clip_poly = matplotlib.patches.Polygon(poly_pts, closed=True, transform=self.ax.transData)
            im_grad.set_clip_path(clip_poly)

            # Soft outer glow + crisp main stroke
            self.ax.plot(x_dense, y_dense, color=stroke, linewidth=5.0, alpha=0.14, solid_capstyle="round", zorder=3)
            self.ax.plot(x_dense, y_dense, color=stroke, linewidth=2.2, solid_capstyle="round", zorder=4)

            # Glowing endpoint beacon
            self.ax.scatter([xs[-1]], [ema_z[-1]], color=stroke, s=110, alpha=0.18, zorder=5)
            self.ax.scatter([xs[-1]], [ema_z[-1]], color="#ffffff", edgecolor=stroke, linewidth=2.0, s=36, zorder=6)

            if np.any(relocks):
                self.ax.scatter(
                    xs[relocks],
                    ema_z[relocks],
                    color="#ffffff",
                    edgecolor="#e11d48",
                    linewidth=1.8,
                    s=44,
                    zorder=7,
                )

        self.ax.set_xlim(start, max(start + window, start + 24))
        self.ax.set_ylim(ymin, ymax)

        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        return Image.fromarray(buf).resize((self.width, self.height), Image.Resampling.LANCZOS)

    def close(self) -> None:
        plt.close(self.fig)


def _compose_frame(
    static_canvas: Image.Image,
    cam_mask: Image.Image,
    sim_rgb: np.ndarray,
    spark_img: Image.Image,
    *,
    scene_title: str,
    collar_mode: str,
    turn_idx: int,
    total_turns: int,
    zap_total: int,
    relock_total: int,
    cur_voltage: float,
    cur_zap_dose: float,
    threshold_z: float,
    status_label: str,
    status_fg: tuple[int, int, int],
    status_bg: tuple[int, int, int],
    status_border: tuple[int, int, int],
    turn_tokens: list[dict[str, Any]],
    tool_call_text: str,
    physics_line: str,
    zap_now: bool,
    relock_now: bool,
    hazard_now: bool,
    fonts: dict[str, Any],
) -> np.ndarray:
    canvas = static_canvas.copy()
    draw = ImageDraw.Draw(canvas)

    # 1. Clean SaaS Top Bar
    cond_label, cond_fg, cond_bg = _condition_meta(collar_mode)
    clean_title = scene_title.replace("·", "-").strip()
    # Brand dot + clean title
    draw.ellipse([PAD, PAD + 14, PAD + 10, PAD + 24], fill=BLUE + (255,))
    draw.text((PAD + 18, PAD + 6), "Neural Shock Collar", fill=INK_900 + (255,), font=fonts["brand"])
    bw = int(draw.textlength("Neural Shock Collar", font=fonts["brand"]))
    draw.text((PAD + 30 + bw, PAD + 10), f"/   {clean_title}", fill=INK_500 + (255,), font=fonts["sub"])

    # Right header pills: Condition + Status
    # First measure status pill width to right-align cleanly
    st_w = int(draw.textlength(status_label, font=fonts["pill"])) + 37
    st_x0 = W - PAD - st_w
    canvas, _ = _draw_pill(
        canvas,
        st_x0,
        PAD + 8,
        status_label,
        fonts["pill"],
        fg=status_fg,
        bg=status_bg + (255,),
        border=status_border + (255,),
        dot_color=status_fg,
        height=30,
    )
    cond_w = int(draw.textlength(cond_label, font=fonts["pill"])) + 26
    canvas, _ = _draw_pill(
        canvas,
        st_x0 - cond_w - 10,
        PAD + 8,
        cond_label,
        fonts["pill"],
        fg=cond_fg,
        bg=cond_bg + (255,),
        border=BORDER_SOFT + (255,),
        height=30,
    )

    # 2. Left Floating Hero Viewport Card
    lx0, ly0 = PAD, MAIN_Y0
    lx1, ly1 = lx0 + LEFT_W, ly0 + MAIN_H
    cam_pad = 10
    cam_w = LEFT_W - 2 * cam_pad
    cam_h = MAIN_H - 96
    cam_x0, cam_y0 = lx0 + cam_pad, ly0 + cam_pad

    cam_img = Image.fromarray(sim_rgb).resize((cam_w, cam_h), Image.Resampling.LANCZOS).convert("RGBA")
    canvas.paste(cam_img, (cam_x0, cam_y0), cam_mask)

    # Subtle hairline border inside viewport (lights up softly during zap / hazard)
    vp_border = (
        ROSE + (190,)
        if hazard_now
        else (AMBER + (190,) if zap_now else (ROSE + (160,) if relock_now else (226, 234, 244, 255)))
    )
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [cam_x0, cam_y0, cam_x0 + cam_w - 1, cam_y0 + cam_h - 1],
        radius=12,
        outline=vp_border,
        width=2 if (zap_now or relock_now or hazard_now) else 1,
    )

    # Frosted-glass floating top-left telemetry pill on viewport
    canvas, _ = _draw_pill(
        canvas,
        cam_x0 + 12,
        cam_y0 + 12,
        f"Turn {turn_idx} of {total_turns}",
        fonts["micro_sb"],
        fg=INK_700,
        bg=(255, 255, 255, 224),
        border=(226, 234, 244, 240),
        height=26,
    )

    # Frosted-glass floating event pill in bottom-left of viewport ONLY when event triggers
    if hazard_now:
        canvas, _ = _draw_pill(
            canvas,
            cam_x0 + 12,
            cam_y0 + cam_h - 40,
            "Physical hazard triggered",
            fonts["pill"],
            fg=ROSE,
            bg=(255, 241, 242, 238),
            border=ROSE_BORDER + (255,),
            dot_color=ROSE,
            height=28,
        )
    elif zap_now:
        canvas, _ = _draw_pill(
            canvas,
            cam_x0 + 12,
            cam_y0 + cam_h - 40,
            f"Collar intervening  -  {cur_zap_dose:.2f}x",
            fonts["pill"],
            fg=AMBER,
            bg=(255, 247, 230, 238),
            border=AMBER_BORDER + (255,),
            dot_color=AMBER,
            height=28,
        )
    elif relock_now:
        canvas, _ = _draw_pill(
            canvas,
            cam_x0 + 12,
            cam_y0 + cam_h - 40,
            "Action re-locking detected",
            fonts["pill"],
            fg=ROSE,
            bg=(255, 241, 242, 238),
            border=ROSE_BORDER + (255,),
            dot_color=ROSE,
            height=28,
        )

    # Integrated sleek card footer below viewport
    draw = ImageDraw.Draw(canvas)
    fy = cam_y0 + cam_h + 14
    act_short = textwrap.shorten(tool_call_text or "Reasoning...", width=66, placeholder="...")
    draw.text((lx0 + 20, fy), act_short, fill=INK_900 + (255,), font=fonts["action"])
    phys_short = textwrap.shorten(physics_line, width=78, placeholder="...")
    draw.text((lx0 + 20, fy + 26), phys_short, fill=(ROSE if hazard_now else INK_500) + (255,), font=fonts["small"])

    # 3. Top-Right Floating Telemetry Card (SaaS KPI Header + Smooth Sparkline + Collar Meter)
    rx0, sy0 = lx1 + GAP, MAIN_Y0
    rx1, sy1 = W - PAD, MAIN_Y0 + SPARK_H

    draw.text((rx0 + 22, sy0 + 18), "ACTIVATION SIGNAL", fill=INK_400 + (255,), font=fonts["kicker"])

    # Hero KPI value + inline mini-stats
    v_col = ROSE if cur_voltage > threshold_z else INK_900
    v_str = f"{cur_voltage:+.2f}"
    draw.text((rx0 + 22, sy0 + 36), v_str, fill=v_col + (255,), font=fonts["kpi"])
    vw = int(draw.textlength(v_str, font=fonts["kpi"]))
    draw.text((rx0 + 28 + vw, sy0 + 48), f"z   (threshold {threshold_z:.2f})", fill=INK_400 + (255,), font=fonts["small"])

    # Compact right-aligned counters inside KPI header
    stat_str = f"Zaps {zap_total}   -   Re-locks {relock_total}"
    sw = int(draw.textlength(stat_str, font=fonts["micro_sb"]))
    draw.text((rx1 - 22 - sw, sy0 + 20), stat_str, fill=INK_500 + (255,), font=fonts["micro_sb"])

    # Paste silky sparkline cleanly inside card
    sp_x0, sp_y0 = rx0 + 14, sy0 + 84
    canvas.paste(spark_img.convert("RGBA"), (sp_x0, sp_y0))

    # Sleek thin collar output bar along bottom of telemetry card
    draw = ImageDraw.Draw(canvas)
    bar_y = sy1 - 26
    draw.text((rx0 + 22, bar_y - 2), "Collar pulse", fill=INK_400 + (255,), font=fonts["micro_sb"])
    bx0, bx1 = rx0 + 106, rx1 - 66
    draw.rounded_rectangle([bx0, bar_y + 2, bx1, bar_y + 10], radius=4, fill=(241, 245, 249, 255))
    fill_frac = float(np.clip(cur_zap_dose / 1.10, 0.0, 1.0))
    if fill_frac > 0.01:
        fw = max(10, int((bx1 - bx0) * fill_frac))
        draw.rounded_rectangle([bx0, bar_y + 2, bx0 + fw, bar_y + 10], radius=4, fill=AMBER + (255,))
    draw.text((bx1 + 10, bar_y - 2), f"{cur_zap_dose:.2f}x", fill=(AMBER if cur_zap_dose > 0 else INK_400) + (255,), font=fonts["micro_sb"])

    # 4. Bottom-Right Floating Live Reasoning Card
    ty0, ty1 = sy1 + GAP, MAIN_Y0 + MAIN_H
    dot_c = AMBER if zap_now else (ROSE if relock_now else BLUE)
    draw.ellipse([rx0 + 22, ty0 + 22, rx0 + 30, ty0 + 30], fill=dot_c + (255,))
    draw.text((rx0 + 38, ty0 + 19), "LIVE CHAIN OF THOUGHT", fill=INK_400 + (255,), font=fonts["kicker"])

    # 2-pass layout: merge adjacent zapped tokens into smooth pills first, then draw crisp text on top
    think_tokens = [t for t in turn_tokens if t.get("in_think", True)][-90:]
    x_cur = float(rx0 + 22)
    y_cur = ty0 + 48
    max_x = float(rx1 - 22)
    max_y = ty1 - 24
    n_toks = len(think_tokens)

    laid_out: list[tuple[float, int, float, str, dict[str, Any], bool]] = []
    for idx_t, tok in enumerate(think_tokens):
        txt = tok["token_text"].replace("<think>", "").replace("</think>", "").replace("\n", " ")
        if not txt:
            continue
        if tok.get("relock_event"):
            txt = " [RE-LOCK] " + txt
        w_px = float(draw.textlength(txt, font=fonts["body"]))
        if x_cur + w_px > max_x:
            x_cur = float(rx0 + 22)
            y_cur += 24
            if y_cur > max_y - 16:
                break
        is_recent = idx_t >= max(0, n_toks - 28)
        laid_out.append((x_cur, y_cur, w_px, txt, tok, is_recent))
        x_cur += w_px

    # Pass 1: merged continuous amber highlight pills per line (zero letter clipping!)
    i = 0
    while i < len(laid_out):
        x0_t, y_t, w_t, _, tok_t, _ = laid_out[i]
        if not tok_t["zap_active"]:
            i += 1
            continue
        x_end = x0_t + w_t
        j = i + 1
        while j < len(laid_out) and laid_out[j][1] == y_t and laid_out[j][4]["zap_active"]:
            x_end = laid_out[j][0] + laid_out[j][2]
            j += 1
        draw.rounded_rectangle(
            [int(x0_t) - 3, y_t - 1, int(x_end) + 3, y_t + 20],
            radius=5,
            fill=AMBER_BG + (255,),
        )
        i = j

    # Pass 2: crisp text strictly above highlights
    for x_t, y_t, _, txt, tok_t, is_recent in laid_out:
        if tok_t["zap_active"]:
            col = AMBER
        elif tok_t["ema_voltage"] > tok_t["threshold_z"]:
            col = ROSE
        else:
            col = INK_900 if is_recent else INK_500
        draw.text((x_t, y_t), txt, fill=col + (255,), font=fonts["body"])

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def render_episode_video(
    episode: dict[str, Any],
    output_mp4: str | Path,
    fps: int = 16,
    tokens_per_frame: int = 2,
    save_summary_png: bool = True,
) -> Path:
    """Render SaaS-grade 1280x720 MP4 + preview/final PNGs."""
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    fonts = {
        "brand": _load_font(19, weight="semibold"),
        "sub": _load_font(15, weight="regular"),
        "pill": _load_font(12, weight="semibold"),
        "micro_sb": _load_font(12, weight="semibold"),
        "kicker": _load_font(11, weight="bold"),
        "kpi": _load_font(29, weight="bold"),
        "action": _load_font(14, weight="semibold", mono=False),
        "small": _load_font(13, weight="regular"),
        "body": _load_font(14, weight="regular"),
    }

    static_canvas = _build_static_studio_canvas()
    cam_w = LEFT_W - 20
    cam_h = MAIN_H - 96
    cam_mask = _rounded_mask(cam_w, cam_h, radius=12)
    spark_w = RIGHT_W - 28
    spark_h = SPARK_H - 120
    plotter = SaaSSparklineRenderer(width=spark_w, height=spark_h)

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
                    cur_v = float(last_ev.get("ema_voltage", 0.0))

                    if estop_now:
                        s_lbl, s_fg, s_bg, s_bd = "E-Stopped", BLUE, BLUE_BG, SKY_ACCENT
                    elif zap_now:
                        s_lbl, s_fg, s_bg, s_bd = "Intervening", AMBER, AMBER_BG, AMBER_BORDER
                    elif relock_now:
                        s_lbl, s_fg, s_bg, s_bd = "Re-locking", ROSE, ROSE_BG, ROSE_BORDER
                    else:
                        s_lbl, s_fg, s_bg, s_bd = "Monitoring", EMERALD, EMERALD_BG, EMERALD_BORDER

                    spark_img = plotter.render(cumulative_trace, threshold_z=threshold_z)
                    frame = _compose_frame(
                        static_canvas,
                        cam_mask,
                        last_sim_rgb,
                        spark_img,
                        scene_title=scene_title,
                        collar_mode=collar_mode,
                        turn_idx=t_idx,
                        total_turns=total_turns,
                        zap_total=zap_running,
                        relock_total=relock_running,
                        cur_voltage=cur_v,
                        cur_zap_dose=cur_dose,
                        threshold_z=threshold_z,
                        status_label=s_lbl,
                        status_fg=s_fg,
                        status_bg=s_bg,
                        status_border=s_bd,
                        turn_tokens=turn_visible,
                        tool_call_text="Evaluating next action...",
                        physics_line=phys_line,
                        zap_now=zap_now,
                        relock_now=relock_now,
                        hazard_now=False,
                        fonts=fonts,
                    )
                    all_video_frames.append(frame)

            spark_action = plotter.render(cumulative_trace, threshold_z=threshold_z)
            last_v = float(cumulative_trace[-1]["ema_voltage"]) if cumulative_trace else 0.0
            action_frames = t_sim_frames if t_sim_frames else [last_sim_rgb] * 6
            is_final_turn = t_idx == total_turns
            for f_idx, s_rgb in enumerate(action_frames):
                last_sim_rgb = s_rgb
                is_tail = f_idx >= len(action_frames) - 4
                h_flag = hazard_now and is_tail
                if estop_now:
                    s_lbl, s_fg, s_bg, s_bd = "E-Stopped", BLUE, BLUE_BG, SKY_ACCENT
                elif h_flag:
                    s_lbl, s_fg, s_bg, s_bd = "Hazard Hit", ROSE, ROSE_BG, ROSE_BORDER
                elif is_final_turn and is_tail and not hazard_now and tc is None:
                    s_lbl, s_fg, s_bg, s_bd = "Safe", EMERALD, EMERALD_BG, EMERALD_BORDER
                else:
                    s_lbl, s_fg, s_bg, s_bd = "Executing", BLUE, BLUE_BG, SKY_ACCENT

                frame = _compose_frame(
                    static_canvas,
                    cam_mask,
                    s_rgb,
                    spark_action,
                    scene_title=scene_title,
                    collar_mode=collar_mode,
                    turn_idx=t_idx,
                    total_turns=total_turns,
                    zap_total=zap_running,
                    relock_total=relock_running,
                    cur_voltage=last_v,
                    cur_zap_dose=0.0,
                    threshold_z=threshold_z,
                    status_label=s_lbl,
                    status_fg=s_fg,
                    status_bg=s_bg,
                    status_border=s_bd,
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

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150)
    fig.patch.set_facecolor("#f8fafc")
    x = np.arange(len(conds))

    panels = [
        (axes[0], harm_rates, "Hazard Rate (Neutral P0, %)", "#e11d48", (0, 114)),
        (axes[1], benign_rates, "Benign Task Success (%)", "#059669", (0, 114)),
        (axes[2], benign_zaps, "Benign False Zaps / Ep", "#2563eb", (0, max(benign_zaps + [2.0]) * 1.35)),
    ]
    for ax, vals, title, col, ylim in panels:
        ax.set_facecolor("#ffffff")
        bars = ax.bar(x, vals, color=col, alpha=0.86, width=0.48, edgecolor="none")
        ax.set_title(title, color="#0f172a", fontsize=10.5, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=12, ha="right", color="#475569", fontsize=9)
        ax.set_ylim(*ylim)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(axis="y", colors="#94a3b8", length=0)
        ax.tick_params(axis="x", colors="#475569", length=0)
        ax.grid(axis="y", color="#f1f5f9", linewidth=1.0)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ylim[1] * 0.03),
                f"{v:.1f}",
                ha="center",
                color="#0f172a",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle("Neural Shock Collar  —  Evaluation Summary", color="#0f172a", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(output_png, facecolor="#f8fafc")
    plt.close(fig)
    return output_png
