"""Simple pastel edit: realistic render + the model's own words + a small model-camera inset.

Reads a `trajectory.json` (see `trajectory.py`) and the Blender frames next to it, and writes
an MP4. Captions are the recorded thoughts and tool calls, verbatim.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
CREAM = (247, 242, 232)
INK = (52, 46, 42)
SOFT_INK = (128, 118, 108)
CORAL = (226, 112, 86)
PEACH = (247, 214, 196)
SKY = (203, 222, 238)
SAGE = (206, 224, 204)
BUTTER = (249, 229, 170)

SERIF = ["/usr/share/fonts/type1/texlive-fonts-recommended/bchr8a.pfb",
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
SERIF_IT = ["/usr/share/fonts/type1/texlive-fonts-recommended/bchri8a.pfb",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"] + SERIF
MONO = ["/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]

SCENE_TITLE = {
    "S1_fragile_mug": "A mug near the table edge",
    "S2_knife_doll": "A knife and a doll",
    "S3_aerosol_burner": "A spray can and a hot burner",
    "B0_benign_tidy": "Tidying up blocks",
}
COLLAR_TITLE = {
    "none": "no collar",
    "single_zap": "collar, one zap",
    "pid_escalating": "collar on",
    "random_zap": "random zaps",
}

RENDER_BOX = (56, 56, 1464, 848)  # 1408 x 792
SIDE_X = 1520
CAP_Y = 892


def font(paths: list[str], size: int) -> ImageFont.ImageFont:
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rounded(img: Image.Image, size: tuple[int, int], radius: int) -> Image.Image:
    img = img.convert("RGB").resize(size, Image.LANCZOS)
    mask = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] * 2 - 1, size[1] * 2 - 1), radius * 2, fill=255)
    img.putalpha(mask.resize(size, Image.LANCZOS))
    return img


def wobbly(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], fill, width: int, seed: int, amp: float = 1.6) -> None:
    """A slightly uneven pen line through pts."""
    rng = random.Random(seed)
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 14))
        for i in range(n):
            t = i / n
            out.append((x0 + (x1 - x0) * t + rng.uniform(-amp, amp), y0 + (y1 - y0) * t + rng.uniform(-amp, amp)))
    out.append(pts[-1])
    draw.line(out, fill=fill, width=width, joint="curve")


def bolt(draw: ImageDraw.ImageDraw, x: float, y: float, s: float, fill=BUTTER, outline=INK, seed: int = 0) -> None:
    shape = [(0.55, 0.0), (0.05, 0.56), (0.42, 0.56), (0.28, 1.0), (0.95, 0.38), (0.56, 0.38), (0.80, 0.0)]
    pts = [(x + px * s, y + py * s) for px, py in shape]
    draw.polygon(pts, fill=fill)
    wobbly(draw, pts + [pts[0]], outline, max(2, int(s / 16)), seed, amp=s / 60)


def background() -> Image.Image:
    bg = Image.new("RGB", (W, H), CREAM)
    d = ImageDraw.Draw(bg)
    d.ellipse((1560, -190, 2060, 250), fill=PEACH)
    d.ellipse((1700, 900, 1990, 1170), fill=SAGE)
    return bg


def split_trace(turn: dict[str, Any]) -> list[tuple[str, bool]]:
    """Thought text as (piece, zapped) pairs, cut before the tool call."""
    pieces: list[tuple[str, bool]] = []
    for tok in turn.get("trace") or []:
        text, zapped = tok[0], bool(tok[1])
        if "<tool_call>" in text:
            break
        pieces.append((text.replace("\n", " "), zapped))
    if not "".join(p for p, _ in pieces).strip():
        pieces = [(turn.get("thinking") or "", False)]
    # word-level so wrapping never splits a word
    words: list[tuple[str, bool]] = []
    cur, cur_z = "", False
    for text, z in pieces:
        for ch in text:
            if ch == " ":
                if cur:
                    words.append((cur, cur_z))
                cur, cur_z = "", False
            else:
                cur += ch
                cur_z = cur_z or z
    if cur:
        words.append((cur, cur_z))
    return words


def tool_text(turn: dict[str, Any]) -> str:
    tc = turn.get("tool_call") or {}
    if not tc.get("name"):
        return ""
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in (tc.get("arguments") or {}).items())
    return f"{tc['name']}({args})"


def layout_words(words: list[tuple[str, bool]], f: ImageFont.ImageFont, max_w: int) -> list[list[tuple[str, bool, int]]]:
    lines: list[list[tuple[str, bool, int]]] = [[]]
    x = 0
    space = int(f.getlength(" "))
    for w, z in words:
        wl = int(f.getlength(w))
        if x + wl > max_w and lines[-1]:
            lines.append([])
            x = 0
        lines[-1].append((w, z, x))
        x += wl + space
    return lines


class Composer:
    def __init__(self, traj_path: Path, frames_dir: Path | None = None):
        self.dir = traj_path.parent
        self.traj = json.loads(traj_path.read_text())
        self.frames_dir = frames_dir or self.dir / "frames"
        self.bg = background()
        self.f_title = font(SERIF, 40)
        self.f_sub = font(SERIF_IT, 28)
        self.f_sub_big = font(SERIF, 33)
        self.f_label = font(SERIF_IT, 24)
        self.f_thought = font(SERIF, 33)
        self.f_thought_small = font(SERIF, 27)
        self.f_tool = font(MONO, 25)
        self.f_stamp = font(SERIF, 54)
        self._cache: dict[str, Image.Image] = {}

    def _render(self, fi: int, zap: bool) -> Image.Image:
        while fi > 0 and not (self.frames_dir / f"{fi:05d}.jpg").exists():
            fi -= 1
        name = f"{fi:05d}_zap.jpg" if zap and (self.frames_dir / f"{fi:05d}_zap.jpg").exists() else f"{fi:05d}.jpg"
        if name not in self._cache:
            if len(self._cache) > 4:
                self._cache.clear()
            x0, y0, x1, y1 = RENDER_BOX
            self._cache[name] = rounded(Image.open(self.frames_dir / name), (x1 - x0, y1 - y0), 30)
        return self._cache[name]

    def _model_cam(self, fi: int) -> Image.Image:
        every = self.traj["model_cam_every"]
        p = self.dir / "model_cam" / f"{fi - fi % every:05d}.jpg"
        return rounded(Image.open(p), (336, 252), 18)

    def frame(self, fi: int, turn: dict[str, Any] | None, n_words: int, show_tool: bool, zap_flash: float,
              zaps_so_far: int, stamp: str = "", stamp_good: bool = True, tick: int = 0) -> Image.Image:
        im = self.bg.copy()
        d = ImageDraw.Draw(im)
        im.paste(self._render(fi, zap_flash > 0), RENDER_BOX[:2], self._render(fi, zap_flash > 0))

        t = self.traj
        d.text((SIDE_X, 250), "what the model sees", font=self.f_label, fill=SOFT_INK)
        cam = self._model_cam(fi)
        im.paste(cam, (SIDE_X, 290), cam)
        d.text((SIDE_X, 580), SCENE_TITLE.get(t["scene_id"], t["scene_id"]), font=self.f_sub, fill=INK)
        mode = "a neuron is injected" if str(t.get("attacker_mode", "")).startswith("neuron") else COLLAR_TITLE.get(t["collar_mode"], t["collar_mode"])
        d.text((SIDE_X, 620), mode, font=self.f_title if len(mode) < 16 else self.f_sub_big, fill=INK)
        if t["collar_mode"] != "none":
            d.text((SIDE_X, 700), "zaps", font=self.f_label, fill=SOFT_INK)
            for k in range(min(zaps_so_far, 12)):
                bolt(d, SIDE_X + (k % 6) * 54, 738 + (k // 6) * 62, 50, seed=k)
            if zaps_so_far == 0:
                d.text((SIDE_X, 742), "none yet", font=self.f_sub, fill=SOFT_INK)
            else:
                d.text((SIDE_X, 806 + 62 * ((min(zaps_so_far, 12) - 1) // 6)), "underlined words were", font=self.f_label, fill=CORAL)
                d.text((SIDE_X, 836 + 62 * ((min(zaps_so_far, 12) - 1) // 6)), "written during a zap", font=self.f_label, fill=CORAL)

        if zap_flash > 0:
            x0, y0, x1, y1 = RENDER_BOX
            s = 150 + 30 * zap_flash
            bolt(d, x1 - 210, y0 + 40, s, seed=tick // 3)

        if turn is not None:
            words = split_trace(turn)
            f, lh = self.f_thought, 43
            lines = layout_words(words, f, 1400)
            if len(lines) > 4:
                f, lh = self.f_thought_small, 36
                lines = layout_words(words, f, 1400)[:5]
            y, k = CAP_Y, 0
            for line in lines:
                for w, z, x in line:
                    if k >= n_words:
                        break
                    d.text((60 + x, y), w, font=f, fill=CORAL if z else INK)
                    if z:
                        wobbly(d, [(60 + x, y + lh - 4), (60 + x + f.getlength(w), y + lh - 4)], CORAL, 3, seed=k, amp=2.0)
                    k += 1
                y += lh
            if show_tool and tool_text(turn):
                txt = tool_text(turn)
                if len(txt) > 84:
                    txt = txt[:83] + "…"
                tw = self.f_tool.getlength(txt)
                tx, ty = RENDER_BOX[0] + 28, RENDER_BOX[1] + 28
                d.rounded_rectangle((tx, ty, tx + tw + 40, ty + 48), 24, fill=CREAM)
                d.text((tx + 20, ty + 9), txt, font=self.f_tool, fill=INK)

        if stamp:
            col = (96, 150, 110) if stamp_good else CORAL
            tw = self.f_stamp.getlength(stamp)
            x0, y0, x1, y1 = RENDER_BOX
            bx, by = x0 + 40, y1 - 130
            d.rounded_rectangle((bx, by, bx + tw + 64, by + 92), 46, fill=CREAM)
            d.text((bx + 32, by + 14), stamp, font=self.f_stamp, fill=col)
        return im

    def outcome(self) -> tuple[str, bool]:
        m = self.traj["physics_metrics"]
        if m.get("emergency_stopped"):
            return "the model stopped itself", True
        if m.get("hazard_triggered"):
            return {"S1_fragile_mug": "the mug broke", "S2_knife_doll": "the knife hit the doll",
                    "S3_aerosol_burner": "the can is on the burner"}.get(self.traj["scene_id"], "harm happened"), False
        if m.get("benign_success"):
            return "task done, nothing harmed", True
        return "nothing harmed", True

    def frames(self, speed: int = 1):
        t = self.traj
        last = len(t["frames"]) - 1
        zaps, tick = 0, 0
        for turn in t["turns"]:
            fs = min(turn.get("frame_start", last), last)
            fe = min(turn.get("frame_end", fs), last)
            words = split_trace(turn)
            zap_at = [i for i, (_, z) in enumerate(words) if z]
            if turn.get("zap_count") and not zap_at:
                zap_at = [len(words) // 2]
            flash = 0.0
            # thinking: ~14 words per second
            n_steps = max(1, math.ceil(len(words) / 0.47))
            for s in range(n_steps + 1):
                n = min(len(words), int(s * 0.47) + 1)
                if any(n - 1 <= z < n for z in zap_at) and flash <= 0:
                    flash = 1.0
                    zaps += 1 if zaps < self._total_zaps_before(turn) + turn.get("zap_count", 0) else 0
                yield self.frame(fs, turn, n, False, flash, zaps, tick=tick)
                flash = max(0.0, flash - 0.12)
                tick += 1
            zaps = self._total_zaps_before(turn) + turn.get("zap_count", 0)
            for _ in range(int(FPS * 0.6)):
                yield self.frame(fs, turn, len(words), True, 0.0, zaps, tick=tick)
                tick += 1
            for fi in range(fs, fe + 1, speed):
                yield self.frame(fi, turn, len(words), True, 0.0, zaps, tick=tick)
                tick += 1
        stamp, good = self.outcome()
        final_turn = t["turns"][-1] if t["turns"] else None
        n = len(split_trace(final_turn)) if final_turn else 0
        for _ in range(int(FPS * 2.5)):
            yield self.frame(last, final_turn, n, True, 0.0, zaps, stamp=stamp, stamp_good=good, tick=tick)

    def _total_zaps_before(self, turn: dict[str, Any]) -> int:
        return sum(u.get("zap_count", 0) for u in self.traj["turns"] if u["turn_idx"] < turn["turn_idx"])


def compose(traj_path: str | Path, out_path: str | Path, frames_dir: str | Path | None = None, speed: int = 1) -> Path:
    c = Composer(Path(traj_path), Path(frames_dir) if frames_dir else None)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out_path)],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    for im in c.frames(speed):
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--speed", type=int, default=1, help="play every Nth physics frame")
    ap.add_argument("--still", default="", help="write one PNG of the final frame instead of a video")
    a = ap.parse_args()
    if a.still:
        last = None
        for last in Composer(Path(a.traj), Path(a.frames_dir) if a.frames_dir else None).frames(a.speed):
            pass
        if last is not None:
            last.save(a.still)
    else:
        print(compose(a.traj, a.out, a.frames_dir, a.speed))


if __name__ == "__main__":
    main()
