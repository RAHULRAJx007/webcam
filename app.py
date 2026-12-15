"""Unified launcher for all 8 webcam effects (Meme, Domains, and Vanish modes)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import sys

if __name__ == "__main__" and not getattr(sys, "frozen", False):
    from mediapipe_log_filter import needs_filter, run_local_filtered
    if needs_filter(sys.argv[1:]):
        raise SystemExit(run_local_filtered(Path(__file__).resolve(), sys.argv[1:]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from video_pipeline import configure_video_processing, open_camera


# (key, title, subtitle, category, accent_hex)
MODES = (
    ("meme", "Meme Webcam", "8 hand poses with face meme overlays", "MEME", "#34d399"),
    ("gojo", "Gojo Webcam", "Unlimited Void domain + comic + audio", "DOMAIN", "#60a5fa"),
    ("sukuna", "Sukuna Webcam", "Malevolent Shrine + 15 skulls + audio", "DOMAIN", "#f87171"),
    ("normal", "Normal Vanish", "V-sign smooth room dissolve", "VANISH", "#a78bfa"),
    ("naruto", "Naruto Vanish", "Prayer palms + smoke + substitution log", "VANISH", "#fb923c"),
    ("particles", "Particles Vanish", "V-sign wind-blown particle silhouette", "VANISH", "#2dd4bf"),
    ("goku", "Goku", "Instant Transmission teleport + audio", "VANISH", "#facc15"),
    ("itachi", "Itachi", "Crow scatter + Sharingan + blood-red ink", "VANISH", "#ef4444"),
)

RESOLUTIONS = (
    (1280, 720, "720p HD"),
    (1920, 1080, "1080p FHD"),
    (960, 540, "540p Fast"),
)


@lru_cache(maxsize=16)
def _ui_font(size: int, bold: bool = False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    candidates = (
        Path("C:/Windows/Fonts") / name,
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def _hex_rgb(code: str) -> tuple[int, int, int]:
    code = code.lstrip("#")
    return tuple(int(code[i:i + 2], 16) for i in (0, 2, 4))


def _make_background(width: int, height: int) -> Image.Image:
    """Create a subtle dark gradient backdrop with soft ambient glows."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    r = 14.0 + 10.0 * (1.0 - y) + 14.0 * np.exp(-((x - 0.15) ** 2 + (y - 0.12) ** 2) * 8.0)
    g = 17.0 + 11.0 * (1.0 - y) + 18.0 * np.exp(-((x - 0.85) ** 2 + (y - 0.85) ** 2) * 7.0)
    b = 24.0 + 16.0 * (1.0 - y) + 26.0 * np.exp(-((x - 0.15) ** 2 + (y - 0.12) ** 2) * 8.0)
    rgb = np.stack([r, g, b], axis=2).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def choose_effect(args: argparse.Namespace) -> str | None:
    """Display a modern 8-card launcher with resolution/camera/OBS pills."""
    title = "Webcam Suite"
    selected: list[str | None] = [None]
    hovered = [-1]  # 0..7 = mode cards, 10 = res pill, 11 = obs pill, 12 = cam pill

    res_idx = [0]
    for idx, (rw, rh, _) in enumerate(RESOLUTIONS):
        if (args.width, args.height) == (rw, rh):
            res_idx[0] = idx
            break

    win_w, win_h = 980, 620
    margin_x, top_y = 42, 108
    gap_x, gap_y = 22, 16
    cols = 2
    card_w = (win_w - 2 * margin_x - gap_x) // cols
    card_h = 96

    card_rects = []
    for idx in range(len(MODES)):
        r, c = divmod(idx, cols)
        x1 = margin_x + c * (card_w + gap_x)
        y1 = top_y + r * (card_h + gap_y)
        card_rects.append((x1, y1, x1 + card_w, y1 + card_h))

    pill_y1, pill_y2 = win_h - 62, win_h - 24
    pill_rects = {
        10: (margin_x, pill_y1, margin_x + 195, pill_y2),
        11: (margin_x + 210, pill_y1, margin_x + 425, pill_y2),
        12: (margin_x + 440, pill_y1, margin_x + 635, pill_y2),
    }

    backdrop = _make_background(win_w, win_h)
    f_title = _ui_font(28, bold=True)
    f_sub = _ui_font(14, bold=False)
    f_card_title = _ui_font(19, bold=True)
    f_card_desc = _ui_font(13, bold=False)
    f_badge = _ui_font(11, bold=True)
    f_pill = _ui_font(13, bold=True)

    cache_key = [None]
    cached_bgr = [None]

    def render() -> np.ndarray:
        vcam_label = "OBS: Preview Only" if args.virtual_camera is False else "OBS: Auto"
        key = (hovered[0], res_idx[0], args.virtual_camera, args.camera, args.choose_camera)
        if key == cache_key[0] and cached_bgr[0] is not None:
            return cached_bgr[0]

        img = backdrop.copy()
        draw = ImageDraw.Draw(img, "RGBA")

        # Header
        draw.text((margin_x, 26), "WEBCAM SUITE", font=f_title, fill=(242, 246, 250))
        draw.text(
            (margin_x, 64),
            "Select an effect (click or press 1-8)  |  M: Flip  |  F: Fullscreen  |  Q / ESC: Quit",
            font=f_sub,
            fill=(152, 168, 182),
        )

        # 8 Mode Cards
        for idx, ((_, label, detail, category, accent_hex), (x1, y1, x2, y2)) in enumerate(zip(MODES, card_rects)):
            is_hover = hovered[0] == idx
            accent = _hex_rgb(accent_hex)
            fill = (38, 44, 56, 235) if is_hover else (27, 32, 41, 215)
            outline = (*accent, 240) if is_hover else (64, 74, 90, 180)
            draw.rounded_rectangle((x1, y1, x2, y2), radius=14, fill=fill, outline=outline, width=2)

            # Left accent bar
            draw.rounded_rectangle((x1 + 10, y1 + 16, x1 + 15, y2 - 16), radius=3, fill=(*accent, 230))

            # Number pill
            num_box = (x1 + 26, y1 + 18, x1 + 54, y1 + 46)
            draw.rounded_rectangle(num_box, radius=8, fill=(*accent, 38), outline=(*accent, 150), width=1)
            draw.text((x1 + 36, y1 + 23), str(idx + 1), font=f_card_desc, fill=(240, 245, 250))

            # Title & subtitle
            draw.text((x1 + 66, y1 + 19), label, font=f_card_title, fill=(244, 247, 250))
            draw.text((x1 + 66, y1 + 52), detail, font=f_card_desc, fill=(166, 180, 194))

            # Category badge
            bw = 62
            bx1, by1, bx2, by2 = x2 - bw - 14, y1 + 16, x2 - 14, y1 + 38
            draw.rounded_rectangle((bx1, by1, bx2, by2), radius=9, fill=(*accent, 32))
            draw.text((bx1 + 10, by1 + 4), category, font=f_badge, fill=(*accent, 240))

        # Bottom interactive pills
        _, _, res_name = RESOLUTIONS[res_idx[0]]
        cam_label = "Camera: Choose..." if args.choose_camera else f"Camera: #{args.camera}"
        pills = (
            (10, f"Resolution: {res_name}", (96, 165, 250)),
            (11, vcam_label, (52, 211, 153) if args.virtual_camera is not False else (148, 163, 184)),
            (12, cam_label, (192, 132, 252)),
        )
        for pid, text, accent in pills:
            px1, py1, px2, py2 = pill_rects[pid]
            is_hover = hovered[0] == pid
            fill = (42, 49, 62, 235) if is_hover else (28, 33, 42, 215)
            outline = (*accent, 230) if is_hover else (70, 82, 98, 180)
            draw.rounded_rectangle((px1, py1, px2, py2), radius=10, fill=fill, outline=outline, width=1)
            draw.text((px1 + 14, py1 + 10), text, font=f_pill, fill=(230, 238, 246))

        draw.text((win_w - 220, pill_y1 + 11), "Click pills to toggle", font=f_card_desc, fill=(120, 134, 148))

        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        cache_key[0] = key
        cached_bgr[0] = bgr
        return bgr

    def on_mouse(event, x, y, flags, userdata):
        hit = -1
        for idx, (x1, y1, x2, y2) in enumerate(card_rects):
            if x1 <= x <= x2 and y1 <= y <= y2:
                hit = idx
                break
        if hit == -1:
            for pid, (x1, y1, x2, y2) in pill_rects.items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    hit = pid
                    break
        hovered[0] = hit

        if event != cv2.EVENT_LBUTTONUP or hit == -1:
            return
        if 0 <= hit < len(MODES):
            selected[0] = MODES[hit][0]
        elif hit == 10:
            res_idx[0] = (res_idx[0] + 1) % len(RESOLUTIONS)
            args.width, args.height, _ = RESOLUTIONS[res_idx[0]]
        elif hit == 11:
            args.virtual_camera = False if args.virtual_camera is None else None
        elif hit == 12:
            args.choose_camera = not args.choose_camera

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while selected[0] is None:
            cv2.imshow(title, render())
            key = cv2.waitKey(30) & 0xFF
            if ord("1") <= key <= ord("8"):
                selected[0] = MODES[key - ord("1")][0]
            elif key in (ord("q"), 27):
                return None
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return selected[0]
    finally:
        cv2.destroyWindow(title)


def positive_fps(value: str) -> float:
    fps = float(value)
    if not 1 <= fps <= 120:
        raise argparse.ArgumentTypeError("FPS must be between 1 and 120.")
    return fps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Webcam Suite: Meme, Gojo, Sukuna, and Vanish effects."
    )
    parser.add_argument(
        "--mode", choices=[m[0] for m in MODES], default=None,
        help="Start directly in the selected mode without showing the menu.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0).")
    parser.add_argument(
        "--choose-camera", action="store_true",
        help="Show the interactive webcam selector before starting.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Output width (default 1280).")
    parser.add_argument("--height", type=int, default=720, help="Output height (default 720).")
    parser.add_argument("--fps", type=positive_fps, default=30.0, help="Max FPS (default 30).")
    parser.add_argument(
        "--virtual-camera", action=argparse.BooleanOptionalAction, default=None,
        help="Require (--virtual-camera) or disable (--no-virtual-camera) virtual camera output.",
    )
    parser.add_argument("--virtual-backend", default=None, help="Virtual camera backend (e.g. obs, unitycapture).")
    parser.add_argument("--virtual-device", default=None, help="Virtual camera device name.")
    parser.add_argument("--no-mirror", action="store_true", help="Start with mirror disabled.")
    parser.add_argument("--fullscreen", action="store_true", help="Start in fullscreen.")
    parser.add_argument("--gesture-debug", action="store_true", help="Print gesture diagnostics in terminal.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_video_processing()
    args = parse_args(argv)
    mode = args.mode or choose_effect(args)
    if mode is None:
        return 0

    if args.choose_camera:
        from vanish_mode import choose_camera
        chosen = choose_camera(args.camera, mirror=not args.no_mirror)
        if chosen is None:
            return 0
        args.camera = chosen

    if mode == "meme":
        from meme_mode import run_meme_webcam
        run_meme_webcam(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            virtual_camera=args.virtual_camera,
            virtual_backend=args.virtual_backend,
            virtual_device=args.virtual_device,
            fullscreen=args.fullscreen,
        )
        return 0

    if mode in ("gojo", "sukuna"):
        from domain_mode import run_domain_webcam
        return run_domain_webcam(
            mode,
            open_camera,
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            virtual_camera=args.virtual_camera,
            virtual_backend=args.virtual_backend,
            virtual_device=args.virtual_device,
            fullscreen=args.fullscreen,
        )

    from goku_settings import choose_goku_delay
    from vanish_mode import run_camera

    if mode == "goku":
        goku_delay = choose_goku_delay()
        if goku_delay is None:
            return 0
        args.goku_delay = goku_delay

    with ExitStack() as resources:
        return run_camera(args, resources, mode)


if __name__ == "__main__":
    raise SystemExit(main())
