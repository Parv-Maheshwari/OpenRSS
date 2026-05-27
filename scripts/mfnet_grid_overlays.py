# Build per-frame 3-row × 4-col qualitative grids for the OpenRSS MFNet evaluation.
#
# Mirror of scripts/god_grid_overlays.py — same layout, same caption convention, same raw-grayscale
# thermal (matches the model input; no jet colormap). The "mask" cells show literally what the
# model received when one modality was zeroed during the ablation runs.
#
# Layout per frame:
#   row 1: RGB         | thermal             | GT | prediction (full RGB+T)
#   row 2: RGB         | thermal mask (0)    | GT | prediction (RGB-only)
#   row 3: RGB mask (0)| thermal             | GT | prediction (thermal-only)
#
# Predictions are read from disk; produced by own_MF.py with these weight_names:
#   Pred_openrss_<frame>.png              ← default run, "a pohot of " (training prompt)
#   Pred_openrss_rgbonly_<frame>.png      ← --mask_modality rgb_only run
#   Pred_openrss_thermalonly_<frame>.png  ← --mask_modality thermal_only run
#
# Run from repo root (no GPU needed):
#   .venv/bin/python scripts/mfnet_grid_overlays.py

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.util import get_palette_MF  # noqa: E402


DATA_DIR = "/home/ubuntu/mnt/mfnet"
SPLIT_TXT = os.path.join(DATA_DIR, "test.txt")
PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_MF")
OUT_DIR = os.path.join(REPO_ROOT, "result", "Pred", "overlays_MFNet_grid")
FULL_PRED_PREFIX = "Pred_openrss_unknown_"
RGB_PRED_PREFIX = "Pred_openrss_unknown_rgbonly_"
TH_PRED_PREFIX = "Pred_openrss_unknown_thermalonly_"

INPUT_H, INPUT_W = 480, 640
LABEL_BAR_H = 22

_PALETTE = get_palette_MF().astype(np.uint8)


def _load_rgba(name):
    p = os.path.join(DATA_DIR, "images", f"{name}.png")
    arr = np.asarray(Image.open(p))
    if arr.shape[-1] != 4:
        raise RuntimeError(f"expected 4-channel MFNet image at {p}, got shape {arr.shape}")
    return arr


def _load_gt(name):
    # MFNet labels: single-channel uint8 with class IDs 0..8. Colorize via the upstream palette.
    p = os.path.join(DATA_DIR, "labels", f"{name}.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    return _PALETTE[raw]


def _load_pred(prefix, name):
    p = os.path.join(PRED_DIR, f"{prefix}{name}.png")
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def _captioned(panel_rgb, title):
    bar = Image.new("RGB", (panel_rgb.shape[1], LABEL_BAR_H), color=(0, 0, 0))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, 3), title, fill=(255, 255, 255), font=font)
    return np.vstack([np.asarray(bar, dtype=np.uint8), panel_rgb])


def _process_frame(name):
    rgba = _load_rgba(name)
    rgb = rgba[:, :, :3]
    therm = np.stack([rgba[:, :, 3]] * 3, axis=-1)
    gt = _load_gt(name)
    black = np.zeros_like(rgb)

    pred_full = _load_pred(FULL_PRED_PREFIX, name)
    pred_rgb_only = _load_pred(RGB_PRED_PREFIX, name)
    pred_th_only = _load_pred(TH_PRED_PREFIX, name)

    row1 = [
        _captioned(rgb,           "RGB"),
        _captioned(therm,         "thermal"),
        _captioned(gt,            "GT"),
        _captioned(pred_full,     "prediction (full RGB+T)"),
    ]
    row2 = [
        _captioned(rgb,           "RGB"),
        _captioned(black,         "thermal mask (zeroed)"),
        _captioned(gt,            "GT"),
        _captioned(pred_rgb_only, "prediction (RGB-only)"),
    ]
    row3 = [
        _captioned(black,         "RGB mask (zeroed)"),
        _captioned(therm,         "thermal"),
        _captioned(gt,            "GT"),
        _captioned(pred_th_only,  "prediction (thermal-only)"),
    ]
    grid = np.vstack([np.hstack(row1), np.hstack(row2), np.hstack(row3)])
    Image.fromarray(grid).save(os.path.join(OUT_DIR, f"{name}.png"), optimize=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SPLIT_TXT) as f:
        frames = [line.strip() for line in f if line.strip()]
    for i, name in enumerate(frames):
        _process_frame(name)
        if (i + 1) % 50 == 0:
            print(f"  processed {i+1}/{len(frames)}", flush=True)
    print(f"wrote {len(frames)} MFNet grid overlays to {OUT_DIR}")


if __name__ == "__main__":
    main()
