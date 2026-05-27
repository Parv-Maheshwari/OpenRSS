# Build per-frame 3-row x 4-col qualitative grids for the OpenRSS-on-BASEPROD evaluation.
#
# Layout (per frame, top->bottom rows, left->right columns):
#   row 1: RGB         | thermal        | GT (palette-colored)  | prediction (full RGB+T)
#   row 2: RGB         | thermal mask   | GT                    | prediction (RGB-only)
#   row 3: RGB mask    | thermal        | GT                    | prediction (thermal-only)
#
# Sister script to god_grid_overlays.py. Same modality-ablation visualization pattern. The "mask"
# cells show literally what the model received as the absent modality during the ablation runs --
# a black (all-zero) image. So rows 2/3 are the *actual inputs* the model saw plus its prediction.
#
# Source predictions (saved by visualize() with data_name=get_palette_GOD; reverse-LUT'd here
# back to class ids and repainted with the BASEPROD palette so GT and pred share a colormap):
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod_<ts>.png
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod_rgbonly_<ts>.png
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod_thermalonly_<ts>.png
#
# Output: result/Pred/overlays_BASEPROD_grid/<ts>.png

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.BASEPROD_dataset import (  # noqa: E402
    _load_thermal_csv, _thermal_to_uint8, BASEPROD_NUM_CLASSES,
)
from util.util import get_palette_GOD  # noqa: E402


DATA_ROOT = "/home/ubuntu/mnt/baseprod/BASEPROD"
RGB_DIR = os.path.join(DATA_ROOT, "FRAMED", "COLOR_IMGS")
MASK_DIR = os.path.join(DATA_ROOT, "FRAMED", "MASK_RAWS")
THERM_DIR = os.path.join(DATA_ROOT, "COMMON_THERMAL_IMGS")
PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_GOD")
OUT_DIR = os.path.join(REPO_ROOT, "result", "Pred", "overlays_BASEPROD_grid")

INPUT_H, INPUT_W = 480, 640
LABEL_BAR_H = 22

FULL_PRED_PREFIX = "Pred_openrss_baseprod_unknown_"
RGB_PRED_PREFIX = "Pred_openrss_baseprod_unknown_rgbonly_"
TH_PRED_PREFIX = "Pred_openrss_baseprod_unknown_thermalonly_"

# Val-split variants — same scripts produce both full-set and val-split overlays; the
# --val flag swaps the pred prefixes to the val run outputs and writes to a separate dir.
VAL_FULL_PRED_PREFIX = "Pred_openrss_baseprod_unknown_val_"
VAL_RGB_PRED_PREFIX = "Pred_openrss_baseprod_unknown_val_rgbonly_"
VAL_TH_PRED_PREFIX = "Pred_openrss_baseprod_unknown_val_thermalonly_"
VAL_SPLIT_PATH = "/home/ubuntu/code/baseprod_splits/val.txt"

# BASEPROD's own palette — mirrors classes/BASEPROD in the OmniUnet repo. Includes Void at index 0
# so it's drop-in compatible with the raw mask IDs (no remap needed). Predictions on disk were
# saved with the GOD palette by visualize(); we reverse-LUT them via _GOD_TO_ID below and then
# repaint with this palette so GT and predictions share a colormap.
_BASEPROD_PALETTE = np.array([
    [0,   0,   0],     # 0  Void
    [234, 182, 118],   # 1  Compact
    [91,  159, 74],    # 2  Grass
    [139, 128, 0],     # 3  Bedrock
    [192, 64,  0],     # 4  Sandy
    [115, 147, 179],   # 5  Pebble
    [229, 228, 226],   # 6  Rock
    [116, 216, 16],    # 7  Vegetation
], dtype=np.uint8)

# Reverse-LUT: GOD palette colors -> raw class ids 0..N-1. The OpenRSS visualize() function paints
# every prediction with whatever palette its caller chose; BASEPROD scripts pass data_name=
# "get_palette_GOD" (no BASEPROD palette was shipped upstream), so saved PNGs use the first
# BASEPROD_NUM_CLASSES rows of the GOD palette. We round-trip by matching exact RGB tuples.
_GOD_PALETTE = get_palette_GOD().astype(np.uint8)
_GOD_TO_ID = {tuple(int(c) for c in _GOD_PALETTE[i]): i for i in range(BASEPROD_NUM_CLASSES)}


def _load_rgb(ts):
    p = os.path.join(RGB_DIR, f"{ts}.png")
    img = Image.open(p).convert("RGB").resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _load_thermal_grayscale(ts):
    # CSV -> clamp + per-frame min-max -> uint8 -> bilinear resize. Same pipeline the dataset uses
    # for the 4th input channel, so what we render here is byte-for-byte what the model received.
    csv = os.path.join(THERM_DIR, f"{ts}t.csv")
    th_c = _load_thermal_csv(csv)
    th_u8 = _thermal_to_uint8(th_c)
    pil = Image.fromarray(th_u8).resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    gray = np.asarray(pil, dtype=np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _load_gt(ts):
    # Raw mask ids are already contiguous 0..7 (Void at 0). Colorize with BASEPROD palette.
    p = os.path.join(MASK_DIR, f"{ts}_mask.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    raw_resized = np.asarray(
        Image.fromarray(raw).resize((INPUT_W, INPUT_H), resample=Image.NEAREST)
    )
    return _BASEPROD_PALETTE[raw_resized]


def _load_pred_repainted(prefix, ts):
    # Saved as GOD-palette RGB; recover class ids by matching each pixel against the first N
    # palette rows, then repaint with the BASEPROD palette. Slower than a direct id-load but
    # avoids re-running the model just to fix a colormap.
    p = os.path.join(PRED_DIR, f"{prefix}{ts}.png")
    rgb = np.asarray(Image.open(p).convert("RGB"))
    ids = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for color, cid in _GOD_TO_ID.items():
        mask = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
        ids[mask] = cid
    return _BASEPROD_PALETTE[ids]


def _captioned(panel_rgb, title):
    bar = Image.new("RGB", (INPUT_W, LABEL_BAR_H), color=(0, 0, 0))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, 3), title, fill=(255, 255, 255), font=font)
    return np.vstack([np.asarray(bar, dtype=np.uint8), panel_rgb])


def _process_frame(ts, prefixes, out_dir):
    rgb = _load_rgb(ts)
    therm = _load_thermal_grayscale(ts)
    gt = _load_gt(ts)
    black = np.zeros_like(rgb)

    pred_full = _load_pred_repainted(prefixes[0], ts)
    pred_rgb_only = _load_pred_repainted(prefixes[1], ts)
    pred_th_only = _load_pred_repainted(prefixes[2], ts)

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
    Image.fromarray(grid).save(os.path.join(out_dir, f"{ts}.png"), optimize=True)


def _eligible_timestamps():
    # Match the dataset's own pairing rule: timestamp must exist in BOTH the FRAMED RGB dir and
    # the CSV thermal dir. Mirrors BASEPROD_dataset.__init__ so the viz frame set matches the
    # eval frame set 1:1.
    rgb_ts = {f[:-4] for f in os.listdir(RGB_DIR) if f.endswith(".png")}
    th_ts = {f[:-5] for f in os.listdir(THERM_DIR) if f.endswith("t.csv")}
    return sorted(rgb_ts & th_ts)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", action="store_true",
                   help="Render only the 190-frame OmniUnet RGBDT val split; reads val "
                        "pred prefixes (Pred_openrss_baseprod_unknown_val_*) and writes to "
                        "result/Pred/overlays_BASEPROD_VAL_grid/.")
    args = p.parse_args()

    if args.val:
        out_dir = os.path.join(REPO_ROOT, "result", "Pred", "overlays_BASEPROD_VAL_grid")
        prefixes = (VAL_FULL_PRED_PREFIX, VAL_RGB_PRED_PREFIX, VAL_TH_PRED_PREFIX)
        with open(VAL_SPLIT_PATH) as f:
            allowed = frozenset(line.strip() for line in f if line.strip())
        label = "BASEPROD val"
    else:
        out_dir = OUT_DIR
        prefixes = (FULL_PRED_PREFIX, RGB_PRED_PREFIX, TH_PRED_PREFIX)
        allowed = None
        label = "BASEPROD"

    os.makedirs(out_dir, exist_ok=True)
    timestamps = _eligible_timestamps()
    if allowed is not None:
        timestamps = [t for t in timestamps if t in allowed]
    print(f"processing {len(timestamps)} {label} frames -> {out_dir}")
    for i, ts in enumerate(timestamps):
        _process_frame(ts, prefixes, out_dir)
        if (i + 1) % 100 == 0:
            print(f"  processed {i+1}/{len(timestamps)}", flush=True)
    print(f"wrote {len(timestamps)} grid overlays to {out_dir}")


if __name__ == "__main__":
    main()
