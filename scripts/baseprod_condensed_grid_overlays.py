# Build per-frame 3-row x 4-col qualitative grids for the OpenRSS-on-BASEPROD-condensed eval.
#
# Sister script to god_grid_overlays.py / baseprod_grid_overlays.py / cart_grid_overlays.py.
# Same modality-ablation layout: row 1 = full RGB+T, row 2 = RGB-only, row 3 = thermal-only.
# Predictions are loaded from result/Pred/tovs/get_palette_GOD/ (the BASEPROD condensed scripts
# write here too because they pass data_name=get_palette_GOD), reverse-LUT'd back to class ids,
# and repainted with the condensed BASEPROD palette so GT and prediction share a colormap.
#
# Output: result/Pred/overlays_BASEPROD_condensed_grid/<ts>.png

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.BASEPROD_dataset import _load_thermal_csv, _thermal_to_uint8  # noqa: E402
from util.BASEPROD_condensed_dataset import (  # noqa: E402
    BASEPROD_CONDENSED_NUM_CLASSES, _CONDENSED_LUT,
)
from util.util import get_palette_GOD  # noqa: E402


DATA_ROOT = "/home/ubuntu/mnt/baseprod/BASEPROD"
RGB_DIR = os.path.join(DATA_ROOT, "FRAMED", "COLOR_IMGS")
MASK_DIR = os.path.join(DATA_ROOT, "FRAMED", "MASK_RAWS")
THERM_DIR = os.path.join(DATA_ROOT, "COMMON_THERMAL_IMGS")
PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_GOD")
OUT_DIR = os.path.join(REPO_ROOT, "result", "Pred", "overlays_BASEPROD_condensed_grid")

INPUT_H, INPUT_W = 480, 640
LABEL_BAR_H = 22

FULL_PRED_PREFIX = "Pred_openrss_baseprod_condensed_unknown_"
RGB_PRED_PREFIX = "Pred_openrss_baseprod_condensed_unknown_rgb_"
TH_PRED_PREFIX = "Pred_openrss_baseprod_condensed_unknown_therm_"

# Val-split variants — same scripts produce both full-set and val-split overlays; the
# --val flag swaps the pred prefixes and the output dir.
VAL_FULL_PRED_PREFIX = "Pred_openrss_baseprod_cond_unknown_val_"
VAL_RGB_PRED_PREFIX = "Pred_openrss_baseprod_cond_unknown_val_rgb_"
VAL_TH_PRED_PREFIX = "Pred_openrss_baseprod_cond_unknown_val_therm_"
VAL_SPLIT_PATH = "/home/ubuntu/code/baseprod_splits/val.txt"

# Condensed-BASEPROD palette in [Void, Ground, Grass, Rock, Vegetation] order. Ground gets a warm
# neutral (averaged across Compact/Bedrock/Sandy/Pebble) so it stands apart visually from Grass
# and Rock while still reading as "terrain-ish".
_COND_PALETTE = np.array([
    [0,   0,   0],     # 0 Void
    [160, 130, 90],    # 1 Ground (Compact + Bedrock + Sandy + Pebble)
    [91,  159, 74],    # 2 Grass
    [229, 228, 226],   # 3 Rock
    [116, 216, 16],    # 4 Vegetation
], dtype=np.uint8)

_GOD_PALETTE = get_palette_GOD().astype(np.uint8)
_GOD_TO_ID = {
    tuple(int(c) for c in _GOD_PALETTE[i]): i
    for i in range(BASEPROD_CONDENSED_NUM_CLASSES)
}


def _load_rgb(ts):
    p = os.path.join(RGB_DIR, f"{ts}.png")
    img = Image.open(p).convert("RGB").resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _load_thermal_grayscale(ts):
    th_c = _load_thermal_csv(os.path.join(THERM_DIR, f"{ts}t.csv"))
    th_u8 = _thermal_to_uint8(th_c)
    pil = Image.fromarray(th_u8).resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    gray = np.asarray(pil, dtype=np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _load_gt(ts):
    # Raw ids -> condensed ids via _CONDENSED_LUT, then colorize with the condensed palette.
    p = os.path.join(MASK_DIR, f"{ts}_mask.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    raw_resized = np.asarray(
        Image.fromarray(raw).resize((INPUT_W, INPUT_H), resample=Image.NEAREST)
    )
    cond = _CONDENSED_LUT[raw_resized].astype(np.uint8)
    return _COND_PALETTE[cond]


def _load_pred_repainted(prefix, ts):
    p = os.path.join(PRED_DIR, f"{prefix}{ts}.png")
    rgb = np.asarray(Image.open(p).convert("RGB"))
    ids = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for color, cid in _GOD_TO_ID.items():
        mask = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
        ids[mask] = cid
    return _COND_PALETTE[ids]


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
    rgb_ts = {f[:-4] for f in os.listdir(RGB_DIR) if f.endswith(".png")}
    th_ts = {f[:-5] for f in os.listdir(THERM_DIR) if f.endswith("t.csv")}
    return sorted(rgb_ts & th_ts)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", action="store_true",
                   help="Render only the 190-frame OmniUnet RGBDT val split; reads val "
                        "pred prefixes and writes to overlays_BASEPROD_condensed_VAL_grid/.")
    args = p.parse_args()
    if args.val:
        out_dir = os.path.join(REPO_ROOT, "result", "Pred", "overlays_BASEPROD_condensed_VAL_grid")
        prefixes = (VAL_FULL_PRED_PREFIX, VAL_RGB_PRED_PREFIX, VAL_TH_PRED_PREFIX)
        with open(VAL_SPLIT_PATH) as f:
            allowed = frozenset(line.strip() for line in f if line.strip())
        label = "BASEPROD condensed val"
    else:
        out_dir = OUT_DIR
        prefixes = (FULL_PRED_PREFIX, RGB_PRED_PREFIX, TH_PRED_PREFIX)
        allowed = None
        label = "BASEPROD condensed"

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
