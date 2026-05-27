# Build per-frame 3-row x 4-col qualitative grids for the OpenRSS-on-CART evaluation.
#
# Sister script to god_grid_overlays.py / baseprod_grid_overlays.py. Same modality-ablation
# layout: row 1 = full RGB+T, row 2 = RGB-only with thermal zeroed, row 3 = thermal-only with
# RGB zeroed. Pulls cached predictions from result/Pred/tovs/get_palette_GOD/ and reverse-LUTs
# them back to class ids before repainting with the CART palette so GT and prediction share a
# colormap.
#
# Default: full CART set (2282 frames) -> result/Pred/overlays_CART_grid/
# --handheld: subset (493 frames; big_bear_ONR + caltech-coregistered-nature-dataset_ONR)
#             -> result/Pred/overlays_HANDHELD_CART_grid/

import argparse
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.CART_dataset import (  # noqa: E402
    CART_NUM_CLASSES, _CART_LABEL_MAP, HANDHELD_CART_PREFIXES,
)
from util.util import get_palette_GOD  # noqa: E402


DATA_ROOT = "/home/ubuntu/mnt/cart/labeled_rgbt_pairs"
COLOR_DIR = os.path.join(DATA_ROOT, "color")
THERM_DIR = os.path.join(DATA_ROOT, "thermal8")
MASK_DIR = os.path.join(DATA_ROOT, "annotations")
PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_GOD")

INPUT_H, INPUT_W = 480, 640
LABEL_BAR_H = 22

# Unified ignore-class convention: CART now has 11 classes with "unknown" at contig 0 (absorbs
# raw 0/Unknown and raw 1/Background). Raw 2..11 (the 10 foreground classes) shift to contig
# 1..10. 256-entry LUT so both GT and predictions can be painted with fancy indexing — idx 0 is
# black (unknown), idx 1..10 are the AnyThermal CART palette colors, anything >=11 stays black.
_CART_PALETTE_FG = np.array([
    [0,   0,   0],     # 0  unknown (Unknown + Background)
    [242, 216, 196],   # 1  bare ground
    [89,  70,  54],    # 2  boulders / rocky terrain
    [166, 166, 166],   # 3  human-made structures
    [82,  89,  90],    # 4  road
    [155, 230, 0],     # 5  shrubs
    [0,   138, 53],    # 6  trees
    [0,   216, 245],   # 7  sky
    [13,  127, 252],   # 8  water
    [255, 249, 0],     # 9  vehicles
    [254, 0,   170],   # 10 person
], dtype=np.uint8)
_CART_PALETTE = np.zeros((256, 3), dtype=np.uint8)
_CART_PALETTE[:len(_CART_PALETTE_FG)] = _CART_PALETTE_FG

_GOD_PALETTE = get_palette_GOD().astype(np.uint8)
_GOD_TO_ID = {tuple(int(c) for c in _GOD_PALETTE[i]): i for i in range(CART_NUM_CLASSES)}


def _load_rgb(name):
    p = os.path.join(COLOR_DIR, f"{name}.jpg")
    img = Image.open(p).convert("RGB").resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _load_thermal_grayscale(name):
    # thermal8 is JPG with R=G=B replicated; take channel 0 and resize bilinear. Same protocol the
    # dataset uses to feed the 4th input channel.
    th_name = name.replace("_eo-", "_thermal-")
    p = os.path.join(THERM_DIR, f"{th_name}.jpg")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[..., 0]
    pil = Image.fromarray(raw).resize((INPUT_W, INPUT_H), resample=Image.BILINEAR)
    gray = np.asarray(pil, dtype=np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _load_gt(name):
    # Raw mask values 0..11; remap via CART LUT then colorize with CART palette.
    msk_name = name.replace("_eo-", "_mask-")
    p = os.path.join(MASK_DIR, f"{msk_name}.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[..., 0]
    raw_resized = np.asarray(
        Image.fromarray(raw).resize((INPUT_W, INPUT_H), resample=Image.NEAREST)
    )
    remapped = _CART_LABEL_MAP[raw_resized]
    return _CART_PALETTE[remapped]


def _load_pred_repainted(prefix, name):
    p = os.path.join(PRED_DIR, f"{prefix}{name}.png")
    rgb = np.asarray(Image.open(p).convert("RGB"))
    ids = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for color, cid in _GOD_TO_ID.items():
        mask = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
        ids[mask] = cid
    return _CART_PALETTE[ids]


# Pred-prefix triples for each run group. Keys match the --variant flag.
_PRED_PREFIXES = {
    "cart_unknown": (
        "Pred_openrss_cart_unknown_",
        "Pred_openrss_cart_unknown_rgbonly_",
        "Pred_openrss_cart_unknown_thermalonly_",
    ),
    "handheld_cart_unknown": (
        "Pred_openrss_handheld_cart_unknown_",
        "Pred_openrss_handheld_cart_unknown_rgbonly_",
        "Pred_openrss_handheld_cart_unknown_thermalonly_",
    ),
}


def _captioned(panel_rgb, title):
    bar = Image.new("RGB", (INPUT_W, LABEL_BAR_H), color=(0, 0, 0))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, 3), title, fill=(255, 255, 255), font=font)
    return np.vstack([np.asarray(bar, dtype=np.uint8), panel_rgb])


def _process_frame(name, full_prefix, rgb_prefix, th_prefix, out_dir):
    rgb = _load_rgb(name)
    therm = _load_thermal_grayscale(name)
    gt = _load_gt(name)
    black = np.zeros_like(rgb)

    pred_full = _load_pred_repainted(full_prefix, name)
    pred_rgb_only = _load_pred_repainted(rgb_prefix, name)
    pred_th_only = _load_pred_repainted(th_prefix, name)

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
    Image.fromarray(grid).save(os.path.join(out_dir, f"{name}.png"), optimize=True)


def _eligible_names():
    # Match the dataset's pairing rule: color basename (sans .jpg) must have both a thermal8 and
    # an annotation mask sibling. Mirrors CART_dataset.__init__.
    color = {f[:-4] for f in os.listdir(COLOR_DIR) if f.endswith(".jpg")}
    therm = {f.replace("_thermal-", "_eo-")[:-4] for f in os.listdir(THERM_DIR) if f.endswith(".jpg")}
    masks = {f.replace("_mask-", "_eo-")[:-4] for f in os.listdir(MASK_DIR) if f.endswith(".png")}
    return sorted(color & therm & masks)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--handheld", action="store_true",
                   help="Render only the handheld subset (big_bear_ONR + "
                        "caltech-coregistered-nature-dataset_ONR; 493 frames) and read from "
                        "Pred_openrss_handheld_cart_unknown_* preds instead of the full-set preds.")
    args = p.parse_args()

    if args.handheld:
        out_dir = os.path.join(REPO_ROOT, "result", "Pred", "overlays_HANDHELD_CART_grid")
        prefixes = _PRED_PREFIXES["handheld_cart_unknown"]
        label = "Handheld CART"
    else:
        out_dir = os.path.join(REPO_ROOT, "result", "Pred", "overlays_CART_grid")
        prefixes = _PRED_PREFIXES["cart_unknown"]
        label = "CART"

    os.makedirs(out_dir, exist_ok=True)
    names = _eligible_names()
    if args.handheld:
        names = [n for n in names if any(n.startswith(p) for p in HANDHELD_CART_PREFIXES)]
    print(f"processing {len(names)} {label} frames -> {out_dir}")
    for i, name in enumerate(names):
        _process_frame(name, *prefixes, out_dir)
        if (i + 1) % 200 == 0:
            print(f"  processed {i+1}/{len(names)}", flush=True)
    print(f"wrote {len(names)} grid overlays to {out_dir}")


if __name__ == "__main__":
    main()
