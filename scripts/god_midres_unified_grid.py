# Unified per-frame 2-row × 5-col qualitative grids for GOD midres (480×640)
# across the three OVSS systems compared in /home/ubuntu/code/baseline.md:
# RADSeg, OTAS, OpenRSS.
#
# Layout per frame (every panel at canonical 480×640):
#   row 1 — RGB modality, scored against pylon labels (resized to 480×640):
#     [RGB input | GT (pylon)       | RADSeg RGB | OTAS RGB | OpenRSS rgb_only]
#   row 2 — Thermal modality (R=G=B), scored against LWIR labels (resized 480×640):
#     [Thermal input | GT (LWIR)    | RADSeg thermal | OTAS thermal | OpenRSS thermal_only]
#   plus a bottom legend strip listing the 22 GOD classes with their shared
#   palette swatch.
#
# A SINGLE palette (OpenRSS's get_palette_GOD()) is applied to every prediction
# regardless of which system produced it, so colors are comparable across
# systems and across the two rows. Each system internally scored against
# class-IDs in [0..21]; the script reloads those class-IDs and re-paints with
# this shared palette:
#   * OpenRSS    — palette PNGs (palette inverted via exact RGB→id lookup table).
#   * RADSeg     — mmseg-saved L-mode PNGs at the dataset's original native
#                  shape (e.g. 1080×1440 for pylon, 512×640 for LWIR). NEAREST-
#                  resized to 480×640 here.
#   * OTAS       — uint8 grayscale class-ID PNGs at the inference grid (480×640).
#
# Parallelised with multiprocessing.Pool (default = CPU - 2 workers). Each
# frame produces a single PNG at result/Pred/overlays_GOD_midres_unified/
# <seq>_<idx>.png. The legend bar is computed once and broadcast to every frame
# (the colored swatches are tiny — caching it avoids re-rendering 1199 times).
#
# Run from OpenRSS repo root (no GPU needed):
#   .venv/bin/python scripts/god_midres_unified_grid.py

import os
import sys
import argparse
import multiprocessing as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.GOD_dataset import _REMAP_LUT, GOD_CLASS_NAMES  # noqa: E402
from util.util import get_palette_GOD  # noqa: E402  (used only to invert OpenRSS's saved palette PNGs back to class IDs)


# Canonical 22-color GOD palette shared across the three systems' overlays.
# Mirrors RADSeg's `GREAT_OUTDOORS_UNKNOWN_PALETTE` (=[0,0,0] + GREAT_OUTDOORS_PALETTE
# from RADSeg/evaluation/2d/custom_datasets.py) and OTAS's `GOD_PALETTE` from
# OTAS/own_eval/own_GOD.py — same colors per class so RADSeg-native viz, OTAS
# overlays, and this unified grid all paint each class identically.
CANONICAL_PALETTE = np.array([
    [0, 0, 0],          # 0  unknown
    [101, 67, 33],      # 1  dirt
    [0, 128, 0],        # 2  grass
    [0, 255, 0],        # 3  trees
    [0, 128, 128],      # 4  pole
    [0, 128, 255],      # 5  water
    [0, 0, 255],        # 6  sky
    [255, 255, 0],      # 7  vehicle
    [255, 0, 128],      # 8  object
    [64, 64, 64],       # 9  asphalt
    [255, 0, 0],        # 10 building
    [128, 0, 0],        # 11 log
    [192, 128, 255],    # 12 person
    [102, 0, 204],      # 13 fence
    [255, 192, 203],    # 14 bush
    [192, 192, 192],    # 15 concrete
    [51, 153, 255],     # 16 barrier
    [128, 255, 255],    # 17 puddle
    [128, 64, 0],       # 18 mud
    [128, 0, 128],      # 19 rubble
    [153, 0, 255],      # 20 mulch
    [128, 128, 128],    # 21 gravel
], dtype=np.uint8)
assert CANONICAL_PALETTE.shape == (len(GOD_CLASS_NAMES), 3)


# ----- paths -----
DATA_DIR = "/home/ubuntu/mnt/great-outdoors-dataset"
SPLIT_TXT = os.path.join(REPO_ROOT, "datasets", "god", "test.txt")

# Pred sources (must match the midres run output dirs across the three repos).
OPENRSS_PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_GOD")
OPENRSS_RGB_PREFIX = "Pred_openrss_god_rgbonly_midres_"
OPENRSS_TH_PREFIX = "Pred_openrss_god_thermalonly_midres_"

OTAS_RGB_DIR = "/home/ubuntu/code/OTAS/result/Pred/GOD_midres/GOD_rgb/preds"
OTAS_TH_DIR = "/home/ubuntu/code/OTAS/result/Pred/GOD_midres/GOD_thermal/preds"

RADSEG_RGB_DIR = "/home/ubuntu/code/RADSeg/work_logs/great_outdoors/rgb_midres_unknown/preds"
RADSEG_TH_DIR = "/home/ubuntu/code/RADSeg/work_logs/great_outdoors/thermal_midres_unknown/preds"

OUT_DIR = os.path.join(REPO_ROOT, "result", "Pred", "overlays_GOD_midres_unified")

# ----- canvas geometry -----
PANEL_H, PANEL_W = 480, 640
LABEL_BAR_H = 28
COLS = 5
ROWS = 2

# Legend: 4 columns × 6 rows = 24 cells, enough for the 22 GOD classes.
LEGEND_ROWS, LEGEND_COLS = 6, 4
LEGEND_ROW_H = 26
LEGEND_BAR_H = LEGEND_ROW_H * LEGEND_ROWS + 12   # +12 for top/bottom padding


# PALETTE = the canonical (shared) palette used for displaying every class ID.
# _OPENRSS_PALETTE is the (different) palette OpenRSS's `visualize()` baked into
# its saved overlay PNGs — used ONLY for the inverse lookup that recovers raw
# class IDs from those PNGs. Once we have class IDs back, we paint them with
# the canonical palette so every system's row matches RADSeg's native colors.
PALETTE = CANONICAL_PALETTE
_OPENRSS_PALETTE = get_palette_GOD().astype(np.uint8)  # for inverse lookup only
CANVAS_W = COLS * PANEL_W                       # 3200
CANVAS_H = ROWS * (LABEL_BAR_H + PANEL_H) + LEGEND_BAR_H


def _font(size=18):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


# ----- OpenRSS palette inverse: RGB color → class id -----
# OpenRSS's util.visualize() bakes get_palette_GOD()'s 22 unique RGB triples
# into its saved overlay PNG. We build an O(1) inverse lookup keyed by packed
# 24-bit color so we can recover class IDs from those PNGs — and then re-paint
# them with CANONICAL_PALETTE so OpenRSS rows share colors with RADSeg + OTAS.
def _build_inverse_palette():
    pal = _OPENRSS_PALETTE
    keys = (pal[:, 0].astype(np.int64) << 16
            | pal[:, 1].astype(np.int64) << 8
            | pal[:, 2].astype(np.int64))
    if len(np.unique(keys)) != len(keys):
        raise RuntimeError("get_palette_GOD() has duplicate colors — inverse lookup not unique.")
    out = np.full(1 << 24, 255, dtype=np.uint8)   # 16M entries, ~16 MB
    for cid, k in enumerate(keys):
        out[k] = cid
    return out


_INV_PALETTE = _build_inverse_palette()


def _openrss_pred_to_ids(rgb_arr):
    # rgb_arr: (H, W, 3) uint8 → (H, W) uint8 in [0..21]. Any color not in the
    # palette becomes 255 (treated as ignore downstream).
    keys = (rgb_arr[..., 0].astype(np.int64) << 16
            | rgb_arr[..., 1].astype(np.int64) << 8
            | rgb_arr[..., 2].astype(np.int64))
    return _INV_PALETTE[keys].astype(np.uint8)


# ----- canonical loaders (everything ends at 480×640 uint8) -----
def _resize_nearest_ids(ids):
    # NEAREST resize a (H, W) uint8 class-ID array to (PANEL_H, PANEL_W).
    if ids.shape == (PANEL_H, PANEL_W):
        return ids
    return np.asarray(Image.fromarray(ids).resize((PANEL_W, PANEL_H), Image.NEAREST))


def _resize_bilinear_rgb(rgb):
    # BILINEAR resize a (H, W, 3) uint8 RGB array to (PANEL_H, PANEL_W).
    if rgb.shape[:2] == (PANEL_H, PANEL_W):
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((PANEL_W, PANEL_H), Image.BILINEAR))


def _load_rgb_panel(seq, idx):
    p = os.path.join(DATA_DIR, "pylon_camera_node", seq, f"{idx}.png")
    return _resize_bilinear_rgb(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))


def _load_thermal_panel(seq, idx):
    p = os.path.join(DATA_DIR, "lwir_camera_node", seq, f"{idx}.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    rgb3 = np.stack([raw, raw, raw], axis=-1).astype(np.uint8)
    return _resize_bilinear_rgb(rgb3)


def _load_gt_panel(label_dir, seq, idx):
    p = os.path.join(DATA_DIR, label_dir, seq, f"{idx}.png")
    if not os.path.exists(p):
        return None
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    contig = _REMAP_LUT[raw]
    return _resize_nearest_ids(contig)


def _load_openrss_pred(prefix, seq, idx):
    p = os.path.join(OPENRSS_PRED_DIR, f"{prefix}{seq}_{idx}.png")
    if not os.path.exists(p):
        return None
    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    ids = _openrss_pred_to_ids(rgb)
    return _resize_nearest_ids(ids)


def _load_otas_pred(otas_dir, seq, idx):
    p = os.path.join(otas_dir, f"{seq}_{idx}.png")
    if not os.path.exists(p):
        return None
    ids = np.asarray(Image.open(p), dtype=np.uint8)
    return _resize_nearest_ids(ids)


def _load_radseg_pred(radseg_dir, idx):
    # RADSeg names preds by idx-only since the test set has one sequence; if
    # that changes the BaseSegDataset enumeration will collide, but for now the
    # 1199-frame GOD test split has a single sequence so this is unambiguous.
    p = os.path.join(radseg_dir, f"{idx}.png")
    if not os.path.exists(p):
        return None
    ids = np.asarray(Image.open(p), dtype=np.uint8)
    return _resize_nearest_ids(ids)


def _ids_to_rgb(ids):
    # Map (H, W) uint8 class IDs in [0..21] (or 255 for unknown-palette) to
    # (H, W, 3) uint8 RGB via the shared palette. Out-of-range IDs go black.
    safe = np.where(ids < len(PALETTE), ids, 0)
    out = PALETTE[safe]
    out[ids >= len(PALETTE)] = 0
    return out


def _captioned(panel_rgb, title):
    # Add a LABEL_BAR_H-tall black caption bar above the panel. Panel must
    # already be (PANEL_H, PANEL_W, 3) uint8.
    bar = Image.new("RGB", (PANEL_W, LABEL_BAR_H), color=(0, 0, 0))
    draw = ImageDraw.Draw(bar)
    draw.text((10, 4), title, fill=(255, 255, 255), font=_font(18))
    return np.vstack([np.asarray(bar, dtype=np.uint8), panel_rgb])


def _build_legend_bar():
    # Cached static legend bar shown at the bottom of every frame. Class names
    # come from GOD_CLASS_NAMES (index-aligned with PALETTE).
    bar = Image.new("RGB", (CANVAS_W, LEGEND_BAR_H), color=(20, 20, 20))
    draw = ImageDraw.Draw(bar)
    font = _font(15)
    cell_w = CANVAS_W // LEGEND_COLS
    swatch_size = 18
    for cid, name in enumerate(GOD_CLASS_NAMES):
        col = cid // LEGEND_ROWS
        row = cid % LEGEND_ROWS
        x0 = col * cell_w + 8
        y0 = 6 + row * LEGEND_ROW_H
        color = tuple(int(c) for c in PALETTE[cid])
        draw.rectangle([x0, y0, x0 + swatch_size, y0 + swatch_size], fill=color, outline=(80, 80, 80))
        draw.text((x0 + swatch_size + 6, y0 + 2), f"{cid:02d} {name}", fill=(230, 230, 230), font=font)
    return np.asarray(bar, dtype=np.uint8)


_LEGEND_BAR = _build_legend_bar()


def _black_panel():
    return np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)


def _process_frame(args):
    seq, idx, _ = args
    try:
        # Inputs (BILINEAR resize to 480×640).
        rgb_panel = _load_rgb_panel(seq, idx)
        th_panel = _load_thermal_panel(seq, idx)

        # GT — different label camera per modality.
        gt_pylon_ids = _load_gt_panel("pylon_camera_node_label_id", seq, idx)
        gt_lwir_ids = _load_gt_panel("lwir_camera_node_label_id", seq, idx)
        gt_pylon_rgb = _ids_to_rgb(gt_pylon_ids) if gt_pylon_ids is not None else _black_panel()
        gt_lwir_rgb = _ids_to_rgb(gt_lwir_ids) if gt_lwir_ids is not None else _black_panel()

        # Predictions (NEAREST-resize to 480×640).
        radseg_rgb = _load_radseg_pred(RADSEG_RGB_DIR, idx)
        radseg_th = _load_radseg_pred(RADSEG_TH_DIR, idx)
        otas_rgb = _load_otas_pred(OTAS_RGB_DIR, seq, idx)
        otas_th = _load_otas_pred(OTAS_TH_DIR, seq, idx)
        openrss_rgb = _load_openrss_pred(OPENRSS_RGB_PREFIX, seq, idx)
        openrss_th = _load_openrss_pred(OPENRSS_TH_PREFIX, seq, idx)

        def paint(ids):
            return _ids_to_rgb(ids) if ids is not None else _black_panel()

        row1 = [
            _captioned(rgb_panel,           "RGB input (480×640)"),
            _captioned(gt_pylon_rgb,        "GT (pylon, 480×640)"),
            _captioned(paint(radseg_rgb),   "RADSeg — RGB"),
            _captioned(paint(otas_rgb),     "OTAS — RGB"),
            _captioned(paint(openrss_rgb),  "OpenRSS — rgb_only"),
        ]
        row2 = [
            _captioned(th_panel,            "Thermal input (R=G=B, 480×640)"),
            _captioned(gt_lwir_rgb,         "GT (LWIR, 480×640)"),
            _captioned(paint(radseg_th),    "RADSeg — Thermal"),
            _captioned(paint(otas_th),      "OTAS — Thermal"),
            _captioned(paint(openrss_th),   "OpenRSS — thermal_only"),
        ]
        grid = np.vstack([
            np.hstack(row1),
            np.hstack(row2),
            _LEGEND_BAR,
        ])
        Image.fromarray(grid).save(
            os.path.join(OUT_DIR, f"{seq}_{idx}.png"),
            optimize=False, compress_level=1,
        )
        return seq + "/" + idx, None
    except Exception as exc:
        return seq + "/" + idx, f"{type(exc).__name__}: {exc}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2),
                   help="Pool size for parallel frame rendering. Default = CPU - 2.")
    p.add_argument("--progress-interval", type=int, default=50)
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SPLIT_TXT) as f:
        frames = [line.strip().split("/", 1) for line in f if line.strip()]
    jobs = [(seq, idx, i) for i, (seq, idx) in enumerate(frames)]
    n_frames = len(jobs)
    print(f"rendering {n_frames} unified midres GOD overlays with {args.workers} workers → {OUT_DIR}",
          flush=True)

    failures = []
    completed = 0
    with mp.Pool(processes=args.workers) as pool:
        for key, err in pool.imap_unordered(_process_frame, jobs, chunksize=4):
            completed += 1
            if err:
                failures.append((key, err))
            if completed % args.progress_interval == 0 or completed == n_frames:
                print(f"  processed {completed}/{n_frames}"
                      f"{f' ({len(failures)} failed)' if failures else ''}", flush=True)

    if failures:
        print(f"\n{len(failures)} frames failed:")
        for key, err in failures[:20]:
            print(f"  [{key}] {err}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
    print(f"wrote {n_frames - len(failures)} / {n_frames} grid overlays to {OUT_DIR}")


if __name__ == "__main__":
    main()
