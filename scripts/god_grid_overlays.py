# Build per-frame 3-row × 4-col qualitative grids for the OpenRSS-on-GOD evaluation.
#
# Layout (per frame, top→bottom rows, left→right columns):
#   row 1: RGB         | thermal        | GT (palette-colored)  | prediction (full RGB+T)
#   row 2: RGB         | thermal mask   | GT                    | prediction (RGB-only)
#   row 3: RGB mask    | thermal        | GT                    | prediction (thermal-only)
#
# The "mask" cells show literally what the model received as the absent modality during the
# ablation runs — a black (all-zero) image. So row 2 and row 3 are the *actual inputs* the model
# saw plus the prediction it produced from them, lined up against the ground truth in col 3.
#
# Source predictions (already on disk from prior eval runs):
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_god_<seq>_<idx>.png
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_god_rgbonly_<seq>_<idx>.png
#   result/Pred/tovs/get_palette_GOD/Pred_openrss_god_thermalonly_<seq>_<idx>.png
#
# Output: result/Pred/overlays_GOD_grid/<seq>_<idx>.png
#
# Run from repo root (no GPU needed):
#   .venv/bin/python scripts/god_grid_overlays.py

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from util.GOD_dataset import _REMAP_LUT  # noqa: E402
from util.util import get_palette_GOD  # noqa: E402


DATA_DIR = "/home/ubuntu/mnt/great-outdoors-dataset"
SPLIT_TXT = os.path.join(REPO_ROOT, "datasets", "god", "test.txt")
PRED_DIR = os.path.join(REPO_ROOT, "result", "Pred", "tovs", "get_palette_GOD")
OUT_DIR = os.path.join(REPO_ROOT, "result", "Pred", "overlays_GOD_grid")

# Canonical panel size = GOD pylon-native 1080x1440 (the highest available resolution
# in the dataset). Pylon-frame data (RGB, pylon GT, rgb_only pred) fills the panel at
# native res. LWIR-frame data (thermal grayscale, LWIR GT, full/thermal_only preds) is
# at 512x640 native — DO NOT upsample (that fabricates resolution and visually misleads
# the viewer about what the model actually saw). Instead, center the 512x640 content
# inside the 1080x1440 panel on a black background. The label bar tells the viewer
# which frame each panel comes from.
INPUT_H, INPUT_W = 1080, 1440
LABEL_BAR_H = 30  # bigger font + bigger panels


def _pad_to_canonical(arr):
    # Center-pad an HxWx3 uint8 array up to (INPUT_H, INPUT_W, 3) on a black background.
    # Used for LWIR-frame data (512x640) shown inside a 1080x1440 panel. No-op if the
    # input is already at canonical size.
    h, w = arr.shape[:2]
    if (h, w) == (INPUT_H, INPUT_W):
        return arr
    out = np.zeros((INPUT_H, INPUT_W, 3), dtype=np.uint8)
    top = (INPUT_H - h) // 2
    left = (INPUT_W - w) // 2
    out[top:top + h, left:left + w] = arr
    return out
# Per-modality prediction prefixes (post-2026-05-22 native-res rerun with -w to keep
# the three modality runs from clobbering each other in PRED_DIR). full + thermal_only
# preds are at LWIR-native 512x640; rgb_only preds are at pylon-native 1080x1440.
FULL_PRED_PREFIX = "Pred_openrss_god_full_"
RGB_PRED_PREFIX = "Pred_openrss_god_rgbonly_"
TH_PRED_PREFIX = "Pred_openrss_god_thermalonly_"

# Palette LUT for the GT panel. Keep precomputed so we can index it as palette[remapped].
_PALETTE = get_palette_GOD().astype(np.uint8)


def _load_rgb_pylon_native(seq, name):
    # Pylon RGB at native 1080x1440 — the actual model input for the rgb_only
    # forward (which scores against pylon-frame labels). Fills the canonical
    # panel exactly.
    p = os.path.join(DATA_DIR, "pylon_camera_node", seq, f"{name}.png")
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    return _pad_to_canonical(img)


def _load_rgb_lwir_frame(seq, name):
    # Pylon RGB DOWNSCALED to LWIR-frame 512x640 — the actual model input for
    # full RGB+T and thermal-only forwards (which use LWIR labels, so the dataset
    # adapter resizes the RGB down to match the label shape). Mirrors
    # OpenRSSRGBTDataset.__getitem__'s `Image.fromarray(rgb).resize((label_w,
    # label_h), BILINEAR)` exactly. Center-padded into the canonical 1080x1440
    # panel so the viewer sees the actual 512x640 resolution the model saw.
    p = os.path.join(DATA_DIR, "pylon_camera_node", seq, f"{name}.png")
    img = Image.open(p).convert("RGB").resize((640, 512), resample=Image.BILINEAR)
    return _pad_to_canonical(np.asarray(img, dtype=np.uint8))


def _load_thermal_grayscale(seq, name):
    # LWIR thermal native 512x640, R=G=B uint8 grayscale. Center-padded (NOT upsampled)
    # into the 1080x1440 canonical panel — the model sees this exact 512x640 image, and
    # showing it at native size + black padding preserves that fact visually.
    p = os.path.join(DATA_DIR, "lwir_camera_node", seq, f"{name}.png")
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    rgb3 = np.stack([raw, raw, raw], axis=-1).astype(np.uint8)
    return _pad_to_canonical(rgb3)


def _load_gt_lwir(seq, name):
    # LWIR-frame labels (512x640 native). Used for the full RGB+T and thermal-only rows
    # (those modalities are scored against LWIR labels). Native res, center-padded — no
    # NEAREST upsample (those labels were genuinely at 512x640 during scoring).
    p = os.path.join(DATA_DIR, "lwir_camera_node_label_id", seq, f"{name}.png")
    return _colorize(p)


def _load_gt_pylon(seq, name):
    # Pylon-frame labels (1080x1440 native — fills the canonical panel exactly).
    # Used for the rgb_only row only (which is scored against pylon labels after the
    # 2026-05-22 GOD label-camera fix). Returns None when the pylon label PNG is
    # missing for this frame (rare; rgb_only row then falls back to LWIR labels).
    p = os.path.join(DATA_DIR, "pylon_camera_node_label_id", seq, f"{name}.png")
    if not os.path.exists(p):
        return None
    return _colorize(p)


def _colorize(path):
    # Load a label PNG, remap to contiguous [0..21] ids, palette-colorize to RGB, and
    # center-pad to the canonical 1080x1440 panel (no resize — preserves the label
    # set's actual native resolution).
    raw = np.asarray(Image.open(path))
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    remapped = _REMAP_LUT[raw]                          # (H, W) uint8 in 0..21
    rgb = _PALETTE[remapped]                             # (H, W, 3) uint8
    return _pad_to_canonical(rgb)


def _load_pred(prefix, seq, name):
    # Predictions saved at the model's native scoring resolution: full + thermal_only at
    # 512x640 (LWIR-frame), rgb_only at 1080x1440 (pylon-frame). Center-padded (NOT
    # upsampled) into the canonical 1080x1440 panel so the viewer sees the actual
    # prediction resolution.
    p = os.path.join(PRED_DIR, f"{prefix}{seq}_{name}.png")
    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    return _pad_to_canonical(arr)


def _captioned(panel_rgb, title):
    bar = Image.new("RGB", (INPUT_W, LABEL_BAR_H), color=(0, 0, 0))
    draw = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 4), title, fill=(255, 255, 255), font=font)
    return np.vstack([np.asarray(bar, dtype=np.uint8), panel_rgb])


def _process_frame(seq, name):
    # Two RGB panels: rgb_at_lwir is the 512x640 image the model actually saw on
    # full RGB+T and thermal-only forwards (LWIR-frame label resolution); rgb_pylon
    # is the 1080x1440 native pylon image the model saw on the rgb_only forward.
    # Same source PNG, different per-modality resize.
    rgb_at_lwir = _load_rgb_lwir_frame(seq, name)
    rgb_pylon = _load_rgb_pylon_native(seq, name)
    therm = _load_thermal_grayscale(seq, name)
    gt_lwir = _load_gt_lwir(seq, name)
    gt_pylon = _load_gt_pylon(seq, name)
    black = np.zeros_like(rgb_at_lwir)

    pred_full = _load_pred(FULL_PRED_PREFIX, seq, name)
    pred_rgb_only = _load_pred(RGB_PRED_PREFIX, seq, name)
    pred_th_only = _load_pred(TH_PRED_PREFIX, seq, name)

    # row 2 (rgb_only) uses pylon labels by default; LWIR fallback if pylon labels
    # are missing for this frame (rare).
    if gt_pylon is None:
        gt_for_rgb_row = gt_lwir
        rgb_gt_caption = "GT (LWIR fallback)"
    else:
        gt_for_rgb_row = gt_pylon
        rgb_gt_caption = "GT (pylon)"

    row1 = [
        _captioned(rgb_at_lwir, "RGB (LWIR-frame 512x640)"),
        _captioned(therm,       "thermal (LWIR 512x640)"),
        _captioned(gt_lwir,     "GT (LWIR 512x640)"),
        _captioned(pred_full,   "pred: full RGB+T"),
    ]
    row2 = [
        _captioned(rgb_pylon,   "RGB (pylon 1080x1440)"),
        _captioned(black,       "thermal mask (zeroed)"),
        _captioned(gt_for_rgb_row, rgb_gt_caption),
        _captioned(pred_rgb_only, "pred: RGB-only"),
    ]
    row3 = [
        _captioned(black,       "RGB mask (zeroed)"),
        _captioned(therm,       "thermal (LWIR 512x640)"),
        _captioned(gt_lwir,     "GT (LWIR 512x640)"),
        _captioned(pred_th_only, "pred: thermal-only"),
    ]
    grid = np.vstack([np.hstack(row1), np.hstack(row2), np.hstack(row3)])
    # optimize=False trades disk for speed: PIL's optimize pass on a 5760x3330 RGB
    # PNG is the single hottest cost per frame (~2x speedup with it off). Files end
    # up ~10% larger but pipeline runs >2x faster.
    Image.fromarray(grid).save(os.path.join(OUT_DIR, f"{seq}_{name}.png"), optimize=False, compress_level=1)


def _worker(args):
    # Worker for multiprocessing.Pool — accepts a (seq, name) tuple, returns the
    # frame index used by the caller for progress reporting. Catches per-frame
    # exceptions so a single bad frame doesn't kill the pool.
    seq, name, idx = args
    try:
        _process_frame(seq, name)
        return idx, None
    except Exception as exc:
        return idx, f"{seq}/{name}: {type(exc).__name__}: {exc}"


def main():
    import argparse
    import multiprocessing as mp

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2),
                   help="Pool size for parallel frame rendering. Defaults to CPU - 2 "
                        "(leaves headroom for the OS and the parent process). Each worker "
                        "needs ~250 MB of RAM (the canonical 1080x1440x3 panels per frame).")
    p.add_argument("--progress-interval", type=int, default=50,
                   help="Print '  processed N/M' every this many completed frames.")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SPLIT_TXT) as f:
        frames = [line.strip().split("/", 1) for line in f if line.strip()]
    jobs = [(seq, name, i) for i, (seq, name) in enumerate(frames)]
    n_frames = len(jobs)
    print(f"rendering {n_frames} GOD overlays with {args.workers} workers → {OUT_DIR}", flush=True)

    failures = []
    completed = 0
    with mp.Pool(processes=args.workers) as pool:
        # imap_unordered: results stream back as workers finish them, in arbitrary
        # order — fine here since each worker writes its own PNG independently.
        for idx, err in pool.imap_unordered(_worker, jobs, chunksize=4):
            completed += 1
            if err:
                failures.append((idx, err))
            if completed % args.progress_interval == 0 or completed == n_frames:
                print(f"  processed {completed}/{n_frames}"
                      f"{f' ({len(failures)} failed)' if failures else ''}", flush=True)

    if failures:
        print(f"\n{len(failures)} frames failed:")
        for idx, err in failures[:20]:
            print(f"  [{idx}] {err}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
    print(f"wrote {n_frames - len(failures)} / {n_frames} grid overlays to {OUT_DIR}")


if __name__ == "__main__":
    main()
