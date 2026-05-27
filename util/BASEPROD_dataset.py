# BASEPROD (Bardenas) dataset adapter for OpenRSS.
#
# BASEPROD is the planetary-rover terrain dataset published with OmniUnet (DOI 10.5281/zenodo.15496883).
# Mirror: s3://parv-fairi/datasets/baseprod/, auto-mounted at /home/ubuntu/mnt/baseprod/.
# This adapter follows the same conventions RADSeg uses (see RADSeg/BASEPROD.md) so the OpenRSS
# numbers are directly comparable to RADSeg's published results on the same 950-frame eval set.
#
# On-disk layout under the BASEPROD mount root:
#   BASEPROD/FRAMED/COLOR_IMGS/<ts>.png            RGB at 1280x720 uint8
#   BASEPROD/FRAMED/MASK_RAWS/<ts>_mask.png        GT semantic IDs (0..7) uint8 at 1280x720
#   BASEPROD/COMMON_THERMAL_IMGS/<ts>t.csv         thermal in °C at 720x1280 float64
#
# Thermal processing matches OmniUnet's `ThermalNorm` and RADSeg's `LoadBaseprodThermalCsv`:
# clamp to [0.01, 50] °C, per-frame min-max normalize to [0, 1], scale to [0, 255] uint8. The
# absolute-temperature signal is lost (per-frame normalization is required to fit uint8) — this is
# the same limitation RADSeg identified and the same protocol OmniUnet trains with.
#
# Class ontology (8 classes including Void). IDs are already contiguous (0..7) so the base
# class's default `_remap_label` (cast to int64) is all we need.

import csv
import os
import numpy as np
from PIL import Image

from .openrss_rgbt_dataset import OpenRSSRGBTDataset


# Contiguous id -> class name. Colors come from util.util.get_palette_GOD()
# (palette is reused; BASEPROD id N does NOT correspond to GOD id N's class — only
# to GOD's color at index N. See get_palette_GOD() for the color at each index.)
BASEPROD_CLASS_NAMES = [
    "unknown",     # 0
    "Compact",     # 1
    "Grass",       # 2
    "Bedrock",     # 3
    "Sandy",       # 4
    "Pebble",      # 5
    "Rock",        # 6
    "Vegetation",  # 7
]
BASEPROD_NUM_CLASSES = len(BASEPROD_CLASS_NAMES)  # 8 including unknown (was 'Void' upstream)

# OmniUnet's ThermalNorm constants — keep these in sync with utils/data_loading.py upstream.
# (The ThermalNorm class default kwarg is 0.01, but the module-level constant — what is
# actually passed at instantiation — is 0.0, so we mirror 0.0 here.)
CLAMP_MIN_THERMAL = 0.0
CLAMP_MAX_THERMAL = 50.0


def _load_thermal_csv(path: str) -> np.ndarray:
    # Read a BASEPROD thermal CSV (Celsius, float64) into a (H, W) numpy array. The files are
    # comma-separated with a trailing comma on each row; use csv reader to be robust to that.
    with open(path, "r") as f:
        reader = csv.reader(f)
        rows = []
        for row in reader:
            row = [c for c in row if c != ""]
            if not row:
                continue
            rows.append([float(c) for c in row])
    return np.asarray(rows, dtype=np.float64)


def _thermal_to_uint8(thermal_c: np.ndarray) -> np.ndarray:
    # Mirror OmniUnet/utils/data_loading.py:ThermalNorm: clamp -> per-frame min-max -> uint8.
    # The clamp range is the OmniUnet default; values outside it (typically sensor noise zeros
    # and over-range) are saturated rather than influencing the normalization endpoints.
    t = np.clip(thermal_c, CLAMP_MIN_THERMAL, CLAMP_MAX_THERMAL)
    lo, hi = t.min(), t.max()
    if hi - lo < 1e-6:
        return np.zeros_like(t, dtype=np.uint8)
    return ((t - lo) / (hi - lo) * 255.0).astype(np.uint8)


class BASEPROD_dataset(OpenRSSRGBTDataset):
    # BASEPROD-specific frame enumeration (split file or filesystem intersection) and per-frame
    # loader. Per-frame `__getitem__` body, mask_modality handling, thermal viz, and output
    # tuple shape live in OpenRSSRGBTDataset.
    def __init__(self, data_dir, split_dir=None, split="test", input_h=None, input_w=None,
                 transform=None, mask_modality="none"):
        # input_h/input_w default to None — the base class then uses each loaded
        # label's native shape as the scoring grid. BASEPROD's RGB PNG, mask PNG
        # and thermal CSV are all 720×1280, so None makes the per-frame resize
        # a true identity. BASEPROD_condensed_dataset inherits this constructor
        # verbatim. Pass explicit (input_h, input_w) only to score on a custom
        # grid.
        super().__init__(input_h=input_h, input_w=input_w, transform=transform,
                         mask_modality=mask_modality)
        # Allow data_dir to be either the mount root (.../baseprod) or the BASEPROD/ subdir.
        if os.path.isdir(os.path.join(data_dir, "BASEPROD", "FRAMED")):
            self.root = os.path.join(data_dir, "BASEPROD")
        elif os.path.isdir(os.path.join(data_dir, "FRAMED")):
            self.root = data_dir
        else:
            raise FileNotFoundError(f"Could not find BASEPROD/FRAMED under {data_dir}")
        self.img_dir = os.path.join(self.root, "FRAMED", "COLOR_IMGS")
        self.mask_dir = os.path.join(self.root, "FRAMED", "MASK_RAWS")
        self.thermal_dir = os.path.join(self.root, "COMMON_THERMAL_IMGS")

        self.split_dir = split_dir
        self.split = split

        # Build the list of timestamps. Prefer an explicit split file if provided; otherwise use
        # every frame in COLOR_IMGS that also has a thermal CSV and a mask.
        names = None
        if split_dir:
            split_path = os.path.join(split_dir, split + ".txt")
            if os.path.exists(split_path):
                with open(split_path, "r") as f:
                    names = [line.strip() for line in f if line.strip()]
        if names is None:
            color_ts = {os.path.splitext(f)[0] for f in os.listdir(self.img_dir) if f.endswith(".png")}
            thermal_ts = {f[:-len("t.csv")] for f in os.listdir(self.thermal_dir) if f.endswith("t.csv")}
            mask_ts = {f[:-len("_mask.png")] for f in os.listdir(self.mask_dir) if f.endswith("_mask.png")}
            names = sorted(color_ts & thermal_ts & mask_ts)
        self.names = names
        self.n_data = len(self.names)

    def _load_frame(self, ts):
        # `ts` is a BASEPROD timestamp string (no extension). Loads RGB PNG, thermal CSV (clamp +
        # per-frame norm -> uint8), and the raw mask PNG. Returns native resolutions; the base
        # class handles resizing.
        rgb = np.asarray(Image.open(os.path.join(self.img_dir, f"{ts}.png")).convert("RGB"))
        thermal_c = _load_thermal_csv(os.path.join(self.thermal_dir, f"{ts}t.csv"))
        thermal_u8 = _thermal_to_uint8(thermal_c)
        raw_mask = np.asarray(Image.open(os.path.join(self.mask_dir, f"{ts}_mask.png")))
        return rgb, thermal_u8, raw_mask, ts
