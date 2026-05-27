# CART (Caltech Aerial RGB-Thermal) dataset adapter for OpenRSS.
#
# CART is a low-altitude drone-flight RGB+T segmentation dataset with 2282 spatially-aligned
# paired frames in `labeled_rgbt_pairs/`. Mounted on this host at
# /home/ubuntu/mnt/cart/labeled_rgbt_pairs/. Mirrors RADSeg's CART adapter
# (RADSeg/evaluation/2d/custom_datasets.py: CARTDataset) so that OpenRSS numbers are directly
# comparable to the RADSeg scoreboard row in /home/ubuntu/code/RADSeg/EVAL_RESULTS.md §CART.
#
# On-disk layout under the data_root:
#   color/<prefix>_eo-<frame>.jpg            RGB JPGs (960x600 native)
#   thermal8/<prefix>_thermal-<frame>.jpg    8-bit thermal JPG, R=G=B replicated
#   annotations/<prefix>_mask-<frame>.png    GT semantic IDs (raw 0..11)
#
# Pairing convention (RADSeg-compatible): RGB image stem is `_eo-`, mask stem is `_mask-`,
# thermal stem is `_thermal-`. Frame index suffix is shared across all three streams, so we
# pair by replacing the stem marker and the extension; mmseg's "shared-stem" default would
# not work here.
#
# Class ontology lifted from RADSeg's cls_cart.txt (which itself lifts from
# AnyThermal-fai/custom_datasets/cart/cart_dataset.py):
#
#   raw GT id    name                       contig id
#   ---------    ------------------------   ---------
#       0        unknown                    0  (unknown class — CLIP-prompted, not ignored)
#       1        background                 0  (also collapses to unknown for the unified ontology)
#       2        bare ground                1
#       3        boulders / rocky terrain   2
#       4        human-made structures      3
#       5        road                       4
#       6        shrubs                     5
#       7        trees                      6
#       8        sky                        7
#       9        water                      8
#      10        vehicles                   9
#      11        person                    10
#
# Class names are verbatim from the Caltech upstream README
# (github.com/aerorobotics/caltech-aerial-rgbt-dataset). RADSeg's cls_cart_unknown.txt and
# AnyThermal's cart_dataset.py use shortened renames ("rocky terrain", "developed structures");
# OpenRSS deviates from those to keep CLIP prompts faithful to the dataset's canonical labels.
#
# Out-of-ontology raw IDs (defensive; shouldn't occur) map to 255 — sklearn's
# `confusion_matrix(labels=list(range(11)))` drops those pixels automatically, so no extra
# masking layer is needed in the eval loop.

import os
import numpy as np
from PIL import Image

from .openrss_rgbt_dataset import OpenRSSRGBTDataset


# Contiguous id -> class name. Colors come from util.util.get_palette_GOD()
# (palette is reused; CART id N does NOT correspond to GOD id N's class — only
# to GOD's color at index N. See get_palette_GOD() for the color at each index.)
CART_CLASS_NAMES = [
    "unknown",                  # 0
    "bare ground",              # 1
    "boulders / rocky terrain", # 2
    "human-made structures",    # 3
    "road",                     # 4
    "shrubs",                   # 5
    "trees",                    # 6
    "sky",                      # 7
    "water",                    # 8
    "vehicles",                 # 9
    "person",                   # 10
]
CART_NUM_CLASSES = len(CART_CLASS_NAMES)  # 11 (unknown absorbs both raw 0/Unknown and raw 1/Background)


# Unified ignore-class convention: raw 0 (Unknown) AND raw 1 (Background) both collapse to
# contig 0 ("unknown" — a real CLIP-prompted class). Raw 2..11 (the 10 foreground classes)
# shift to contig 1..10. Out-of-ontology values stay at 255 (defensive; shouldn't occur).
_CART_LABEL_MAP = np.full(256, 255, dtype=np.uint8)
_CART_LABEL_MAP[0] = 0  # Unknown -> unknown
_CART_LABEL_MAP[1] = 0  # Background -> unknown
for _raw in range(2, 12):
    _CART_LABEL_MAP[_raw] = _raw - 1


class CART_dataset(OpenRSSRGBTDataset):
    # CART-specific frame enumeration (split file or filesystem walk with stem-swap pairing)
    # and per-frame loader. The shared per-frame pipeline (resize, mask_modality, transforms,
    # thermal viz, float cast, return tuple) lives in OpenRSSRGBTDataset.
    def __init__(self, data_dir, split_dir=None, split="test", input_h=None, input_w=None,
                 transform=None, mask_modality="none"):
        # input_h/input_w default to None — the base class then uses each loaded
        # label's native shape as the scoring grid. CART's RGB JPG, thermal8 JPG
        # and annotation PNG are all 600×960, so None makes the per-frame resize
        # a true identity. Pass explicit (input_h, input_w) only to score on a
        # custom grid.
        super().__init__(input_h=input_h, input_w=input_w, transform=transform,
                         mask_modality=mask_modality)
        # Accept either the labeled_rgbt_pairs root directly or the cart-mount root.
        if os.path.isdir(os.path.join(data_dir, "labeled_rgbt_pairs", "color")):
            self.root = os.path.join(data_dir, "labeled_rgbt_pairs")
        elif os.path.isdir(os.path.join(data_dir, "color")):
            self.root = data_dir
        else:
            raise FileNotFoundError(
                f"Could not find labeled_rgbt_pairs/color under {data_dir}"
            )
        self.color_dir = os.path.join(self.root, "color")
        self.thermal_dir = os.path.join(self.root, "thermal8")
        self.mask_dir = os.path.join(self.root, "annotations")

        self.split_dir = split_dir
        self.split = split

        # Build the frame list. Each entry stores the full color filename; we
        # derive the matching thermal and mask filenames via stem swaps at
        # load-time. Prefer an explicit split file if one is supplied;
        # otherwise enumerate every color JPG that has both a thermal and a
        # mask partner.
        names = None
        if split_dir:
            split_path = os.path.join(split_dir, split + ".txt")
            if os.path.exists(split_path):
                with open(split_path, "r") as f:
                    names = [line.strip() for line in f if line.strip()]
        if names is None:
            color_files = {
                f for f in os.listdir(self.color_dir)
                if f.endswith(".jpg") and "_eo-" in f
            }
            kept = []
            for cf in sorted(color_files):
                th = cf.replace("_eo-", "_thermal-")
                msk = cf.replace("_eo-", "_mask-")[:-4] + ".png"
                if (os.path.exists(os.path.join(self.thermal_dir, th))
                        and os.path.exists(os.path.join(self.mask_dir, msk))):
                    kept.append(cf)
            names = kept
        self.names = names
        self.n_data = len(self.names)

    def _paths_for(self, color_fname):
        # color_fname like "<prefix>_eo-<frame>.jpg"; derive thermal8 + mask.
        th_fname = color_fname.replace("_eo-", "_thermal-")
        msk_fname = color_fname.replace("_eo-", "_mask-")[:-4] + ".png"
        return (
            os.path.join(self.color_dir, color_fname),
            os.path.join(self.thermal_dir, th_fname),
            os.path.join(self.mask_dir, msk_fname),
        )

    def _load_frame(self, cf):
        # `cf` is the color filename. Returns raw RGB, raw thermal (channel 0 of the R=G=B JPG),
        # raw mask, and the bare stem (sans .jpg) as the display name.
        rgb_path, th_path, msk_path = self._paths_for(cf)
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        th_img = np.asarray(Image.open(th_path))
        if th_img.ndim == 3:
            th_img = th_img[:, :, 0]
        raw_mask = np.asarray(Image.open(msk_path))
        return rgb, th_img, raw_mask, cf[:-4]

    def _remap_label(self, raw_resized):
        # Raw ids 0/1 -> 0 (unknown); 2..11 -> 1..10. OOO ids stay 255 (ignored downstream).
        return _CART_LABEL_MAP[raw_resized]


# Handheld CART = the subset of labeled_rgbt_pairs from the two ground-level (handheld) capture
# sessions: big_bear_ONR (265 frames) and caltech-coregistered-nature-dataset_ONR (228 frames).
# 493 paired frames total — distinct from the aerial drone flights that dominate the rest of
# CART. Useful for isolating in-domain ground-level performance from the aerial domain.
HANDHELD_CART_PREFIXES = ("big_bear_ONR_", "caltech-coregistered-nature-dataset_ONR_")


class HandheldCART_dataset(CART_dataset):
    # Subclass of CART_dataset that keeps only the two handheld sequence prefixes. Same on-disk
    # layout, same _eo-/_thermal-/_mask- pairing, same 11-class unified ontology (unknown at idx
    # 0 absorbs raw 0/1). The only difference is `self.names` is filtered after the parent
    # constructor runs.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.names = [n for n in self.names
                      if any(n.startswith(p) for p in HANDHELD_CART_PREFIXES)]
        self.n_data = len(self.names)
