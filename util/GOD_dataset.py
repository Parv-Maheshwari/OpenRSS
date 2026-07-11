# Great Outdoors Dataset (GOD) loader for OpenRSS.
#
# GOD provides two separate camera streams that are NOT pixel-aligned (no
# published RGB<->LWIR calibration):
#   - pylon_camera_node/<seq>/<idx>.png            RGB (1080x1440)
#   - lwir_camera_node/<seq>/<idx>.png             thermal, RGB-mode with R=G=B (512x640)
#   - lwir_camera_node_label_id/<seq>/<idx>.png    per-pixel class IDs at LWIR resolution
#   - pylon_camera_node_label_id/<seq>/<idx>.png   per-pixel class IDs at pylon resolution
#
# Because the two camera frames are not co-registered, **label source depends
# on which modality dominates the eval**:
#   - mask_modality in {none, thermal_only}: thermal stream is the supervision
#     signal — use LWIR labels (512x640, same camera frame as the thermal
#     image). For "none" (full RGB+T) the pylon RGB is bilinear-downsampled to
#     LWIR resolution and stacked into a 4-ch (R, G, B, T) tensor; the RGB
#     pixels do not perfectly correspond to thermal pixels because the cameras
#     are unregistered, but that is a pre-existing GOD limitation we cannot
#     fix here. LWIR labels are still the right supervision because thermal
#     is the dominant modality and label coverage in the LWIR frame is also
#     richer (36 raw IDs vs pylon's 18 raw IDs).
#   - mask_modality == rgb_only: thermal channel is zeroed, so the eval is
#     entirely in the pylon (RGB) camera frame — use **pylon labels**
#     (1080x1440, same camera frame as the RGB image). Using LWIR labels here
#     would supervise the model with masks from a different physical viewpoint
#     than its inputs and is wrong.
#
# Class IDs in the GOD ontology are sparse (0,1,3,4,5,6,7,8,9,10,12,15,17,18,19,23,27,31,33,34,35,36).
# We remap them to a contiguous [0..21] range via a 256-entry LUT in `_remap_label`. Any raw ID
# outside the ontology (e.g. transient sensor errors we observed: 22, 25, 26, 28) is mapped to 0
# (void). NEAREST-resize-then-LUT is semantically equivalent to LUT-then-NEAREST-resize for an
# integer-valued LUT, so the base class's resize-first order yields identical labels.
#
# Splits live in a SEPARATE `split_dir` because the S3 mount under /home/ubuntu/mnt is read-only.
# Each line of <split>.txt is "<seq>/<idx>" without extension, e.g. "00000/00042".

import os
import numpy as np
import PIL
from PIL import Image

from .openrss_rgbt_dataset import OpenRSSRGBTDataset


GOD_RAW_TO_CONTIGUOUS = {
    0: 0, 1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9,
    12: 10, 15: 11, 17: 12, 18: 13, 19: 14, 23: 15, 27: 16, 31: 17,
    33: 18, 34: 19, 35: 20, 36: 21, 37: 22,  # 37=snow (added 2026-07-07)
}
# Contiguous id -> class name. Colors come from util.util.get_palette_GOD()
# (shared palette; id-aligned for GOD, see that function for color names).
GOD_CLASS_NAMES = [
    "unknown",   # 0
    "dirt",      # 1
    "grass",     # 2
    "trees",     # 3
    "pole",      # 4
    "water",     # 5
    "sky",       # 6
    "vehicle",   # 7
    "object",    # 8
    "asphalt",   # 9
    "building",  # 10
    "log",       # 11
    "person",    # 12
    "fence",     # 13
    "bush",      # 14
    "concrete",  # 15
    "barrier",   # 16
    "puddle",    # 17
    "mud",       # 18
    "rubble",    # 19
    "mulch",     # 20
    "gravel",    # 21
    "snow",      # 22
]
GOD_NUM_CLASSES = len(GOD_CLASS_NAMES)  # 23 including unknown (was 'void' upstream; unified)


def _build_remap_lut() -> np.ndarray:
    # Single 256-entry LUT: in[id] -> contiguous class. Anything not in the ontology maps to 0 (void).
    lut = np.zeros(256, dtype=np.uint8)
    for raw, mapped in GOD_RAW_TO_CONTIGUOUS.items():
        lut[raw] = mapped
    return lut


_REMAP_LUT = _build_remap_lut()


class GOD_dataset(OpenRSSRGBTDataset):
    # GOD-specific frame enumeration (split-file driven) and per-frame loader.
    # Everything else (resize, mask_modality, transforms, thermal viz, float
    # cast, return tuple) lives in OpenRSSRGBTDataset.
    def __init__(self, data_dir, split, split_dir=None, input_h=None, input_w=None,
                 transform=None, mask_modality="none"):
        # input_h/input_w default to None — the base class then uses each
        # frame's loaded label shape as the scoring grid. Because pylon and
        # LWIR cameras are not co-registered, the label source itself switches
        # by mask_modality: rgb_only → pylon labels at 1080×1440, everything
        # else → LWIR labels at 512×640. So None resolves automatically to the
        # right native per modality, and callers no longer need their own
        # per-modality default lookup. Pass explicit (input_h, input_w) to
        # score on a custom grid (e.g. for ablation).
        super().__init__(input_h=input_h, input_w=input_w, transform=transform,
                         mask_modality=mask_modality)
        self.data_dir = data_dir
        self.split_dir = split_dir or data_dir
        self.split = split

        split_path = os.path.join(self.split_dir, split + ".txt")
        with open(split_path, "r") as f:
            self.names = [line.strip() for line in f if line.strip()]
        self.n_data = len(self.names)

    def _read_png(self, *parts):
        return np.asarray(PIL.Image.open(os.path.join(self.data_dir, *parts)))

    def _load_frame(self, rel):
        # `rel` is "<seq>/<idx>" (no extension), per the split file format.
        # Returns raw RGB/thermal/mask arrays at their native resolutions plus
        # a slash-free display name for visualize().
        #
        # Label source switches by modality because pylon and LWIR cameras are
        # not co-registered (see header docstring). rgb_only -> pylon labels
        # at 1080x1440; everything else -> LWIR labels at 512x640.
        seq, idx = rel.split("/", 1)
        fname = idx + ".png"
        name_safe = f"{seq}_{idx}"

        rgb = self._read_png("pylon_camera_node", seq, fname)  # (1080, 1440, 3)
        th = self._read_png("lwir_camera_node", seq, fname)    # (512, 640) or (512, 640, 3)
        if th.ndim == 3:
            th = th[:, :, 0]
        label_dir = (
            "pylon_camera_node_label_id"
            if self.mask_modality == "rgb_only"
            else "lwir_camera_node_label_id"
        )
        raw_mask = self._read_png(label_dir, seq, fname)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[:, :, 0]
        return rgb, th, raw_mask, name_safe

    def _remap_label(self, raw_resized):
        # Sparse-id -> contiguous remap via the 256-entry LUT.
        return _REMAP_LUT[raw_resized]
