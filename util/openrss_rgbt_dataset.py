# Shared base class for the RGB+T datasets added on top of OpenRSS
# (GOD / BASEPROD / BASEPROD-condensed / CART). Captures the body of
# `__getitem__` that is identical across all four adapters: bilinear-resize
# RGB and thermal to a shared (target_h, target_w) grid, apply the
# mask-modality ablation (zero RGB or thermal), stack into a 4-channel uint8
# image, NEAREST-resize the raw label and run the (optional) per-dataset
# remap LUT, apply any transforms, then return the float-normalized
# 4-channel image tensor.
#
# Resize-target rule: if `input_h` and `input_w` are both None (the default),
# the target is the loaded **label**'s native shape — so the label grid is
# preserved exactly and RGB/thermal are resampled onto it. For datasets
# whose RGB, thermal, and label are all native at the same shape (BASEPROD,
# CART) this is a true per-frame no-op. For GOD, where pylon-RGB
# (1080×1440) and LWIR-thermal (512×640) differ, the label source is itself
# modality-aware (`mask_modality="rgb_only"` → pylon labels at 1080×1440;
# anything else → LWIR labels at 512×640), so None still picks the right
# native per modality. Passing explicit (input_h, input_w) overrides this.
# Subclasses only need to
#   (a) populate `self.names` in their __init__ (any per-dataset enumeration
#       strategy — split file, filesystem walk, etc.),
#   (b) override `_load_frame(key)` to return raw uint8 arrays + a display
#       name for one frame, and
#   (c) optionally override `_remap_label(raw_resized)` if the dataset has
#       sparse or collapsed class IDs that need a LUT remap.
#
# The returned tuple — (image_f (4,H,W) float32, label (H,W) int64,
# name (str)) — matches the 3-tuple contract every adapter in this fork now
# uses. Earlier revisions also returned a (3,H,W) jet-colormapped `th_vis`
# tensor for qualitative panels, but every consumer (own_MF.py, run_eval,
# OTAS eval_common) discarded it; the grid-overlay scripts re-load thermal
# from disk independently. The colormap+resize cost was therefore pure
# overhead per frame and has been removed.

import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset


class OpenRSSRGBTDataset(Dataset):
    # Common base for the four new OpenRSS-fork dataset adapters. See the
    # module docstring above for the subclass contract.
    def __init__(self, input_h=None, input_w=None, transform=None,
                 mask_modality="none"):
        # `cm_type` was previously accepted to colormap the thermal channel for
        # qualitative panels; that visualization output (`th_vis`) and the
        # matplotlib import it required have both been removed because no
        # consumer ever read them. Anyone who still wants a jet panel can
        # generate it from the thermal channel of `image_f` downstream.
        super().__init__()
        if mask_modality not in {"none", "rgb_only", "thermal_only"}:
            raise ValueError(
                f"mask_modality must be one of none|rgb_only|thermal_only, "
                f"got {mask_modality!r}"
            )
        self.input_h = input_h
        self.input_w = input_w
        self.transform = transform or []
        self.mask_modality = mask_modality
        # Subclasses must set `self.names` (list of per-frame keys) and
        # `self.n_data` in their own __init__.
        self.names = []
        self.n_data = 0

    def _load_frame(self, key):
        # Subclass override. Given one entry from `self.names`, return:
        #   rgb:      (H, W, 3) uint8 numpy array (any native resolution),
        #   th_u8:    (H, W)   uint8 numpy array (any native resolution),
        #   raw_mask: (H, W)   uint8/int numpy array of raw class IDs,
        #   name:    str display name (used for log lines and visualize()).
        raise NotImplementedError

    def _remap_label(self, raw_resized):
        # Default: no remap, just cast to int64 so torch.tensor() yields LongTensor.
        # Subclasses with sparse/collapsed ontologies override this and apply
        # their LUT here. `raw_resized` is already NEAREST-resized to
        # (input_h, input_w) — overrides must preserve that shape.
        return raw_resized.astype(np.int64)

    def __getitem__(self, index):
        # Per-frame load -> resize -> stack 4ch -> mask_modality -> label remap
        # -> transforms -> thermal viz + image_f normalization. See the module
        # docstring for the full contract.
        rgb, th_u8, raw_mask, name = self._load_frame(self.names[index])

        if raw_mask.ndim == 3:
            raw_mask = raw_mask[:, :, 0]

        # input_h/input_w default to None — when unset, the label's native shape
        # is the shared scoring grid (see module docstring). For GOD this picks
        # 1080×1440 in rgb_only mode (pylon labels) and 512×640 in thermal_only
        # mode (LWIR labels); for the other adapters RGB/thermal/label all share
        # one native shape, so the resize below is a per-frame identity.
        if self.input_h is None and self.input_w is None:
            target_h, target_w = raw_mask.shape[:2]
        else:
            target_h, target_w = self.input_h, self.input_w

        rgb_resized = np.asarray(
            Image.fromarray(rgb).resize((target_w, target_h),
                                        resample=Image.BILINEAR)
        )
        th_resized = np.asarray(
            Image.fromarray(th_u8).resize((target_w, target_h),
                                          resample=Image.BILINEAR)
        )

        if self.mask_modality == "rgb_only":
            th_resized = np.zeros_like(th_resized)
        elif self.mask_modality == "thermal_only":
            rgb_resized = np.zeros_like(rgb_resized)

        image = np.dstack([rgb_resized, th_resized])  # (H, W, 4) uint8

        raw_resized = np.asarray(
            Image.fromarray(raw_mask).resize((target_w, target_h),
                                             resample=Image.NEAREST)
        )
        label = self._remap_label(raw_resized)
        # _remap_label may return any integer dtype; the eval loop expects int64.
        if label.dtype != np.int64:
            label = label.astype(np.int64)

        for func in self.transform:
            image, label = func(image, label)

        # `image` is already (input_h, input_w, 4) uint8 — RGB and thermal were
        # both resized at load time and dstack'd. So we only need the uint8 ->
        # float32/255 cast and the HWC -> CHW transpose that PyTorch expects.
        # The earlier PIL round-trip-with-resize here was a copy-paste from
        # MF_dataset (where it IS load-bearing because that adapter resizes at
        # this final step) and ran an identity resize on every frame.
        image_f = image.astype(np.float32).transpose(2, 0, 1) / 255

        return torch.tensor(image_f), torch.tensor(label), name

    def __len__(self):
        return self.n_data
