# BASEPROD adapter for the 4-class condensed ontology used by RADSeg.
#
# This is the OpenRSS analog of RADSeg's BaseprodCondensedDataset
# (see /home/ubuntu/code/RADSeg/evaluation/2d/custom_datasets.py:401). It inherits frame
# enumeration and per-frame loading from BASEPROD_dataset; the ONLY delta is the label LUT,
# which collapses the four "ground-like" raw classes into a single 'Ground' label so the
# resulting mIoU is directly comparable to the RADSeg condensed numbers in
# /home/ubuntu/code/RADSeg/EVAL_RESULTS.md.
#
# Class ontology (5 entries including Void at index 0, so the conf matrix in
# own_BASEPROD_condensed.py still includes Void and the fg-only mIoU is the
# matching 4-class RADSeg report):
#
#   contig id   name        raw BASEPROD ids that map to it
#   ---------   ----------  ---------------------------------------
#       0       Void        0
#       1       Ground      1 Compact, 3 Bedrock, 4 Sandy, 5 Pebble
#       2       Grass       2
#       3       Rock        6
#       4       Vegetation  7
#
# Identical LUT to RADSeg's _BASEPROD_CONDENSED_LABEL_MAP (modulo our keeping Void at index 0
# instead of 255 — RADSeg uses mmseg's ignore_index protocol; OpenRSS includes Void in the
# confusion matrix and strips it post-hoc).

import numpy as np

from .BASEPROD_dataset import BASEPROD_dataset


# Contiguous id -> class name. Colors come from util.util.get_palette_GOD()
# (palette is reused; condensed id N does NOT correspond to GOD id N's class — only
# to GOD's color at index N. See get_palette_GOD() for the color at each index.)
BASEPROD_CONDENSED_CLASS_NAMES = [
    "unknown",     # 0
    "Ground",      # 1
    "Grass",       # 2
    "Rock",        # 3
    "Vegetation",  # 4
]
BASEPROD_CONDENSED_NUM_CLASSES = len(BASEPROD_CONDENSED_CLASS_NAMES)  # 5 including unknown (was 'Void')

# Raw BASEPROD id (0..7) -> condensed id (0..4). 256-entry LUT so indexing is
# branchless and out-of-range ids (shouldn't happen, but be defensive) map to
# 0 (Void) rather than producing OOB labels.
_CONDENSED_LUT = np.zeros(256, dtype=np.int64)
_CONDENSED_LUT[0] = 0  # Void  -> Void
_CONDENSED_LUT[1] = 1  # Compact    -> Ground
_CONDENSED_LUT[2] = 2  # Grass      -> Grass
_CONDENSED_LUT[3] = 1  # Bedrock    -> Ground
_CONDENSED_LUT[4] = 1  # Sandy      -> Ground
_CONDENSED_LUT[5] = 1  # Pebble     -> Ground
_CONDENSED_LUT[6] = 3  # Rock       -> Rock
_CONDENSED_LUT[7] = 4  # Vegetation -> Vegetation


class BASEPROD_condensed_dataset(BASEPROD_dataset):
    # Only the label LUT differs from BASEPROD_dataset; everything else (frame enumeration,
    # per-frame load, resize/transform/viz pipeline) is inherited. NEAREST-resize of integer
    # IDs followed by an integer-valued LUT is order-equivalent, so applying the LUT here on
    # the already-resized raw label produces the same result as RADSeg's pre-resize LUT.
    def _remap_label(self, raw_resized):
        return _CONDENSED_LUT[raw_resized]
