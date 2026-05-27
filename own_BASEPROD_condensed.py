# OpenRSS open-vocabulary eval on BASEPROD with the 4-class condensed ontology
# (Ground / Grass / Rock / Vegetation, + Void at index 0). Skeleton lives in
# util/openrss_eval.py; the only delta vs own_BASEPROD.py is the condensed
# dataset adapter (LUT-collapses raw Compact/Bedrock/Sandy/Pebble -> Ground)
# and its 5-class CLIP prompt set. The SAM mask-decoder still keeps its 8
# mask-tokens (fixed by the trained checkpoint) — the open-vocab class count
# is controlled by how many CLIP text features we pass into the mask decoder.

from util.openrss_eval import make_base_parser, run_eval
from util.BASEPROD_condensed_dataset import (
    BASEPROD_condensed_dataset,
    BASEPROD_CONDENSED_CLASS_NAMES,
    BASEPROD_CONDENSED_NUM_CLASSES,
)


parser = make_base_parser(
    description="OpenRSS eval on BASEPROD with the RADSeg 4-class condensed ontology",
    weight_name="openrss_baseprod_condensed",
    data_name="get_palette_GOD",  # palette reused from GOD; no condensed palette shipped
    data_dir="/home/ubuntu/mnt/baseprod",
    n_class=BASEPROD_CONDENSED_NUM_CLASSES,
    # img_height/img_width default to None → BASEPROD_condensed_dataset
    # returns frames at native 720×1280 with no resize. Same on-disk shapes as
    # own_BASEPROD.py; the condensed variant only differs in the GT-LUT.
    default_img_h=None, default_img_w=None,
)
parser.add_argument("--split_dir", "-sd", type=str, default=None,
                    help="Optional dir containing <split>.txt; if absent, eval all 950 timestamp-matched frames.")
args = parser.parse_args()


if __name__ == "__main__":
    dataset = BASEPROD_condensed_dataset(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        split=args.dataset_split,
        input_h=args.img_height,
        input_w=args.img_width,
        mask_modality=args.mask_modality,
    )
    run_eval(args, dataset, BASEPROD_CONDENSED_CLASS_NAMES,
             header_suffix="ontology: condensed (4 fg classes)")
