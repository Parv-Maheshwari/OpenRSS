# OpenRSS open-vocabulary eval on the Great Outdoors Dataset (GOD).
# Skeleton (argparse, CLIP text features, SAM+LoRA, point grid, eval loop,
# per-class print) lives in util/openrss_eval.py — this file only carries
# the GOD-specific bits: --split_dir default (mount is RO so splits live in
# a writable dir), and the GOD dataset adapter + class names.

from util.openrss_eval import make_base_parser, run_eval
from util.GOD_dataset import GOD_dataset, GOD_CLASS_NAMES, GOD_NUM_CLASSES


parser = make_base_parser(
    description="OpenRSS eval on Great Outdoors Dataset",
    weight_name="openrss_god",
    data_name="get_palette_GOD",
    data_dir="/home/ubuntu/mnt/great-outdoors-dataset",
    n_class=GOD_NUM_CLASSES,
    # GOD scoring grid is forced to 480×640 ("midres") for every mask_modality.
    # Background: SAM-LoRA is built with image_size=640 (see openrss_eval.py
    # _build_model), and SAM's preprocess pads the input to image_size×image_size
    # via F.pad(x, (0, padw, 0, padh)). For pylon-native inputs at 1080×1440 (the
    # rgb_only mode's previous default), padh/padw both go NEGATIVE, which makes
    # F.pad crop the input to the top-left 640×640 — the model never sees the
    # bottom 440 rows or the right 800 cols of the pylon image, and the saved
    # prediction is just that top-left forward bilinearly stretched back to
    # 1080×1440. Fixed by forcing 480×640 here so the long-side (640) matches
    # SAM's image_size: SAM then pads (0, 0, 0, 160) to 640×640 and sees the
    # whole frame. LWIR-frame modes (full, thermal_only) shift from native
    # 512×640 to 480×640 — a small (~6.7%) H stretch that keeps the whole
    # dataset on one scoring grid so cross-modality + cross-system comparisons
    # land on the same denominator. See docs/EVAL_RESULTS.md "Why midres on GOD"
    # for the full rationale.
    default_img_h=480, default_img_w=640,
)
parser.add_argument("--split_dir", "-sd", type=str, default="./datasets/god",
                    help="Writable directory containing <split>.txt; mount is RO so splits live here.")
args = parser.parse_args()


if __name__ == "__main__":
    dataset = GOD_dataset(
        data_dir=args.data_dir,
        split=args.dataset_split,
        split_dir=args.split_dir,
        input_h=args.img_height,
        input_w=args.img_width,
        mask_modality=args.mask_modality,
    )
    run_eval(args, dataset, GOD_CLASS_NAMES)
