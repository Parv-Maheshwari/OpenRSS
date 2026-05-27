# OpenRSS open-vocabulary eval on CART (Caltech Aerial RGB-Thermal,
# labeled_rgbt_pairs). Skeleton lives in util/openrss_eval.py; this file
# only carries the CART-specific bits: handheld-subset dispatch, the
# CART dataset adapter, and the per-class print suffix that documents the
# 11-class unified ontology (unknown at 0 absorbs raw 0/1; raw 2..11 -> 1..10).
# Always uses RAW CLIP class-name prompts — see memory file
# feedback_openrss_raw_clip_prompts_only.

from util.openrss_eval import make_base_parser, run_eval
from util.CART_dataset import (
    CART_dataset, HandheldCART_dataset, CART_CLASS_NAMES, CART_NUM_CLASSES,
)


parser = make_base_parser(
    description="OpenRSS eval on CART (Caltech Aerial RGB-Thermal labeled_rgbt_pairs)",
    weight_name="openrss_cart",
    data_name="get_palette_GOD",  # palette reused from GOD; no CART palette shipped
    data_dir="/home/ubuntu/mnt/cart",
    n_class=CART_NUM_CLASSES,
    # img_height/img_width default to None → CART_dataset returns frames at
    # native 600×960 with no resize. Override with -ih/-iw to test other shapes.
    default_img_h=None, default_img_w=None,
)
parser.add_argument("--split_dir", "-sd", type=str, default=None,
                    help="Optional dir containing <split>.txt; if absent, eval all 2282 paired frames.")
parser.add_argument("--handheld", action="store_true",
                    help="Restrict to the handheld subset of CART (big_bear_ONR + "
                         "caltech-coregistered-nature-dataset_ONR; 493 frames total). "
                         "Same 11-class unified ontology as the full set.")
args = parser.parse_args()


if __name__ == "__main__":
    dataset_cls = HandheldCART_dataset if args.handheld else CART_dataset
    dataset = dataset_cls(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        split=args.dataset_split,
        input_h=args.img_height,
        input_w=args.img_width,
        mask_modality=args.mask_modality,
    )
    run_eval(
        args, dataset, CART_CLASS_NAMES, name_col_width=22,
        header_suffix=f"classes: {args.n_class} (unknown at 0 absorbs raw 0/1; raw 2..11 -> 1..10)",
    )
