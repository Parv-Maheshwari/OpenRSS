# OpenRSS open-vocabulary eval on BASEPROD (Bardenas, OmniUnet's dataset).
# Skeleton (argparse, CLIP text features, SAM+LoRA, point grid, eval loop,
# per-class print) lives in util/openrss_eval.py. We use BASEPROD's 8-class
# ontology (Void + 7 terrain classes) so the numbers are directly comparable
# to the RADSeg evaluation in /home/ubuntu/code/RADSeg/BASEPROD.md.

from util.openrss_eval import make_base_parser, run_eval
from util.BASEPROD_dataset import BASEPROD_dataset, BASEPROD_CLASS_NAMES, BASEPROD_NUM_CLASSES


parser = make_base_parser(
    description="OpenRSS eval on BASEPROD (Bardenas, OmniUnet's dataset)",
    weight_name="openrss_baseprod",
    data_name="get_palette_GOD",  # palette reused from GOD; no BASEPROD palette shipped
    data_dir="/home/ubuntu/mnt/baseprod",
    n_class=BASEPROD_NUM_CLASSES,
    # img_height/img_width default to None → BASEPROD_dataset returns frames
    # at native 720×1280 with no resize. Override with -ih/-iw to evaluate
    # at any other shape.
    default_img_h=None, default_img_w=None,
)
parser.add_argument("--split_dir", "-sd", type=str, default=None,
                    help="Optional dir containing <split>.txt; if absent, eval all 950 timestamp-matched frames.")
args = parser.parse_args()


if __name__ == "__main__":
    dataset = BASEPROD_dataset(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        split=args.dataset_split,
        input_h=args.img_height,
        input_w=args.img_width,
        mask_modality=args.mask_modality,
    )
    run_eval(args, dataset, BASEPROD_CLASS_NAMES)
