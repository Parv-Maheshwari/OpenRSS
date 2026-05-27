# Shared OpenRSS eval-script skeleton. Captures the parts that are identical
# across own_GOD.py / own_BASEPROD.py / own_BASEPROD_condensed.py / own_CART.py:
# argparse base, CLIP text-feature build, SAM+LoRA construction, SAM auto-prompt
# point grid, the per-frame eval loop (forward + confusion-matrix + visualize),
# and the per-class results print. Dataset-specific pieces — the Dataset class,
# the class-name list, and a handful of defaults / printed labels — are passed
# in by the caller. Mirrors own_MF.py's logic one-for-one; the only intentional
# unification is that the results header uses the concise single-line form
# (`split | frames | size | modality`) that BASEPROD/CART already use, replacing
# own_GOD.py's earlier multi-line header.

import argparse
import datetime
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.autograd import Variable
from torch.utils.data import DataLoader

import clip
import sam_lora_image_encoder
from segment_anything import sam_model_registry
from segment_anything.utils import transforms
from segment_anything.utils.amg import build_all_layer_point_grids
from util.util import compute_results, visualize


def make_base_parser(description, *, weight_name, data_name, data_dir, n_class,
                     default_img_h=480, default_img_w=640):
    # Build the argparse parser pre-populated with every CLI flag that is
    # identical across the dataset scripts. Returns the parser so callers can
    # append dataset-specific flags (e.g. --split_dir, --handheld) before
    # invoking parse_args(). Defaults that vary per dataset (weight_name,
    # data_name, data_dir, n_class, plus native (default_img_h, default_img_w))
    # come in as kwargs. Set default_img_h / default_img_w to None to leave the
    # field unset on the parser so the caller can fill it after inspecting
    # other args (e.g. own_GOD.py picks a modality-dependent native size).
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model_name", "-m", type=str, default="openrss")
    p.add_argument("--weight_name", "-w", type=str, default=weight_name)
    p.add_argument("--file_name", "-f", type=str, default="best.pth")
    p.add_argument("--dataset_split", "-d", type=str, default="test")
    p.add_argument("--gpu", "-g", type=int, default=0)
    p.add_argument("--img_height", "-ih", type=int, default=default_img_h)
    p.add_argument("--img_width", "-iw", type=int, default=default_img_w)
    p.add_argument("--num_workers", "-j", type=int, default=0)
    p.add_argument("--n_class", "-nc", type=int, default=n_class,
                   help="Number of CLIP-prompted classes (== rows/cols of conf matrix).")
    p.add_argument("--num_classes", "-ncs", type=int, default=8,
                   help="SAM mask-decoder mask-token count. Fixed at 8 because the OpenRSS LoRA "
                        "checkpoint we load was trained with a mask decoder that has 8 mask tokens; "
                        "if you change it, the checkpoint's tensors won't fit and loading will fail "
                        "(or silently misalign). Does NOT have to match the open-vocab class count.")
    p.add_argument("--data_dir", "-dr", type=str, default=data_dir)
    p.add_argument("--model_dir", "-wd", type=str, default="./test/")
    p.add_argument("--vit_name", type=str, default="vit_h", help="select one vit model")
    p.add_argument("--data_name", type=str, default=data_name)
    p.add_argument("--ckpt", type=str, default="./sam_vit_h_4b8939.pth",
                   help="SAM pretrained checkpoint.")
    p.add_argument("--rank", type=int, default=4, help="Rank for LoRA adaptation.")
    p.add_argument("--img_size", type=int, default=640, help="Input patch size of network input.")
    p.add_argument("--mask_modality", type=str, default="none",
                   choices=["none", "rgb_only", "thermal_only"],
                   help="Ablation: zero RGB or thermal pixels before forward pass.")
    return p


def _build_text_features(class_names, gpu):
    # Build CLIP text features for the given class names using the prompt
    # template OpenRSS was *trained* with: `"a pohot of "` (see
    # train_KP.py:213 — the typo is upstream and load-bearing; "fixing" it to
    # `"a photo of "` introduces a train-test prompt-distribution mismatch and
    # degrades mIoU on every dataset we have evaluated). Override via
    # OPENRSS_CLIP_PROMPT to run the A/B comparison. Echos the resolved prompt
    # list so the run log captures exactly what was queried.
    qz = os.environ.get("OPENRSS_CLIP_PROMPT", "a pohot of ")
    text_list = [qz + n for n in class_names]
    print("CLIP prompts:", text_list)
    model_clip, _ = clip.load("./ViT-L-14.pt", device="cpu")
    text = clip.tokenize(text_list).to("cpu")
    with torch.no_grad():
        text_features = model_clip.encode_text(text)
    return text_features.cuda(gpu)


def _build_model(args):
    # Resolve the LoRA checkpoint path, instantiate SAM at the requested vit
    # size, wrap it in LoRA_Sam at the configured rank, move to GPU, and load
    # the OpenRSS LoRA weights. Exits the process with a clear message if
    # `--model_dir` or `--file_name` are missing — matches the original
    # scripts' behaviour.
    if not os.path.exists(args.model_dir):
        sys.exit(f"the {args.model_dir} does not exit.")
    model_file = os.path.join(args.model_dir, args.file_name)
    if not os.path.exists(model_file):
        sys.exit("no model file found.")
    print(f"testing {args.model_name}: {args.weight_name} on GPU #{args.gpu} with pytorch")
    sam, _ = sam_model_registry[args.vit_name](
        image_size=args.img_size, num_classes=args.num_classes, checkpoint=args.ckpt,
    )
    model = sam_lora_image_encoder.LoRA_Sam(sam, args.rank)
    if args.gpu >= 0:
        model.cuda(args.gpu)
    print(f"loading model file {model_file}... ")
    model.load_lora_parameters(model_file)
    print("done!")
    return model


def _build_point_grid(model, cropped_im_size):
    # SAM auto-prompt point grid (32x32, single layer) mapped onto the actual
    # image (input_h, input_w) the dataset feeds in. Earlier this was a fixed
    # (480, 640) constant — that was correct only for MFNet's native shape and
    # for inputs we *also* happened to resize to 480x640, but it placed prompts
    # in the SAM pad region (or missed real image rows) for every other shape.
    # `ResizeLongestSide(640)` is kept because 640 is the SAM long-side the
    # OpenRSS LoRA was trained against; it scales the prompt coordinates from
    # cropped image space into SAM's 640-long-side input space. Returned as the
    # (in_points, in_labels) tuple SAM's prompt encoder takes.
    transform = transforms.ResizeLongestSide(640)
    point_grids = build_all_layer_point_grids(32, 0, 1)
    points_scale = np.array(cropped_im_size)[None, ::-1]
    points_for_image = point_grids[0] * points_scale
    transformed_points = transform.apply_coords(points_for_image, cropped_im_size)
    in_points = torch.as_tensor(transformed_points, device=model.sam.device)
    in_labels = torch.ones(in_points.shape[0], dtype=torch.int, device=model.sam.device)
    return (in_points[None, :, :], in_labels[None, :])


def run_eval(args, dataset, class_names, *, name_col_width=10, header_suffix=""):
    # End-to-end OpenRSS eval over `dataset` against the CLIP prompts derived
    # from `class_names`. Builds the model, runs the per-frame forward loop,
    # accumulates a per-class confusion matrix, writes visualizations under
    # ./result/Pred/{weight_name}/ and ./result/Pred/tovs/{data_name}/, then
    # prints recall/iou per class plus mean/fg-mean/FPS. `name_col_width`
    # controls the right-justification width of the per-class names in the
    # printed table (CART's class names are long so it uses 22). `header_suffix`
    # is appended to the standard `split | frames | size | modality` summary
    # line for any dataset-specific note (e.g. CART's id-remap blurb).
    text_features = _build_text_features(class_names, args.gpu)
    torch.cuda.set_device(args.gpu)
    print("\nthe pytorch version:", torch.__version__)
    print("the gpu count:", torch.cuda.device_count())
    print("the current used gpu:", torch.cuda.current_device(), "\n")

    model = _build_model(args)
    multimask_output = args.num_classes > 1
    # Point grid follows the *actual* image shape the dataset feeds in, so the
    # prompts cover the resized image (not the SAM pad region) regardless of
    # whether we are running CART at 600x960, BASEPROD at 720x1280, GOD at
    # 512x640, etc. See _build_point_grid's docstring for the historical bug.
    # When img_height/img_width are None (the default — no resize), peek at the
    # dataset's first sample to discover the actual per-frame shape; OpenRSS
    # datasets all return a uniform shape across frames within a single run.
    if args.img_height is None or args.img_width is None:
        sample_img = dataset[0][0]  # (4, H, W) float tensor
        eff_h, eff_w = int(sample_img.shape[1]), int(sample_img.shape[2])
    else:
        eff_h, eff_w = args.img_height, args.img_width
    points = _build_point_grid(model, (eff_h, eff_w))

    test_loader = DataLoader(
        dataset=dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )
    conf_total = np.zeros((args.n_class, args.n_class))
    ave_time_cost = 0.0

    os.makedirs(f"./result/Pred/{args.weight_name}/", exist_ok=True)
    os.makedirs(f"./result/Pred/tovs/{args.data_name}/", exist_ok=True)

    model.eval()
    with torch.no_grad():
        for it, batch in enumerate(test_loader):
            # Every adapter dataset returns the standard 3-tuple
            # (images, labels, names) — the 4th `th_vis` slot was removed
            # because no consumer here or elsewhere ever read it.
            images, labels, names = batch
            images = Variable(images).cuda(args.gpu)
            labels = Variable(labels).cuda(args.gpu)
            t0 = time.time()
            logits = model(images, points, text_features, multimask_output)["masks"]
            t1 = time.time()
            if it >= 5:  # skip warm-up frames in the FPS measurement
                ave_time_cost += t1 - t0
            label = labels.cpu().numpy().squeeze().flatten()
            prediction = logits.argmax(1).cpu().numpy().squeeze().flatten()
            conf_total += confusion_matrix(
                y_true=label, y_pred=prediction, labels=list(range(args.n_class)),
            )
            visualize(image_name=names, predictions=logits.argmax(1),
                      weight_name="Pred_" + args.weight_name, data_name=args.data_name)
            print(f"{args.model_name}, {args.weight_name}, frame {it+1}/{len(test_loader)}, "
                  f"{names}, time cost: {(t1-t0)*1000:.2f} ms, demo result saved.")

    _, recall_per_class, iou_per_class = compute_results(conf_total)

    print("\n###########################################################################")
    print(f"\n{args.model_name}: {args.weight_name} test results on {datetime.date.today()} "
          f"using {torch.cuda.get_device_name(args.gpu)}:")
    header = (f"split: {args.dataset_split}  | frames: {len(test_loader)}  | "
              f"size: {eff_h}*{eff_w}  | modality: {args.mask_modality}")
    if header_suffix:
        header = f"{header}  | {header_suffix}"
    print(f"\n* {header}")
    print("* recall per class:")
    for name, rec in zip(class_names, recall_per_class):
        print(f"    {name:>{name_col_width}s}: {rec:.6f}")
    print("* iou per class:")
    for name, iou in zip(class_names, iou_per_class):
        print(f"    {name:>{name_col_width}s}: {iou:.6f}")
    print(f"\n* average values (np.mean(x)): \n recall: {recall_per_class.mean():.6f}, "
          f"iou: {iou_per_class.mean():.6f}")
    print(f"* average values (np.mean(np.nan_to_num(x))): \n recall: "
          f"{np.mean(np.nan_to_num(recall_per_class)):.6f}, "
          f"iou: {np.mean(np.nan_to_num(iou_per_class)):.6f}")
    # mIoU excluding unknown (fg-only) — averages contig ids 1..N-1 only.
    fg_iou = iou_per_class[1:]
    print(f"* mIoU excluding unknown (fg-only, n={len(fg_iou)}): "
          f"{np.mean(np.nan_to_num(fg_iou)):.6f}")
    fps_denom = max(len(test_loader) - 5, 1)
    if ave_time_cost > 0:
        print(f"\n* the average time cost per frame: {ave_time_cost*1000/fps_denom:.2f} ms, "
              f"namely, the inference speed is {1.0/(ave_time_cost/fps_denom):.2f} fps")
    else:
        print(f"\n* the average time cost per frame: n/a (split has <= 5 frames; first 5 are skipped)")
    print("\n###########################################################################")
