# Fork notes — Parv-Maheshwari/OpenRSS

This document covers what's specific to this fork: the upstream-code fixes that were required to
run the MFNet evaluation, the venv setup that works on Blackwell GPUs, and the open-vocabulary
evaluations on the Great Outdoors Dataset (GOD), CART, and BASEPROD. For the OpenRSS method
itself, see the upstream [README](../README.md) and the
[ECCV 2024 paper](https://link.springer.com/chapter/10.1007/978-3-031-72980-5_18).

## ⚠️ Recent infra changes (2026-05-22) that affect every non-MFNet number in this doc

Three changes landed that invalidate the expected-mIoU comments embedded in the recipes below
for GOD, CART, BASEPROD, and BASEPROD condensed (MFNet is unaffected):

1. **Per-dataset native resolution.** Every eval used to run at a fixed `480 × 640`. Per-script
   defaults are now CART `600 × 960`, BASEPROD `720 × 1280`, GOD `512 × 640` (thermal-native);
   GOD with `--mask_modality rgb_only` runs at pylon-native `1080 × 1440`. The SAM auto-prompt
   point grid (`util/openrss_eval.py:_build_point_grid`) is now derived from `(input_h, input_w)`
   instead of being hardcoded to `(480, 640)`, so prompts no longer fall in the SAM pad region
   for the larger inputs.
2. **GOD label-camera switch.** Pylon and LWIR cameras are NOT pixel-aligned. The adapter now
   loads `pylon_camera_node_label_id` for `mask_modality == rgb_only` (pylon-frame RGB matched
   to pylon-frame labels) and `lwir_camera_node_label_id` for everything else.
3. **Dataset return contract simplified.** Adapters now return the 3-tuple
   `(image_f, label, name)` instead of the old `(image_f, label, name, th_vis)` — the
   colormapped `th_vis` was discarded by every consumer (own_MF.py, run_eval, OTAS
   eval_common). The redundant final PIL `resize`-to-same-size and the `cm_type` kwarg were
   dropped at the same time. No eval numbers change from this — output bytes are identical.

Authoritative status of every row, plus the rerun plan: see the "⚠️ Stale numbers" banner at
the top of [docs/EVAL_RESULTS.md](EVAL_RESULTS.md).

## Reproduced numbers (MFNet `test`, SAM-H)

| metric | this fork  | paper |
| ------ | ---------- | ----- |
| mAcc   | **30.727** | 30.73 |
| mIoU   | **22.806** | 22.81 |

Per-class IoU is in [`result/log_test.txt`](../result/log_test.txt) after a run.

## Why the upstream code needs patching before `own_MF.py` runs

These are baked-in bugs in the upstream repo; this fork already has them fixed.

1. **`own_MF.py:10` — broken import.** `from model import FEANet` references a `model/` package
   that doesn't exist in the repo. `FEANet` is also never used. Commented out.
2. **`own_MF.py:50` — CLIP prompt typo.** The published prompt is `"a pohot of "`. The paper's
   numbers were generated **with this typo** — fixing it to `"a photo of "` changes the CLIP text
   embeddings and shifts mIoU. The prompt is now read from `$OPENRSS_CLIP_PROMPT`, defaulting to
   the upstream typo so the paper's table reproduces verbatim.
3. **`own_MF.py:140-141` — `os.mkdir` instead of `os.makedirs`.** Crashes when the parent
   `./result/Pred/` directory doesn't exist. Also missing the `./result/Pred/tovs/<palette>/`
   directory that `util.util.visualize` writes into. Both now use `os.makedirs(..., exist_ok=True)`.
4. **`clip/clip.py:6` — broken `from pkg_resources import packaging`.** This stopped working in
   setuptools >= 70. Replaced with `import packaging.version`.

## Unnormalized SAM input is intentional (do not "fix" the commented-out line)

[`segment_anything/modeling/sam.py:Sam.preprocess`](../segment_anything/modeling/sam.py) has the
ImageNet mean/std normalization step **commented out** (`#x = (x - self.pixel_mean) / self.pixel_std`).
This is upstream OpenRSS behavior and it is load-bearing for the paper's numbers:

- SAM's official preprocessing expects ImageNet-normalized RGB; the `pixel_mean`/`pixel_std`
  buffers are still constructed in `Sam.__init__` with the standard values, but the line that
  applies them is disabled.
- The OpenRSS LoRA shipped in `test/best.pth` was **trained against SAM with this line disabled**
  too — i.e. the LoRA saw raw float[0,1] (R, G, B, T) pixels at train time and learned to absorb
  the missing normalization step into its low-rank adapters. Uncommenting the line at eval time
  creates a train-test pixel-distribution mismatch.
- Empirically: uncommenting the line drops MFNet mIoU by several points; the 22.806 / 30.727
  reproduction in the table above only lands when the line stays commented out.
- The 4-channel (R, G, B, T) input convention also means there are only 3 entries in
  `pixel_mean`/`pixel_std` (size mismatch with the 4-channel input), so the commented-out line
  wouldn't run without modification even if we did want it on.

**If you ever swap `test/best.pth` for a SAM-normalize-required checkpoint** (e.g. a freshly
trained LoRA that did include the normalization at training time), uncomment that line AND
extend `pixel_mean`/`pixel_std` to 4-vectors so the thermal channel is handled too. Otherwise
leave it alone — there's an inline `❗ DO NOT UNCOMMENT` note at the call site so a future
"clean-up" PR can't silently flip it.

## Environment (Blackwell GPU, this fork's verified setup)

The upstream README pins PyTorch 1.11.0 + CUDA 11.3. On Blackwell hardware (RTX PRO 6000, SM_100)
with driver CUDA 13.2 those wheels don't have the required SM, and a separate cuBLAS conflict
appears at runtime (`Invalid handle. Cannot load symbol cublasLtGetVersion`). Use:

```bash
cd OpenRSS
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install pillow matplotlib gdown
```

When running any script in this repo, **prepend `env -u LD_LIBRARY_PATH`** so torch's bundled
`libcublasLt.so.13` shadows the system one at `/usr/local/cuda-13.2/`. Skipping this fails
the SAM forward pass with the symbol-load error above.

## Checkpoints

Place these three files in the repo root (or pass via flags). Sizes ≈ 3 GB total.

```bash
# SAM ViT-H (2.4 GB)
wget -O sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# CLIP ViT-L/14 (890 MB)
wget -O ViT-L-14.pt "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"

# OpenRSS LoRA weights (37 MB) — official Google Drive
mkdir -p test
.venv/bin/gdown -O test/best.pth 13h5TsOjGqOcZ6TOX9NuIT33NxNU5NOsn
```

## MFNet evaluation

The MFNet copy used here is mounted from S3 read-only at `/home/ubuntu/mnt/mfnet`. The on-disk
layout already matches what `util.MF_dataset` expects (`images/*.png` 4-channel RGB+T,
`labels/*.png`, `{train,val,test}.txt`) — no re-staging needed.

```bash
env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
  -dr /home/ubuntu/mnt/mfnet \
  -d test -wd ./test/ -f best.pth -w openrss
```

For the paper's exact numbers, leave `OPENRSS_CLIP_PROMPT` unset (defaults to the upstream typo).
To A/B-test with the corrected prompt:

```bash
OPENRSS_CLIP_PROMPT="a photo of " env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
  -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth -w openrss_photofix
```

## Great Outdoors Dataset (GOD) — open-vocabulary eval

[GOD](https://github.com/great-outdoors-dataset) is an off-road/wilderness RGB+thermal dataset with
a 22-class ontology (void, dirt, grass, trees, pole, water, sky, vehicle, object, asphalt,
building, log, person, fence, bush, concrete, barrier, puddle, mud, rubble, mulch, gravel). Nearly
none of these classes overlap with MFNet's 9 urban-driving classes (car, person, bike, …) — so
running OpenRSS here is a real stress test of its open-vocabulary claim, not a like-for-like
benchmark.

### How the adapter works ([util/GOD_dataset.py](../util/GOD_dataset.py))

- GOD ships two separate camera streams with **no published RGB↔LWIR calibration** (the two
  cameras are not pixel-aligned), plus a label PNG **per camera**:
  - `pylon_camera_node/<seq>/<idx>.png` — RGB at 1080×1440
  - `lwir_camera_node/<seq>/<idx>.png` — thermal at 512×640 (RGB-mode PNGs but R = G = B)
  - `pylon_camera_node_label_id/<seq>/<idx>.png` — labels in the pylon (RGB) camera frame
  - `lwir_camera_node_label_id/<seq>/<idx>.png` — labels in the LWIR camera frame
- Resolution + label source are picked **per `mask_modality`** because the two camera frames are
  not co-registered:
  - `none` (full RGB+T): input is 4-ch (R, G, B, T) at thermal-native `512 × 640` — pylon RGB
    is bilinear-downsampled to LWIR resolution, the thermal R channel is taken from the
    R=G=B PNG, and labels come from `lwir_camera_node_label_id/`. RGB and T at the same
    `(i, j)` show different physical content because the cameras aren't aligned; that's a
    pre-existing GOD limitation and a probable upper-bound on achievable IoU.
  - `rgb_only` (T zeroed): input at pylon-native `1080 × 1440`, labels from
    `pylon_camera_node_label_id/`. The RGB stream and the labels are in the same camera frame.
  - `thermal_only` (RGB zeroed): input at thermal-native `512 × 640`, labels from
    `lwir_camera_node_label_id/`. Thermal stream and labels are in the same camera frame.
- GOD's class IDs are sparse — we remap the 22 ontology IDs to a contiguous `[0..21]` range
  via a 256-entry LUT. Any out-of-ontology raw ID (we observed 22, 25, 26, 28 in the data —
  likely sensor noise) is mapped to `0` (void). The same LUT works for both pylon and LWIR
  label files; the pylon labels use a strict subset of the LWIR IDs.
- Splits live in `datasets/god/<split>.txt` (because the S3 mount is read-only). Each line is
  `<seq>/<idx>` without extension, e.g. `00000/00042`. Generate the full-sequence split with:

```bash
mkdir -p datasets/god
ls /home/ubuntu/mnt/great-outdoors-dataset/lwir_camera_node_label_id/00000/ | sed 's/\.png$//' \
  | awk '{print "00000/"$0}' > datasets/god/test.txt
```

### Run

```bash
env -u LD_LIBRARY_PATH .venv/bin/python -u own_GOD.py \
  -dr /home/ubuntu/mnt/great-outdoors-dataset \
  -sd ./datasets/god \
  -d test -wd ./test/ -f best.pth -w openrss_god
```

`own_GOD.py` is a clone of `own_MF.py` with two surgical changes:
1. Dataset: `util.GOD_dataset` (above).
2. CLIP text prompts: GOD's 22 class names instead of MFNet's 9 — this is what exercises the
   open-vocabulary path. The SAM init still uses `--num_classes 8` (that arg controls the mask
   decoder's mask-token count and must match the trained checkpoint); the output class count is
   determined by how many CLIP text features are supplied, since the mask decoder computes
   `masks = upscaled_embedding @ clip_text_features.T`
   ([`segment_anything/modeling/mask_decoder.py:157`](../segment_anything/modeling/mask_decoder.py#L157)).

## Verification

End-to-end sanity checks:

1. **CUDA wheel works on Blackwell**:
   ```bash
   env -u LD_LIBRARY_PATH .venv/bin/python -c "
   import torch
   assert torch.cuda.is_available() and 'sm_100' in torch.cuda.get_arch_list()
   x = torch.randn(64, 64, device='cuda'); print((x @ x.T).sum().item())
   "
   ```
2. **MFNet mount is healthy**:
   ```bash
   ls /home/ubuntu/mnt/mfnet/images/ | head
   wc -l /home/ubuntu/mnt/mfnet/test.txt   # expect 393
   ```
3. **OpenRSS LoRA checkpoint loads**: the model load step prints `done!` and produces nonzero
   per-class entries in the confusion matrix on the first batch — see the first frame log in
   `result/log_test.txt`.
4. **Paper reproduction**: the `np.mean(np.nan_to_num(x))` row in the MFNet `test` summary should
   read `recall: 0.307274, iou: 0.228058` (matches paper to 2 dp).
5. **GOD outputs are not all-zero**: visualizations under `result/Pred/tovs/get_palette_GOD/` show
   structured masks (you should see large `sky` and `trees` regions even before any tuning).

## End-to-end replication recipe

Every eval / analysis run in [`docs/EVAL_RESULTS.md`](EVAL_RESULTS.md), in order. All commands are run from
`/home/ubuntu/code/OpenRSS/`; the `env -u LD_LIBRARY_PATH` prefix avoids the system-cuBLAS
shadowing described in [Environment](#environment-blackwell-gpu-this-forks-verified-setup) above.

### 0. One-time setup

```bash
cd /home/ubuntu/code/OpenRSS
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install pillow matplotlib gdown

# Checkpoints into repo root (and ./test/best.pth):
wget -O sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
wget -O ViT-L-14.pt "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
mkdir -p test && .venv/bin/gdown -O test/best.pth 13h5TsOjGqOcZ6TOX9NuIT33NxNU5NOsn

# Mounts (read-only, via systemd-managed mount-s3 — see AnyThermal-fai/TRANSFER_TO_AWS.md):
#   /home/ubuntu/mnt/mfnet/                    (s3://parv-fairi/datasets/mfnet/)
#   /home/ubuntu/mnt/great-outdoors-dataset/   (s3://parv-fairi/datasets/great-outdoors-dataset/)
#   /home/ubuntu/mnt/baseprod/                 (s3://parv-fairi/datasets/baseprod/)
```

### 1. MFNet reproduction (paper Table 3, SAM-H)

Default prompt is `"a pohot of "` because that's what the LoRA was trained against
(`train_KP.py:213`). Don't "fix" it unless you want to demonstrate the train-test mismatch.

```bash
mkdir -p result/Pred/openrss result/Pred/tovs/get_palette_MF
env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
    -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth -w openrss \
    > result/log_test.txt 2>&1
# Expect: recall 0.307274, iou 0.228058   (paper: 30.73 / 22.81)

# Modality ablations on MFNet (parallelize across the 2 GPUs):
env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
    -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth \
    -w openrss_rgbonly --mask_modality rgb_only -g 0 \
    > result/log_test_rgbonly.txt 2>&1                                # expect iou 0.2021

CUDA_VISIBLE_DEVICES=1 env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
    -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth \
    -w openrss_thermalonly --mask_modality thermal_only \
    > result/log_test_thermalonly.txt 2>&1                            # expect iou 0.0951
# NB: `-g 1` alone fails — load_lora_parameters restores tensors to cuda:0 regardless of --gpu.
# CUDA_VISIBLE_DEVICES=1 + default `-g 0` is the working workaround.

# Optional: A/B with the "corrected" prompt. Degrades mIoU by ~2.6 because of the
# train-test prompt mismatch (same string is hard-coded in train_KP.py).
OPENRSS_CLIP_PROMPT="a photo of " env -u LD_LIBRARY_PATH .venv/bin/python -u own_MF.py \
    -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth -w openrss_photofix \
    > result/log_test_photofix.txt 2>&1
# Expect: iou 0.202386 (−2.6 vs default)
```

After all three MFNet runs are saved, build the per-frame grid:

```bash
.venv/bin/python scripts/mfnet_grid_overlays.py
# Writes: result/Pred/overlays_MFNet_grid/<frame>.png — 3 rows × 4 cols, raw grayscale thermal.
```

### 2. Great Outdoors Dataset (22-class open-vocab, 1199 frames)

```bash
# Split file (writable copy since the S3 mount is RO):
mkdir -p datasets/god
ls /home/ubuntu/mnt/great-outdoors-dataset/lwir_camera_node_label_id/00000/ \
    | sed 's/\.png$//' | awk '{print "00000/"$0}' > datasets/god/test.txt

# Full RGB+T (now at thermal-native 512x640; expected mIoU number is being re-pinned by the
# rerun batch in docs/EVAL_RESULTS.md — pre-change pin was 0.045850 at the old 480x640):
env -u LD_LIBRARY_PATH .venv/bin/python -u own_GOD.py -d test -w openrss_god \
    > result/log_god_test.txt 2>&1

# Modality ablations (same model, same forward path — input resolution + label camera differ
# per modality; see the GOD adapter section above). Expected-mIoU pins are STALE pending the
# rerun batch; pre-change values were 0.043331 / 0.035589 for context.
env -u LD_LIBRARY_PATH .venv/bin/python -u own_GOD.py -d test -w openrss_god_rgbonly \
    --mask_modality rgb_only \
    > result/log_god_test_rgbonly.txt 2>&1            # now runs at pylon-native 1080x1440 + pylon labels

env -u LD_LIBRARY_PATH .venv/bin/python -u own_GOD.py -d test -w openrss_god_thermalonly \
    --mask_modality thermal_only \
    > result/log_god_test_thermalonly.txt 2>&1        # still thermal-native 512x640 + LWIR labels

# Per-class IoU vs training/eval class-overlap analysis (builds a 22x22 confusion matrix
# in-memory from cached predictions; no GPU):
env -u LD_LIBRARY_PATH .venv/bin/python scripts/god_class_overlap.py
# Writes: docs/GOD_OVERLAP.md

# Per-frame 3-row x 4-col grid overlays (CPU; no GPU needed):
.venv/bin/python scripts/god_grid_overlays.py
# Writes: result/Pred/overlays_GOD_grid/<seq>_<idx>.png
#     row 1: RGB | thermal           | GT | prediction (full RGB+T)
#     row 2: RGB | thermal mask (0)  | GT | prediction (RGB-only)
#     row 3: RGB mask (0) | thermal  | GT | prediction (thermal-only)
# The thermal cells show the raw uint8 single-channel input the model receives
# (not a jet-colormapped version).
```

### 3. BASEPROD (Bardenas, OmniUnet's dataset, 950 frames)

```bash
# Default (raw class names, training-prompt template "a pohot of "). Now runs at BASEPROD
# native 720x1280 with the corrected point grid; expected-mIoU pin is STALE pending the rerun
# batch (pre-change fg-only mIoU was 0.0227, collapse onto Bedrock+Vegetation).
env -u LD_LIBRARY_PATH .venv/bin/python -u own_BASEPROD.py -w openrss_baseprod \
    > result/log_baseprod.txt 2>&1

# Optional: same train-test-mismatch A/B as MFNet — degrades to 0.95% incl Void / 0.76% fg-only:
OPENRSS_CLIP_PROMPT="a photo of " env -u LD_LIBRARY_PATH .venv/bin/python -u own_BASEPROD.py \
    -w openrss_baseprod_photofix > result/log_baseprod_photofix.txt 2>&1
```

### 4. Where to find everything

| Output                                  | Path                                                                                    |
| --------------------------------------- | --------------------------------------------------------------------------------------- |
| MFNet per-frame predictions (palette)   | `result/Pred/tovs/get_palette_MF/Pred_<run>_<frame>.png`                                |
| GOD per-frame predictions (palette)     | `result/Pred/tovs/get_palette_GOD/Pred_openrss_god[_rgbonly\|_thermalonly]_<seq>_<idx>.png` |
| BASEPROD per-frame predictions          | `result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod[_photofix]_<ts>.png`            |
| GOD 3×4 grid overlays                   | `result/Pred/overlays_GOD_grid/<seq>_<idx>.png`                                         |
| MFNet 3×4 grid overlays                 | `result/Pred/overlays_MFNet_grid/<frame>.png`                                           |
| Eval logs (full stdout per run)         | `result/log_<run>.txt`                                                                  |

All overlays have a 22-pixel black caption bar above each panel naming what it is (e.g. `RGB`,
`RGB + prediction`, or for the ablation variant `RGB + pred (RGB-only)`).
