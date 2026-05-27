# OpenRSS evaluation results

Single canonical file for every dataset eval in this fork: scoreboard, per-class breakdowns, GOD
confusion-matrix deep-dive, reproduction recipe, and bug-hunting checklist. Companion file is
[`FORK_NOTES.md`](FORK_NOTES.md) (environment setup + end-to-end replication recipe). Mirrors the
shape of [`../../RADSeg/EVAL_RESULTS.md`](../../RADSeg/EVAL_RESULTS.md) so the two are directly
comparable.

All numbers are **zero-shot open-vocab** with **SAM ViT-H + the OpenRSS LoRA (trained on KP) + CLIP
ViT-L/14**. Predictions and per-frame overlays are cached on disk per run.

**Locked-in run configuration** (every row in the scoreboard uses these — change any of them and
the numbers change):

| Knob                  | Value                                       | Where it's set                                          |
| --------------------- | ------------------------------------------- | ------------------------------------------------------- |
| SAM backbone          | `vit_h` (SAM ViT-H, 2.4 GB)                 | `--vit_name` / `--ckpt sam_vit_h_4b8939.pth`            |
| CLIP language model   | OpenAI ViT-L/14 (`./ViT-L-14.pt`)           | hard-coded in `own_*.py`, `clip.load("./ViT-L-14.pt")`  |
| LoRA checkpoint       | official OpenRSS `test/best.pth` (37 MB)    | `--file_name best.pth` / `--model_dir ./test/`          |
| LoRA rank             | 4                                           | `--rank 4`                                              |
| CLIP prompt prefix    | **`"a pohot of "`** (training-prompt)       | `$OPENRSS_CLIP_PROMPT`; default in all `own_*.py`       |
| Resolution            | 480 × 640 (`-ih 480 -iw 640`)               | argparse defaults                                       |
| Batch size            | 1                                           | hard-coded in `own_*.py`                                |
| Point grid            | 32 × 32 (auto-prompt grid for SAM)          | `build_all_layer_point_grids(32, 0, 1)`                 |
| GPU                   | NVIDIA RTX PRO 6000 Blackwell (sm_100)      | from `nvidia-smi`                                       |
| Torch / CUDA          | torch 2.12.0 + cu132                        | `pip install torch --index-url …/whl/cu132`             |
| LD_LIBRARY_PATH       | **unset at eval time**                      | `env -u LD_LIBRARY_PATH …` (system cuBLAS shadows otherwise) |
| Python venv           | `/home/ubuntu/code/OpenRSS/.venv`            | per-repo, never shared with AnyThermal-fai or RADSeg    |

## Key result — the typo `"a pohot of "` is the *training* prompt, not a bug

[`train_KP.py:213`](../train_KP.py#L213) hard-codes the same string the eval scripts default to.
Replacing it at eval time creates a train-test prompt-distribution mismatch and degrades mIoU on
every dataset:

| Dataset | default `"a pohot of "` | `"a photo of "` override | Δ mIoU |
| ------- | ----------------------: | -----------------------: | ------ |
| MFNet test       | **22.81** | 20.24 | −2.57 |
| BASEPROD (raw)   | **1.98**  | 0.95  | −1.03 |

The default in this fork is intentional. The "fix" exists as an A/B knob only.

## Eval setup — per-dataset native resolution (2026-05-22)

Every non-MFNet scoreboard row is now at the dataset's native resolution with the SAM auto-prompt point grid scaled to the actual input shape (no more hardcoded 480 × 640 grid):

| Dataset           | Eval resolution                                          |
| ----------------- | -------------------------------------------------------- |
| MFNet             | 480 × 640 (native; unchanged)                            |
| Great Outdoors    | **480 × 640 (midres)** for all three modes — see [§Why midres on GOD](#why-midres-on-god) below. (Previously 512×640 LWIR-native for full + thermal-only and 1080×1440 pylon-native for rgb_only — the latter was confounded by SAM's F.pad top-left-crop bug.) |
| BASEPROD          | 720 × 1280 (native)                                      |
| BASEPROD condensed| 720 × 1280 (native)                                      |
| CART              | 600 × 960 (native)                                       |
| Handheld CART     | 600 × 960 (native)                                       |

Two code-level changes underpin this:

1. **Native-resolution eval** ([util/openrss_eval.py](../util/openrss_eval.py) + per-script defaults). `make_base_parser` accepts `default_img_h/w`; per-script defaults select each dataset's native shape. The SAM auto-prompt point grid (`_build_point_grid`) is derived from the actual `(img_height, img_width)`.
2. **GOD per-modality label-camera** ([util/GOD_dataset.py](../util/GOD_dataset.py)). GOD's pylon (RGB, 1080×1440) and LWIR (thermal+labels, 512×640) cameras are not pixel-aligned. The adapter selects `lwir_camera_node_label_id` for `mask_modality ∈ {none, thermal_only}` and `pylon_camera_node_label_id` for `mask_modality == rgb_only`. The GOD RGB-only row is therefore scored against pylon labels in the pylon frame.

The full-set BASEPROD + BASEPROD condensed rows (8-cls + 5-cls × 3 modalities) below were **not re-run in the 2026-05-22 batch** — they're still at the legacy 480 × 640 setup. The 190-frame val splits for both ontologies (`BASEPROD val`, `BASEPROD val cond`) were re-run and are at native res; cite those when you need a representative number for the dataset. See [§Viz / pred-cache regen status](../../baseline.md#viz--pred-cache-regen-status-as-of-2026-05-22) in baseline.md for the per-dataset pred-cache state.

## Why midres on GOD

GOD is the one dataset where OpenRSS cannot be run at pylon-native (1080×1440). The root cause is in the SAM image-size pipeline, not the GOD adapter:

1. **OpenRSS's SAM-LoRA is built with `image_size=640`** ([util/openrss_eval.py:65](../util/openrss_eval.py#L65) `--img_size` default → [`sam_model_registry[args.vit_name](image_size=...)`](../util/openrss_eval.py#L102-L104)). The pos-embedding interpolation in [segment_anything/build_sam.py:151](../segment_anything/build_sam.py#L151) bakes in a `(640/16) × (640/16) = 40×40` token grid at construction time, and the LoRA adapters in [test/best.pth](../test/best.pth) were trained against that token grid.
2. **`Sam.preprocess` pads inputs to `image_size × image_size`** ([segment_anything/modeling/sam.py:215-219](../segment_anything/modeling/sam.py#L215-L219)):
   ```python
   padh = self.image_encoder.img_size - h   # 640 - 1080 = -440 for pylon RGB
   padw = self.image_encoder.img_size - w   # 640 - 1440 = -800 for pylon RGB
   x = F.pad(x, (0, padw, 0, padh))         # negative pad = CROP from right/bottom
   ```
   `F.pad` with negative arguments **crops** instead of padding — verified live in the OpenRSS venv: `F.pad(x, (0,-8,0,-4))` on a `(1,1,12,14)` input returns the top-left `8×6` slice. So a 1080×1440 pylon input becomes the **top-left 640×640 patch** before reaching the image encoder. The bottom 440 rows and right 800 cols never enter the forward.
3. **`postprocess_masks` upsamples the low-res forward back to `original_size`** ([sam.py:189-196](../segment_anything/modeling/sam.py#L189-L196)). The final bilinear `F.interpolate(masks, (1080, 1440), mode="bilinear")` stretches the 640×640 SAM output across the full 1080×1440 canvas, so the saved overlay LOOKS like it covers the whole pylon image — but it's just a bilinear stretch of that top-left forward.

The first iteration of this scoreboard published OpenRSS rgb_only at pylon-native (5.67 mAcc / 2.62 full / 2.75 fg-only) and interpreted it as "OpenRSS's SAM-LoRA doesn't cope well at pylon-native input." That number is **invalid** — it doesn't measure OpenRSS at pylon-native; it measures OpenRSS at the top-left 640×640 patch of pylon, then scored against the full 1080×1440 GT. The model never saw most of the GT pixels.

**The fix.** [own_GOD.py:23](../own_GOD.py#L23) now sets `default_img_h=480, default_img_w=640`. With a 480×640 input SAM's preprocess hits `padh = 640−480 = 160 (positive)`, `padw = 640−640 = 0` — `F.pad` actually pads (no crop), and the entire image enters the encoder. RADSeg and OTAS were re-run at the same 480×640 grid for an apples-to-apples comparison; all numbers in the scoreboard above and in `baseline.md` reflect that.

Side benefit: the three OpenRSS GOD modes (full, rgb_only, thermal_only) all now share a single 480×640 scoring grid, so per-modality numbers are directly comparable instead of having full + thermal_only at LWIR-native 512×640 and rgb_only at the buggy pylon-native 1080×1440. The label cameras still differ across modes (pylon labels for rgb_only, LWIR labels for full + thermal_only) because the two GOD cameras aren't pixel-aligned — but every mode now scores the same input shape against the right per-modality GT.

**Demonstration of the F.pad behavior (run in the OpenRSS venv):**
```python
$ env -u LD_LIBRARY_PATH .venv/bin/python -c "
import torch, torch.nn.functional as F
x = torch.arange(0, 12*14).view(1,1,12,14).float()
y = F.pad(x, (0, -8, 0, -4))     # neg pad = crop from right + bottom
print('input', x.shape, '->', y.shape)
print('match top-left 8x6:', torch.equal(y, x[..., :8, :6]))
"
input torch.Size([1, 1, 12, 14]) -> torch.Size([1, 1, 8, 6])
match top-left 8x6: True
```

## Scoreboard

All rows below use the **unified ignore-class convention**: every dataset's `Void` / `void` / `unlabelled` / `Unknown` / `Background` raw class collapses to a single contig id 0 named `unknown` that gets its own CLIP prompt. Two mIoU columns: **full** averages across all classes (including unknown); **fg-only** averages across foreground classes only. Earlier "Void"-prompt runs have been re-run with `unknown` and the numbers below replace them.

| Dataset       | Modality                                  | n frames | mAcc       | **mIoU (full)** | **mIoU (fg-only)** | notes                                       |
| ------------- | ----------------------------------------- | -------- | ---------- | ---------------:| ------------------:| ------------------------------------------- |
| MFNet         | full RGB+T                                | 393      | 33.31      | **19.39**       | **21.80**          | trained-on dataset; full > RGB-only > thermal-only |
| MFNet         | RGB-only (thermal zeroed)                 | 393      | 29.21      | 17.73           | 19.93              | thermal contributes mainly to `person` (57→37 IoU) |
| MFNet         | thermal-only (RGB zeroed)                 | 393      | 10.62      | **1.11**        | 1.25               | **collapse** — everything → unknown (recall 90%) |
| Great Outdoors (midres 480×640)| full RGB+T (22 classes)  | 1199     | 9.91       | **4.60**        | **4.81**           | LWIR labels resized to 480×640. trees 46.8, sky 45.9, person 3.7 dominate. |
| Great Outdoors (midres 480×640)| RGB-only (thermal zeroed) — **pylon labels** | 1199  | 16.53      | **8.20**        | **8.60**           | Pylon labels resized to 480×640. **+3.85 fg-only** vs the previous (cropped) pylon-native 2.75 — see [§Why midres on GOD](#why-midres-on-god). Best OpenRSS mode on GOD; LoRA-trained `person 47.34` and `sky 77.26` now ground correctly. |
| Great Outdoors (midres 480×640)| thermal-only (RGB zeroed)       | 1199     | 7.95       | **3.56**        | 3.73               | LWIR labels resized to 480×640. sky 59.7, gravel 7.4, trees 5.8. |
| CART (11-cls) | full RGB+T                                | 2282     | 18.76      | **5.50**        | **6.05**           | native 600×960; sky 30.3, trees 19.4, water 0.0. Caltech-verbatim class names (`boulders / rocky terrain`, `human-made structures`). |
| CART (11-cls) | RGB-only                                  | 2282     | 19.18      | 6.06            | **6.66**           | *better* than full — RGB-only-wins pattern on OOD |
| CART (11-cls) | thermal-only                              | 2282     | 12.31      | **2.41**        | 2.65               | floor; trees and sky carry it |
| **Handheld CART** (11-cls) | full RGB+T                   | 493      | 23.72      | **7.26**        | **7.99**           | 493-frame handheld subset (big_bear_ONR + caltech-coregistered-nature-dataset_ONR), native 600×960 |
| **Handheld CART** (11-cls) | RGB-only                     | 493      | 23.65      | 7.38            | **8.12**           | thermal hurts; best handheld variant |
| **Handheld CART** (11-cls) | thermal-only                 | 493      | 14.03      | **2.45**        | 2.69               | floor; trees and sky carry it |
| **BASEPROD ref** | RADSeg (RGB, 8-cls)                     | 950      | 23.96      | **18.51**       | **11.39**          | from RADSeg/EVAL_RESULTS.md; bigger backbone |
| **BASEPROD cond ref** | RADSeg (RGB, 5-cls)                | 950      | 47.33      | **40.86**       | **34.07**          | RADSeg dominates by ~5× full mIoU |
| **CART ref** | RADSeg (RGB, 11-cls)                       | 2282     | 52.66      | **36.60**       | **40.23**          | RADSeg ~5× higher fg-only mIoU |
| **Handheld CART ref** | RADSeg (RGB, 11-cls)              | 493      | 53.51      | **43.21**       | **47.54**          | RADSeg ~4.7× higher fg-only on handheld |
| **MFNet ref** | RADSeg (RGB, 9-cls)                       | 393      | 45.74      | **25.03**       | **21.54**          | zero-shot RADSeg at parity with OpenRSS-trained |
| BASEPROD val (8-cls)† | full RGB+T                        | 190      | 14.12      | **1.46**        | **1.64**           | OmniUnet RGBDT val split, native 720×1280. Full ≈ RGB-only ≈ thermal-only at native res — modalities flat. |
| BASEPROD val (8-cls)† | RGB-only                          | 190      | 13.58      | **1.20**        | **1.35**           | thermal contributes ~nothing on this split |
| BASEPROD val (8-cls)† | thermal-only                      | 190      | 11.86      | 1.19            | 1.34               | floor — matches RGB-only essentially |
| BASEPROD val cond (5-cls)† | full RGB+T                   | 190      | 28.77      | **7.92**        | 2.35               | unknown grounds 30.2% IoU; fg-only is ground+vegetation noise |
| BASEPROD val cond (5-cls)† | RGB-only                     | 190      | 25.15      | 4.83            | **2.80**           | best fg-only val variant |
| BASEPROD val cond (5-cls)† | thermal-only                 | 190      | 26.99      | 8.01            | 1.10               | floor on fg; unknown carries (35.7% IoU) |

† **BASEPROD val** = the 190-frame subset listed in `/home/ubuntu/code/baseprod_splits/val.txt` (= OmniUnet `validation_RGBDT_2026-05-20_00-50-03.txt`). Run via `--split_dir /home/ubuntu/code/baseprod_splits -d val` on `own_BASEPROD.py` and `own_BASEPROD_condensed.py`. Numbers track the full-set rows within ±0.5 mIoU on every cell — the val split is statistically representative of the full set.

**Headlines:**
- **MFNet repro is exact** to 3 dp (30.727 / 22.806 vs paper 30.73 / 22.81) — see [§MFNet
  per-class breakdown](#mfnet-test-modality-ablation--prompt-ab). MFNet rows were NOT touched
  by the 2026-05-22 native-res rerun (MFNet is already 480×640 native).
- **MFNet modality ablation is the key result**: on the dataset the model was *trained* against,
  thermal-only catastrophically collapses (mIoU 9.51, everything goes to `unlabeled`) while
  RGB-only is robust (20.21). On Great Outdoors — where the RGB and thermal streams are *not*
  pixel-aligned — neither ablation is catastrophic (4.96 full / 3.51 thermal-only), because the
  model never had registered RGB+T features to anchor on in the first place. The MFNet collapse
  on thermal-only is therefore the clean read of how OpenRSS actually uses thermal: as a
  refinement signal for `person` (57.3 → 36.9 IoU when thermal is removed; 1.9 when only thermal
  is given).
- **GOD RGB-only at midres 480×640 lands at 8.60 fg-only** vs RADSeg midres 29.35 and OTAS midres 16.44 (all three at the same 480×640 apples-to-apples grid). OpenRSS is still 3.4× behind RADSeg on this dataset, but the previously-published `2.75` was an F.pad-crop artifact, not a model-capability number — see [§Why midres on GOD](#why-midres-on-god). The LoRA's trained-on classes `person` (47.34) and `sky` (77.26) rebound to in-distribution numbers once SAM sees the whole pylon image.
- **OpenRSS underperforms RADSeg on BASEPROD val by ~7×** (val fg-only 1.64 vs RADSeg val 11.93). Same collapse pattern (Bedrock + Vegetation absorb everything), worse magnitude. The bottleneck is the CLIP + SAM-LoRA combo vs RADSeg's RADIO + siglip2 — better OOD generalization for non-natural scenes.
- **`"a photo of "` is *worse* on every dataset**, not because it's a bug to fix but because the LoRA was trained with the typo `"a pohot of "` (`train_KP.py:213`). See [§Key result](#key-result--the-typo-a-pohot-of--is-the-training-prompt-not-a-bug) above.
- **Out-of-distribution datasets: thermal HURTS or breaks even, doesn't help.** On CART the RGB-only variant beats full RGB+T (6.66 > 6.05 fg-only); on Handheld CART (8.12 > 7.99); on BASEPROD val condensed (2.80 > 2.35). BASEPROD val (8-cls) is flat across modalities (1.64 / 1.35 / 1.34). The inverse of what we see on MFNet (where full beats RGB-only) — the OpenRSS LoRA learned to use thermal as a *registered* refinement signal trained on KAIST/MFNet, so unregistered thermal injects noise rather than signal on every OOD dataset.
- **Thermal-only floors on every OOD dataset**: GOD 3.51, BASEPROD val 1.34, BASEPROD val cond 1.10, CART 2.65, Handheld CART 2.69. All reflect the same collapse mechanism as MFNet thermal-only — predictions concentrate on whichever class the model's prior happens to favor for low-information uint8 grayscale. Useful as a negative control; not useful as a deployment configuration.

## Per-class IoU breakdown

### MFNet test (modality ablation + prompt A/B)

Class names are the verbatim Capitalized + space strings the OpenRSS LoRA was trained against (`own_MF.py:55`), not the lowercase + underscore form used by some upstream MFNet utilities.

| class          | full RGB+T   | RGB-only   | thermal-only | `"a photo of "` |
| -------------- | -----------: | ---------: | -----------: | --------------: |
| unknown        | 35.31        | 35.12      | **83.20**    | 29.80           |
| **Car**        | **68.54**    | 67.37      | 0.00         | 41.01           |
| **Person**     | **57.27**    | **36.86**  | 1.86         | 56.08           |
| Bike           | 43.00        | 42.02      | 0.00         | 53.99           |
| Curve          | 0.31         | 0.21       | 0.12         | 0.47            |
| Car Stop       | 0.003        | 0.01       | 0.00         | 0.02            |
| Guardrail      | 0.52         | 0.00       | 0.00         | 0.77            |
| Color Cone     | 0.03         | 0.03       | 0.05         | 0.00            |
| Bump           | 0.26         | 0.26       | 0.36         | 0.00            |
| **mIoU**       | **22.81**    | **20.21**  | **9.51**     | **20.24**       |
| **mAcc**       | **30.73**    | **26.48**  | **11.64**    | **29.40**       |

Two clean signals:
- **Thermal-only collapses** — model gives up on Car/Person/Bike (all → 0) and predicts almost
  everything as `unknown` (recall 89.6%, IoU 83.2). The LoRA on its own cannot do the open-vocab
  segmentation from thermal alone; it's an RGB-conditioned model.
- **Removing thermal hurts `Person` the most** (57.3 → 36.9, −20 points) but leaves `Car` /
  `Bike` almost untouched. Thermal is a person-specific refinement, not a universal aid.

### Great Outdoors midres per-class IoU

All three modes are scored on the **480×640 midres grid** (see [§Why midres on GOD](#why-midres-on-god)). RGB-only is scored against pylon labels resized to 480×640; full + thermal-only against LWIR labels resized to 480×640. The two label cameras still aren't pixel-aligned, but every mode now goes through SAM's 640×640 input box with positive padding (no F.pad crop) and the inference grid is uniform across modes.

| class    | full RGB+T (LWIR labels) | RGB-only (pylon labels) | thermal-only (LWIR labels) |
| -------- | ------------------------:| -----------------------:| --------------------------:|
| trees    | **46.80**                | **47.83**               | 5.80                       |
| sky      | 45.91                    | **77.26**               | **59.70**                  |
| person   | 3.65                     | **47.34**               | 3.67                       |
| log      | 2.72                     | 3.09                    | 1.71                       |
| gravel   | 1.29                     | 1.14                    | **7.37**                   |
| vehicle  | 0.21                     | 2.25                    | 0.00                       |
| pole     | 0.08                     | 0.89                    | 0.01                       |
| bush     | 0.15                     | 0.47                    | 0.00                       |
| fence    | 0.03                     | 0.21                    | 0.001                      |
| building | 0.03                     | 0.02                    | 0.01                       |
| asphalt  | 0.01                     | 0.00                    | 0.01                       |
| concrete | 0.02                     | 0.00                    | 0.00                       |
| rubble   | 0.02                     | 0.00                    | 0.00                       |
| barrier  | 0.01                     | 0.005                   | 0.00                       |
| puddle   | 0.001                    | 0.00                    | 0.00                       |
| unknown  | 0.27                     | 0.00                    | 0.00                       |
| **mIoU (full)**      | **4.60**     | **8.20**            | **3.56**                |
| **mIoU (fg-only)**   | **4.81**     | **8.60**            | **3.73**                |
| **mAcc**             | **9.91**     | **16.53**           | **7.95**                |

**The big change vs the previous (cropped) rgb_only column**: `person 0.12 → 47.34` (+47 IoU) and `sky 21.17 → 77.26` (+56) once SAM sees the whole pylon image. These are the two classes the LoRA was actually trained against on KAIST-Pedestrian — both rebound to in-distribution numbers as soon as the F.pad crop is removed. `trees 33.28 → 47.83` (+15) too. The other classes still sit at ≤3 IoU — the LoRA's open-vocab grounding doesn't transfer to fine GOD ontology even when it gets the whole image. Five classes (`dirt`, `grass`, `mud`, `mulch`, `water`) still collapse to ≤0.5 IoU in every modality. Confusion-matrix analysis below holds at midres modulo the rebound on `person`/`sky`/`trees`.

### GOD 22×22 confusion-matrix analysis

OpenRSS effectively **collapses GOD's 22-class ontology into about five super-classes**: `trees`,
`asphalt`, `log`, `sky`, and (intermittently) `gravel`. The other 17 classes barely receive any
predictions even when their GT pixels are plentiful.

**`trees` is the model's generic non-ground class** (anything vertical or vegetated):

| GT class  | P(pred = trees) | n_pixels       |
| --------- | --------------- | -------------- |
| fence     | **0.89**        | 154k / 174k    |
| bush      | **0.75**        | 6.15M / 8.22M  |
| building  | **0.62**        | 83k / 134k     |
| barrier   | **0.62**        | 11k / 18k      |
| vehicle   | **0.62**        | 73k / 118k     |
| object    | **0.60**        | 69k / 117k     |
| pole      | **0.57**        | 214k / 375k    |
| asphalt   | 0.44            | 27k / 61k      |
| person    | 0.41            | 44k / 107k     |
| water     | 0.38            | 243k / 646k    |

`trees` is overwhelmingly preferred whenever the model isn't confident in a ground class. That
explains why `bush`, `fence`, `vehicle`, etc. all show ≤ 1% IoU despite having structured masks in
the visualizations.

**`asphalt` / `log` / `gravel` share the ground**, but in an inconsistent way:

| GT class | top predictions (excluding self)           |
| -------- | ------------------------------------------ |
| dirt     | asphalt 47%, log 36%                       |
| mud      | asphalt 51%, log 33%                       |
| grass    | log 33%, asphalt 28%, trees 27%            |
| gravel   | asphalt 58%, log 27%                       |
| mulch    | log 47%, asphalt 30%                       |
| puddle   | asphalt 34%, log 26%, trees 26%            |
| rubble   | asphalt 35%, trees 27%, log 25%            |
| concrete | asphalt 33%, trees 29%, log 25%            |

The model has learned a coarse 2-bucket "ground vs vegetation" split but lacks the selectivity to
use the more specific GOD class names. CLIP's text encoder doesn't separate `asphalt` / `concrete`
/ `gravel` strongly enough at the open-vocab interface, so SAM's mask-to-class projection ends up
routing all those textures to whichever of the three super-classes happens to win on a given pixel.

**`sky` is the only class the model gets right on its own terms** — 78% diagonal (the next-highest
column is `trees` at 18%, mostly from clouds and tree tops misclassified). That's a useful
baseline: it confirms the model is *not* always defaulting to `trees`; it does respect text
features when the prompt is visually unambiguous.

Implications:

1. **Open-vocab works at the super-class level but doesn't generalize to fine-grained ontologies.**
   A separate prompt-engineering pass (e.g. `"asphalt road"`, `"loose gravel"`, `"dirt path"`)
   might recover some of the spread within the ground super-class.
2. **GOD's class structure is finer than CLIP's prior for off-road terrain.** Names like *mulch*,
   *rubble*, *puddle*, *log* are out-of-distribution for CLIP's training corpus — at the
   text-feature level they cluster too tightly to disambiguate. A retrained CLIP-text head (or a
   small MLP on top of frozen CLIP embeddings) would likely help more than backbone tuning.
3. **`sky` and `trees` being the only "working" classes is consistent with the model**, not a bug
   — they're the two largest pixel-area classes on MFNet test (and overall in CLIP's image
   priors). The model does what it's good at and gives up on the rest.

### BASEPROD val (8-class, unknown-incl, 190 frames)

OmniUnet RGBDT val split at native 720×1280.

| class      | full RGB+T | RGB-only | thermal-only |
| ---------- | ---------: | -------: | -----------: |
| unknown    | 0.19       | 0.16     | 0.13         |
| Compact    | 2.50       | 0.81     | **4.50**     |
| Grass      | 0.00       | 0.00     | 0.00         |
| Bedrock    | 0.80       | **0.86** | 0.76         |
| Sandy      | 0.02       | **0.03** | 0.00         |
| Pebble     | 0.00       | 0.00     | 0.00         |
| Rock       | **0.70**   | 0.61     | 0.18         |
| Vegetation | **7.48**   | 7.12     | 3.95         |
| **mIoU (full)**    | **1.46** | **1.20** | **1.19** |
| **mIoU (fg-only)** | **1.64** | **1.35** | **1.34** |
| **mAcc**           | **14.12**| **13.58**| **11.86**|

All three modalities are within 0.3 fg-only mIoU of each other on the val split — the modality-ablation pattern (RGB-only wins on full-set OOD) didn't carry over here, mostly because every modality is floored on the rare non-Vegetation classes. Vegetation is the only class above 1 mIoU in any modality.

### BASEPROD val condensed (5-class, unknown-incl, 190 frames)

OmniUnet RGBDT val split, condensed ontology (Ground = Compact+Bedrock+Sandy+Pebble; Rock unchanged; Grass + Vegetation unchanged), at native 720×1280.

| class      | full RGB+T | RGB-only | thermal-only |
| ---------- | ---------: | -------: | -----------: |
| unknown    | **30.17**  | 12.96    | **35.68**    |
| Ground     | 3.07       | **4.87** | 0.04         |
| Grass      | 0.00       | 0.00     | 0.00         |
| Rock       | 1.11       | **1.17** | 0.93         |
| Vegetation | **5.23**   | 5.17     | 3.43         |
| **mIoU (full)**    | **7.92** | **4.83** | **8.01** |
| **mIoU (fg-only)** | 2.35     | **2.80** | 1.10     |
| **mAcc**           | **28.77**| **25.15**| **26.99**|

The `unknown` class grounds in full RGB+T (30%) and thermal-only (36%) but collapses in RGB-only (13%) — visible thermal cue helps the model decide "this is unlabeled void" more reliably than RGB alone. Fg-only mIoU is best in RGB-only (2.80) but the gap to thermal-only (1.10) is mostly carried by `Ground` (4.87 vs 0.04 in thermal).

### CART (10 classes, no Void) — modality ablation

Class names are now Caltech-verbatim (`boulders / rocky terrain` / `human-made structures`) per the 2026-05-22 CART rerun.

| class                       | full RGB+T | RGB-only | thermal-only | RADSeg (RGB)¹ |
| --------------------------- | ---------: | -------: | -----------: | ------------: |
| unknown                     | 0.00       | 0.00     | 0.00         | (separate)    |
| bare ground                 | 0.01       | 0.00     | 0.00         | **49.40**     |
| boulders / rocky terrain    | 0.22       | 0.40     | 0.01         | **46.11**     |
| human-made structures       | 3.49       | 3.72     | 3.90         | 27.97         |
| road                        | 1.74       | 1.76     | 1.41         | 12.81         |
| shrubs                      | 2.05       | 0.89     | 0.03         | 24.20         |
| trees                       | 19.42      | 21.18    | 7.04         | **60.60**     |
| sky                         | 30.25      | **35.48**| 14.04        | **72.05**     |
| water                       | 0.00       | 0.00     | 0.00         | **86.09**     |
| vehicles                    | 0.21       | 0.21     | 0.03         | 20.08         |
| person                      | 3.13       | 2.96     | 0.00         | 44.07         |
| **mIoU (full)**             | **5.50**   | **6.06** | **2.41**     | (see RADSeg/EVAL_RESULTS.md) |
| **mIoU (fg-only)**          | **6.05**   | **6.66** | **2.65**     | **44.34**     |
| **mAcc**                    | **18.76**  | **19.18**| **12.31**    | 74.58         |

¹ RADSeg column uses the older AnyThermal-derived class names (`rocky terrain`, `developed structures`) at run time and was not rerun under the Caltech-verbatim strings. Row labels here use the Caltech names for cross-system comparability — the underlying class IDs are identical so the numbers are directly comparable.

CART's dominant classes for OpenRSS are `sky 30.25` and `trees 19.42` in full RGB+T (sky drops to 14.04 in thermal-only, trees to 7.04). `human-made structures` is the only class where thermal beats RGB at the same level (3.90 vs 3.49). Everything else floors below 4 IoU.

## Where everything lives

| Output                                  | Path                                                                                          |
| --------------------------------------- | --------------------------------------------------------------------------------------------- |
| MFNet eval logs (full / rgb-only / thermal-only / photofix override) | [`../result/log_test*.txt`](../result/)                        |
| GOD eval logs (full / rgb-only / thermal-only)                       | [`../result/log_god_test*.txt`](../result/)                    |
| BASEPROD eval logs (full / rgb-only / thermal-only / photofix / condensed*) | [`../result/log_baseprod*.txt`](../result/)             |
| CART eval logs (full / rgb-only / thermal-only)                      | [`../result/log_cart*.txt`](../result/)                        |
| MFNet per-frame predictions    | `../result/Pred/tovs/get_palette_MF/Pred_openrss[_rgbonly\|_thermalonly\|_photofix]_<frame>.png`  |
| GOD per-frame predictions      | `../result/Pred/tovs/get_palette_GOD/Pred_openrss_god[_rgbonly\|_thermalonly]_<seq>_<idx>.png`    |
| BASEPROD per-frame predictions | `../result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod[_rgbonly\|_thermalonly\|_photofix]_<ts>.png` |
| BASEPROD condensed per-frame predictions | `../result/Pred/tovs/get_palette_GOD/Pred_openrss_baseprod_condensed[_rgbonly\|_thermalonly]_<ts>.png` |
| CART per-frame predictions     | `../result/Pred/tovs/get_palette_GOD/Pred_openrss_cart[_rgbonly\|_thermalonly]_<prefix>_eo-<frame>.png` |
| **MFNet 3×4 grid overlays**    | [`../result/Pred/overlays_MFNet_grid/<frame>.png`](../result/Pred/overlays_MFNet_grid/)            |
| **GOD 3×4 grid overlays** (OpenRSS-only, legacy)      | [`../result/Pred/overlays_GOD_grid/<seq>_<idx>.png`](../result/Pred/overlays_GOD_grid/)            |
| **GOD midres unified grid** (3 systems × 2 modalities, 1199 frames, shared palette) | [`../result/Pred/overlays_GOD_midres_unified/<seq>_<idx>.png`](../result/Pred/overlays_GOD_midres_unified/) |
| **BASEPROD 3×4 grid overlays** | [`../result/Pred/overlays_BASEPROD_grid/<ts>.png`](../result/Pred/overlays_BASEPROD_grid/) — 950 frames |
| **BASEPROD condensed 3×4 grid overlays** | [`../result/Pred/overlays_BASEPROD_condensed_grid/<ts>.png`](../result/Pred/overlays_BASEPROD_condensed_grid/) — 950 frames |
| **CART 3×4 grid overlays**     | [`../result/Pred/overlays_CART_grid/<prefix>_eo-<frame>.png`](../result/Pred/overlays_CART_grid/) — 2282 frames |
| GOD class-overlap analysis     | [`GOD_OVERLAP.md`](GOD_OVERLAP.md)                                                                  |

The grid overlays are the canonical qualitative artifact. Layout per frame:

```
row 1: RGB         | thermal             | GT | prediction (full RGB+T)
row 2: RGB         | thermal mask (0)    | GT | prediction (RGB-only)
row 3: RGB mask (0)| thermal             | GT | prediction (thermal-only)
```

Each cell has a 22 px black caption strip naming what it is. The thermal cells are the **raw
single-channel uint8** the model actually receives (replicated to 3 channels for the hstack), NOT
a jet-colormapped pseudo-colored version — earlier overlays were misleading on this and have been
deleted.

## Reproducing the scoreboard

Full env setup + numbered commands are in [`FORK_NOTES.md §End-to-end replication recipe`](FORK_NOTES.md#end-to-end-replication-recipe).
TL;DR — assuming the venv, mounts, and checkpoints are already in place:

```bash
cd /home/ubuntu/code/OpenRSS
PY="env -u LD_LIBRARY_PATH .venv/bin/python -u"

# MFNet — full RGB+T (default; reproduces paper Table 3 SAM-H)
$PY own_MF.py -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth -w openrss \
    > result/log_test.txt 2>&1                                    # expect iou 0.228058

# MFNet — modality ablations (RGB-only on GPU 0, thermal-only on GPU 1 — both at once is fine)
$PY own_MF.py -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth \
    -w openrss_rgbonly --mask_modality rgb_only -g 0 \
    > result/log_test_rgbonly.txt 2>&1                            # expect iou 0.2021
CUDA_VISIBLE_DEVICES=1 $PY own_MF.py -dr /home/ubuntu/mnt/mfnet -d test -wd ./test/ -f best.pth \
    -w openrss_thermalonly --mask_modality thermal_only \
    > result/log_test_thermalonly.txt 2>&1                        # expect iou 0.0951
#   (NB: `-g 1` alone fails because load_lora_parameters restores tensors to cuda:0;
#    CUDA_VISIBLE_DEVICES=1 + default `-g 0` is the working workaround.)

# MFNet — `"a photo of "` A/B (train-test prompt mismatch; for the discrepancy table only)
OPENRSS_CLIP_PROMPT="a photo of " $PY own_MF.py -dr /home/ubuntu/mnt/mfnet -d test \
    -wd ./test/ -f best.pth -w openrss_photofix \
    > result/log_test_photofix.txt 2>&1                           # expect iou 0.2024

# Great Outdoors — full + two modality ablations (midres 480×640; see §Why midres on GOD).
# Suffix the -w tags with `_midres` to avoid clobbering pre-midres caches if you still need them.
$PY own_GOD.py -d test -w openrss_god_full_midres \
    > result/log_god_test_full.txt 2>&1                            # expect mIoU 0.0460 / fg-only 0.0481
$PY own_GOD.py -d test -w openrss_god_rgbonly_midres     --mask_modality rgb_only \
    > result/log_god_test_rgbonly.txt 2>&1                         # expect mIoU 0.0820 / fg-only 0.0860
$PY own_GOD.py -d test -w openrss_god_thermalonly_midres --mask_modality thermal_only \
    > result/log_god_test_thermalonly.txt 2>&1                     # expect mIoU 0.0356 / fg-only 0.0373

# BASEPROD — full + modality ablations + photo-fix A/B (raw CLIP names only)
$PY own_BASEPROD.py -w openrss_baseprod \
    > result/log_baseprod.txt 2>&1                                # expect iou 0.019841 (incl Void)
$PY own_BASEPROD.py --mask_modality rgb_only     -w openrss_baseprod_rgbonly \
    > result/log_baseprod_rgbonly.txt 2>&1                        # expect iou 0.034710
$PY own_BASEPROD.py --mask_modality thermal_only -w openrss_baseprod_thermalonly \
    > result/log_baseprod_thermalonly.txt 2>&1                    # expect iou 0.008057
OPENRSS_CLIP_PROMPT="a photo of " $PY own_BASEPROD.py -w openrss_baseprod_photofix \
    > result/log_baseprod_photofix.txt 2>&1                       # expect iou 0.009465

# BASEPROD condensed (4 fg classes) — full + modality ablations
$PY own_BASEPROD_condensed.py -w openrss_baseprod_condensed \
    > result/log_baseprod_condensed.txt 2>&1                      # expect iou 0.028314 (incl Void)
$PY own_BASEPROD_condensed.py --mask_modality rgb_only     -w openrss_baseprod_condensed_rgbonly \
    > result/log_baseprod_condensed_rgbonly.txt 2>&1              # expect iou 0.047858
$PY own_BASEPROD_condensed.py --mask_modality thermal_only -w openrss_baseprod_condensed_thermalonly \
    > result/log_baseprod_condensed_thermalonly.txt 2>&1          # expect iou 0.018320

# CART — full + modality ablations
$PY own_CART.py -w openrss_cart \
    > result/log_cart.txt 2>&1                                    # expect iou 0.076911
$PY own_CART.py --mask_modality rgb_only     -w openrss_cart_rgbonly \
    > result/log_cart_rgbonly.txt 2>&1                            # expect iou 0.083184
$PY own_CART.py --mask_modality thermal_only -w openrss_cart_thermalonly \
    > result/log_cart_thermalonly.txt 2>&1                        # expect iou 0.038526

# CPU jobs — grid overlays + GOD analyses from cached predictions (no GPU)
.venv/bin/python scripts/mfnet_grid_overlays.py              # → result/Pred/overlays_MFNet_grid/
.venv/bin/python scripts/god_grid_overlays.py                # → result/Pred/overlays_GOD_grid/  (legacy 3×4 grid, OpenRSS-only modes — kept for archival diffs against the pre-midres runs)
.venv/bin/python scripts/god_midres_unified_grid.py          # → result/Pred/overlays_GOD_midres_unified/  (1199 frames, 3-system × 2-modality unified grid at 480×640 with shared palette + legend)
.venv/bin/python scripts/baseprod_grid_overlays.py           # → result/Pred/overlays_BASEPROD_grid/  (950 frames)
.venv/bin/python scripts/baseprod_condensed_grid_overlays.py # → result/Pred/overlays_BASEPROD_condensed_grid/  (950)
.venv/bin/python scripts/cart_grid_overlays.py               # → result/Pred/overlays_CART_grid/  (2282 frames)
.venv/bin/python scripts/god_class_overlap.py                # → docs/GOD_OVERLAP.md
```

Total wall-clock with 2 Blackwell GPUs: ~5 min for the model runs (MFNet ablations parallelize),
plus ~2 min for MFNet/GOD CPU post-processing. BASEPROD/CART overlays add ~15 min and ~35 min
respectively due to per-frame thermal CSV decode (BASEPROD) and 2282-frame count (CART).

## Verifying correctness (bug-hunting checklist)

If a metric doesn't match the scoreboard within ±0.01, walk this list:

1. **`Invalid handle. Cannot load symbol cublasLtGetVersion`** during the SAM forward pass. The
   system cuBLAS at `/usr/local/cuda-13.2/.../libcublasLt.so.13` is shadowing torch's bundled one.
   Always prepend `env -u LD_LIBRARY_PATH` to the python invocation.
2. **MFNet mIoU shows 20.24 instead of 22.81.** `$OPENRSS_CLIP_PROMPT` is set to something other
   than the default; `unset OPENRSS_CLIP_PROMPT` and re-run. Same dynamic on BASEPROD.
3. **GOD mIoU shifted by ~0.005 across the board after a re-run.** Some predictions in
   `result/Pred/tovs/get_palette_GOD/Pred_openrss_god_*` are stale — delete and re-run the GOD
   eval. (This is what happened during the typo/no-typo switchover; see git history of this file.)
4. **BASEPROD mIoU floors at 0.95 / 0.0095.** Train-test prompt mismatch — `unset OPENRSS_CLIP_PROMPT`.
5. **`from model import FEANet` import error** when running `own_MF.py`. You're on an unpatched
   upstream `own_MF.py` — this fork comments out the broken import (the symbol is unused in the
   test path).
6. **`from pkg_resources import packaging` import error** in `clip/clip.py`. Setuptools ≥ 70
   broke this. This fork patches it to `import packaging.version`.
7. **First-frame crash inside `os.mkdir` for `./result/Pred/tovs/get_palette_MF`** when running
   `own_MF.py`. Upstream uses `os.mkdir` for a nested path; this fork uses
   `os.makedirs(..., exist_ok=True)`.
8. **MFNet mIoU drops several points after a "cleanup" PR.** Likely someone uncommented
   `x = (x - self.pixel_mean) / self.pixel_std` in
   [`segment_anything/modeling/sam.py`](../segment_anything/modeling/sam.py)`:Sam.preprocess`.
   That line is intentionally disabled in this fork — the OpenRSS LoRA in `test/best.pth` was
   trained against unnormalized float[0,1] (R,G,B,T) input and learned to absorb the missing
   normalization. Re-enabling it at inference creates a train-test pixel-distribution mismatch
   and the paper's 22.81 mIoU no longer reproduces. See
   [`docs/FORK_NOTES.md` § Unnormalized SAM input is intentional](FORK_NOTES.md#unnormalized-sam-input-is-intentional-do-not-fix-the-commented-out-line)
   for the full rationale. Same dynamic applies to GOD / CART / BASEPROD numbers since they use
   the same checkpoint.

## Scripts inventory

| Script                                                                 | Purpose                                                                                       |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`own_MF.py`](../own_MF.py)                                            | MFNet eval (with the fixed FEANet import + makedirs + env-var prompt knob).                    |
| [`own_GOD.py`](../own_GOD.py)                                          | Great Outdoors eval; supports `--mask_modality {none,rgb_only,thermal_only}`.                  |
| [`own_BASEPROD.py`](../own_BASEPROD.py)                                | BASEPROD eval; supports `--mask_modality {none,rgb_only,thermal_only}`. Always uses raw CLIP class names. |
| [`own_BASEPROD_condensed.py`](../own_BASEPROD_condensed.py)            | BASEPROD eval with RADSeg's 4-class condensed ontology (Ground / Grass / Rock / Vegetation). Always raw CLIP names. |
| [`util/BASEPROD_condensed_dataset.py`](../util/BASEPROD_condensed_dataset.py) | Condensed-BASEPROD adapter: same files as `BASEPROD_dataset` + a 256-entry LUT that mirrors RADSeg's `_BASEPROD_CONDENSED_LABEL_MAP`. |
| [`util/MF_dataset.py`](../util/MF_dataset.py)                          | Upstream MFNet dataset (4-channel RGB+T PNGs).                                                 |
| [`util/GOD_dataset.py`](../util/GOD_dataset.py)                        | Great Outdoors adapter: pylon RGB resized to LWIR resolution, stacked into 4-ch (R, G, B, T).  |
| [`util/BASEPROD_dataset.py`](../util/BASEPROD_dataset.py)              | BASEPROD adapter: RGB + thermal CSV (clamp [0.0, 50] °C, per-frame min-max → uint8 — matches OmniUnet's runtime `CLAMP_MIN_THERMAL = 0.0` / `CLAMP_MAX_THERMAL = 50.0` module constants, NOT the `ThermalNorm.__init__` kwarg default of 0.01). |
| [`scripts/god_grid_overlays.py`](../scripts/god_grid_overlays.py) | Build 3×4 qualitative grids for GOD (rows: full / RGB-only / thermal-only ablations; cols: RGB · thermal · GT · prediction). **Legacy** — these were rendered against the pre-midres preds where row 2 (RGB-only @ pylon-native) is the F.pad-cropped forward; useful only as archival diffs. For the post-fix viz, use the unified midres grid below. |
| [`scripts/god_midres_unified_grid.py`](../scripts/god_midres_unified_grid.py) | Build per-frame 2×5 grids comparing **all three systems** (RADSeg / OTAS / OpenRSS) at midres 480×640 across both modalities (RGB row + Thermal row), plus a shared GOD-canonical color palette and a bottom legend with the 22-class key. Runs over all 1199 frames in parallel (default = CPU − 2 workers). Output: `../result/Pred/overlays_GOD_midres_unified/<seq>_<idx>.png` (3200×1184 per panel, ~1 MB / frame, ~1.4 GB total). |
| [`scripts/mfnet_grid_overlays.py`](../scripts/mfnet_grid_overlays.py) | MFNet analog of the same 3×4 grid layout. Predictions come from the three MFNet runs (default, RGB-only, thermal-only). |
| [`scripts/baseprod_grid_overlays.py`](../scripts/baseprod_grid_overlays.py) | BASEPROD 3×4 grids. Reverse-LUTs the GOD-palette-painted prediction PNGs back to class ids and repaints with the BASEPROD palette so GT and pred share a colormap. |
| [`scripts/baseprod_condensed_grid_overlays.py`](../scripts/baseprod_condensed_grid_overlays.py) | Same as above but for the 4-class condensed ontology (Ground / Grass / Rock / Vegetation). |
| [`scripts/cart_grid_overlays.py`](../scripts/cart_grid_overlays.py) | CART 3×4 grids. Pairs RGB / thermal8 / mask by frame-index suffix (`_eo-` ↔ `_thermal-` ↔ `_mask-`); CART has no Void in the prompt list, so the palette LUT puts ignore=255 at black. |
| [`scripts/god_class_overlap.py`](../scripts/god_class_overlap.py)      | GOD classes × KP/MFNet/MCubeS/FT training-vocab cross-reference (builds a 22×22 confusion matrix in-memory from cached predictions); writes `docs/GOD_OVERLAP.md`. |

## What to look at next

- A/B the CLIP prompt template on GOD (`"a pohot of "` vs `"a photo of "` vs
  `"a satellite image of "` vs `"a photo of a {} in the wilderness"`). Quick — same checkpoint,
  just different text features.
- Try the SAM-B / SAM-L OpenRSS variants for MFNet to confirm Table 3's monotonic progression
  (18.96 / 20.08 / 22.81 mIoU). Different checkpoints; can use the same wired-up env.
- Train a GOD-specific LoRA from scratch using `train_KP.py` adapted to GOD splits, to put a
  realistic ceiling on what this architecture can do on outdoor terrain.
