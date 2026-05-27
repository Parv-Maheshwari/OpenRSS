# GOD per-class IoU vs training/eval class overlap

OpenRSS trains its LoRA on the KP dataset (20-class Cityscapes-style ontology),
then evaluates zero-shot on MFNet / MCubeS / FT (each with its own CLIP prompts).
For each GOD class we tag whether the training/eval vocabularies contain a
similar-meaning class, then sort by our measured GOD IoU.

| GOD class | IoU | recall | px share | KP (train) | MFNet | MCubeS | FT |
| --------- | ---:| ------:| --------:| ---------- | ----- | ------ | -- |
| **— TRAINED (exact) —** | | | | | | | |
| sky | 45.91 | 77.82 | 3.57% | sky:exact | — | — | sky:exact |
| person | 3.65 | 14.27 | 0.03% | person:exact | Person:exact | person:exact | person:exact |
| pole | 0.08 | 3.80 | 0.10% | pole:exact | — | pole:exact | pole:exact |
| building | 0.03 | 6.09 | 0.04% | building:exact | — | building:exact | building:exact |
| fence | 0.03 | 0.21 | 0.05% | fence:exact | Guardrail:near | — | fence:exact |
| unknown | 0.00 | 0.00 | 0.17% | Background:exact | Background:exact | Background:exact | Background:exact |
| **— TRAINED (near-synonym) —** | | | | | | | |
| trees | 46.75 | 61.03 | 44.42% | vegetation:near | — | — | vegetation:near |
| gravel | 1.29 | 2.01 | 3.62% | road:near | — | road:near | road:near |
| vehicle | 0.21 | 0.76 | 0.03% | car:near | Car:near | car:near | car:near |
| bush | 0.15 | 0.26 | 2.23% | vegetation:near | — | — | vegetation:near |
| concrete | 0.02 | 0.07 | 0.00% | sidewalk:near | — | wall:near | ground_sidewalk:near |
| asphalt | 0.01 | 13.59 | 0.02% | road:near | — | road:near | road:near |
| barrier | 0.01 | 0.01 | 0.00% | wall:near | Guardrail:near | wall:near | curb:near |
| dirt | 0.00 | 0.00 | 10.08% | terrain:near | — | terrain:near | terrain:near |
| grass | 0.00 | 0.00 | 33.26% | vegetation:near | — | terrain:near | vegetation:near |
| **— eval-only analogue —** | | | | | | | |
| mud | 0.00 | 0.00 | 0.01% | — | — | terrain:near | terrain:near |
| **— novel —** | | | | | | | |
| log | 2.72 | 36.49 | 1.65% | — | — | — | — |
| rubble | 0.02 | 1.07 | 0.00% | — | — | — | — |
| puddle | 0.00 | 0.01 | 0.00% | — | — | — | — |
| mulch | 0.00 | 0.00 | 0.51% | — | — | — | — |
| water | 0.00 | 0.00 | 0.18% | — | — | — | — |
| object | 0.00 | 0.00 | 0.03% | — | — | — | — |

## Mean IoU by coverage tier

| tier | n classes | mean IoU | mean px share |
| ---- | ---------:| --------:| -------------:|
| TRAINED (exact) | 6 | 8.28 | 0.66% |
| TRAINED (near-synonym) | 9 | 5.38 | 10.41% |
| eval-only analogue | 1 | 0.00 | 0.01% |
| novel | 6 | 0.46 | 0.40% |

## Interpretation

**Aggregate level — the "common classes win" hunch is directionally right.**
Mean IoU on classes with a KP training-vocab analogue (exact or near) is ~6–8%;
on the 6 novel classes (`log`, `rubble`, `puddle`, `mulch`, `water`, `object`) it
is 0.46% — ~10× lower. So having the word in the training vocabulary is a
real signal.

**Per class — the story breaks twice, and that's where the actual insight is.**

1. `person`, `vehicle`, `pole`, `building`, `fence` all have **exact** training
   analogues in KP (and three of the four MFNet/MCubeS/FT eval ontologies),
   and they all flatline below 4% IoU. Training-vocab presence is **necessary
   but not sufficient**.
2. `log` (no analogue in any of the four ontologies) scores **2.72% IoU**, beating
   `pole` / `building` / `fence` despite zero training-vocab match. CLIP's
   web-scale text prior covers "log" well enough that the open-vocab path
   delivers some signal even with no OpenRSS-side training.

**Pixel area is also not the explanation.** `grass` has the second-largest
pixel share (33% of all GT pixels) and a perfectly valid KP near-synonym
(`vegetation`), but scores 0.00 — the model routes those pixels to `trees`,
`log`, and `asphalt`. `sky` has only 3.6% of GT pixels and wins (45.9% IoU).

**What actually predicts performance** is the conjunction of three things:
training-vocab match × visual similarity to the training distribution × class
being a large, spatially coherent region. `trees` / `sky` win on all three
(in-vocab + co-occur frequently in KP urban driving + giant uniform regions).
`person` / `car` lose on the second and third — small, scarce in GOD, and the
off-road visual distribution plus the missing RGB↔LWIR calibration
disproportionately hurts small objects.

**Practical takeaways:**
- The open-vocab claim is real but coarse — it works at the super-class level
  ("vegetation", "sky", "ground") and degrades sharply for fine-grained terrain
  vocabulary.
- The fastest improvement on GOD is probably *not* a new LoRA. It's better
  prompt engineering (`"asphalt road"`, `"loose gravel"`, `"dirt path"`,
  `"tall grass"`) to widen CLIP's text-feature spread within the "ground" and
  "vegetation" super-classes.
- For genuinely novel classes (`mud`, `puddle`, `mulch`, `rubble`) the model
  has nothing to attach to. A small dataset-specific fine-tune of either the
  CLIP text head or the SAM LoRA is the only realistic path.
