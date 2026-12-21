# 📊 Evaluation — Morocco Flora AI (Moroccan 750 ensemble)

**Authors: Hamza Oulbayyad and Rida Bargach.**

This document reports the current held-out evaluation of the Moroccan
750-species ensemble, the calibration behind its blend weights and
display temperature, indicative checks of the Global 4,001 model, and
earlier independent small tests run on **2026-12-14** with the previous
blend. It explains what these tests do and do not prove, and defines the
protocol for a fully independent held-out evaluation.

> **Bottom line.** With the current blend (**0.194 ConvNeXt-Tiny /
> 0.806 EfficientNetV2-B0**), the Moroccan 750 ensemble scores
> **Top-1 92.43% / Top-5 98.45% on a 13,334-image held-out set**. The
> blend weights and display temperature (T = 0.564) were fitted by grid
> search minimising log-loss on a separate 12,705-image calibration set
> (12,705 + 13,334 = the 26,039-image validation split). **Caveat:** that
> held-out set comes from the same validation source used for checkpoint
> selection, so it is **not fully independent**, and the per-image split
> means near-duplicate photos may cross it — the figures may still be
> optimistic for field photos. The Global 4,001 model has only
> indicative checks: 63.0% Top-1 / 75.5% Top-5 on 400 reference photos
> and 40.0% / 57.1% on 35 Wikimedia photos. Earlier 97%+ figures are a
> data-leakage artifact and must not be claimed (§2.2). A frozen,
> observation-level test set (protocol in §7) is still needed. Full
> training documentation: [TRAINING.md](TRAINING.md).

---

## 1. System under test

- **Models** (Hugging Face `ECOzero/morocco-flora-750-models`):
  - `convnext_morocco_750_inf.keras` — ConvNeXt-Tiny, 114.12 MB,
    28,396,878 parameters, input 224×224×3, output 750.
  - `effnetv2_morocco_750_inf.keras` — EfficientNetV2-B0, 28.48 MB,
    6,880,062 parameters, input 224×224×3, output 750.
  - Output dimension verified to match `class_names_morocco_750.json`
    (750 entries); `species_info_morocco_750.csv` also has exactly
    750 rows.
- **Pipeline** replicated exactly from `app.py`: EXIF transpose, RGB,
  resize 224×224, `float32` pixels with no `/255` (models contain their
  own rescaling/augmentation layers), 4-view TTA (original, mirrored,
  center crop, mirrored center crop; weights 0.30/0.25/0.25/0.20),
  probability blend `0.194 · ConvNeXt + 0.806 · EfficientNetV2`,
  OOD check on the raw blended probabilities, then temperature scaling
  (T = 0.564) applied only to the displayed confidences.
- **Environment:** TensorFlow CPU 2.16.2, models loaded with
  `compile=False`, one at a time.
- The Global 4,001 model was **not** evaluated in the 2026-12-14 tests;
  only the existence of its files on Hugging Face was verified
  (`best_effnetv2_4001_inference.keras`, 125.83 MB;
  `class_names_4001.json` with exactly 4,001 classes;
  `reference_urls_4001.json`; `species_info_4001.csv`). Indicative
  checks of that model are reported in §2.4.

### Confidence display: raw OOD check first, then temperature scaling

The app originally applied temperature sharpening, `log(p) / 0.477`,
before displaying confidence and before the OOD check. This inflated
displayed confidence without changing the ranking — e.g. thyme raw
confidence 0.135 was displayed as 60.1%, carob raw 0.168 as 78.1% — and
weakened OOD rejection. That old temperature (0.477) had itself been
fitted on a contaminated evaluation set (see §2.2, leakage history).

The current app separates the two steps:

1. **OOD check on the raw blended probabilities** (0.194 ConvNeXt /
   0.806 EfficientNetV2), before any temperature scaling:

```text
is_ood = (raw_max < 0.08) or (normalized_entropy > 0.45 and raw_max < 0.15)
```

2. **Temperature scaling for display only**, with **T = 0.564**, fitted
   together with the blend weights by grid search minimising log-loss
   on the 12,705-image calibration set (§2.3). It changes the displayed
   Top-5 confidences, not their ranking, and it no longer affects OOD
   rejection.

Test 2 (§4) compares the old sharpened rule with the raw-probability
rule; it was run with the previous blend, so its exact percentages are
historical, while the raw-first ordering it motivated is retained.

---

## 2. Validation, calibration, and held-out evaluation

Training-time figures are from the authors' notebook
`Train_EfficientNetV2_1600.ipynb`, reviewed 2026-12-14; details in
[TRAINING.md](TRAINING.md). The calibration and held-out results in
§2.3 supersede the training-time blend figures as the headline result.

**Dataset and split.** **172,842 images** over 750 species:
**172,624 valid JPEG images + 218 converted files** after sanitization.
Deterministic stratified 85/15 per-class split, seed 42:
**146,803 train / 26,039 validation** (146,803 + 26,039 = 172,842),
batch 128, NVIDIA A100. There was no separate test set at training time;
the validation split was used for checkpoint selection. That same
validation source was later divided into a 12,705-image calibration set
and a 13,334-image held-out set (§2.3) — which is why the held-out
result is not fully independent.

### 2.1 Training-time validation results (history)

Ensemble validation with TTA on the full 26,039-image validation split,
as recorded at training time with earlier blends. These figures are kept
as labelled history; the current headline is §2.3.

| Model | Val Top-1 | Val Top-3 | Val Top-5 |
|---|---|---|---|
| EfficientNetV2-B0 alone | **89.68%** | 96.22% | 97.59% |
| ConvNeXt-Tiny alone | 81.64% | 91.04% | 93.55% |
| Ensemble 50/50 | 89.58% | — | **97.76%** |
| Ensemble 0.40 EffNet + 0.60 ConvNeXt | 88.85% | — | 97.62% |

ConvNeXt-Tiny training (ImageNet init, head warmup 2 epochs then
14-epoch full fine-tune, AdamW, label smoothing 0.1, dropout 0.35)
peaked at 81.24% validation Top-1 (epoch 12) while training accuracy
reached ≈99.3% — a clear overfitting gap. The EfficientNetV2 training
log is not in the notebook and remains to be published.

**Caveats.** (i) The split is per image, not per observation, so
near-duplicate photos of the same plant may appear in both train and
validation, inflating these numbers relative to unseen field photos —
consistent with the harder external test in §4 (10/12). (ii) Validation
drove checkpoint selection, so it is not a pristine test set.
(iii) The blend deployed at the time of these tests favoured the weaker
model (see the leakage history in §2.2); on this split 50/50 and
EfficientNetV2 alone did as well or better. The blend has since been
re-fitted by calibration (§2.3) to 0.194 ConvNeXt / 0.806
EfficientNetV2, favouring the stronger model.

### 2.2 ⚠️ Leakage: the notebook's 97%+ figures are invalid

Later notebook cells report 97.37% Top-1 (23,199 images) and 97.32%
"isolated validation". The 97.37% set was constructed by taking **every
7th image from the full dataset shards**, so most of it consists of
training images; the score reflects memorization, not generalization.
That contaminated set was used to fit the blend weight
(`w_cnx = 0.664`, deployed as 0.662) and the confidence temperature
(0.478, deployed as 0.477 until that old sharpening was removed on
2026-12-14; the current T = 0.564 display scaling in §1/§2.3 is a
separate, later calibration applied only after the raw OOD check). A 384×384
experiment in the notebook (ensemble 96.91% Top-1, not deployed) carries
the same caveat. **No 97%+ figure should be quoted for this project.**
The old blend weights and old temperature above are retained in this
section only as leakage history; neither is deployed any more. The
honest headline is the calibrated held-out result in §2.3, with its
caveats.

### 2.3 Current blend: calibration and held-out evaluation

- **Calibration set: 12,705 images.** The ensemble blend weights and
  the display temperature were fitted on this set by **grid search
  minimising log-loss**, giving **0.194 ConvNeXt-Tiny /
  0.806 EfficientNetV2-B0** and **T = 0.564** (display only, after the
  raw-probability OOD check; §1).
- **Held-out set: 13,334 images.** Evaluated with that calibrated
  blend, the ensemble scores **Top-1 92.43%** and **Top-5 98.45%**.
- The two sets together account for the 26,039-image validation split
  (12,705 + 13,334 = 26,039), so calibration and held-out evaluation
  used disjoint parts of that split.
- **Caveat — not fully independent.** The held-out images come from the
  same validation source that was used for checkpoint selection during
  training, and the original split is per image rather than per
  observation, so near-duplicate photos may cross it. The 92.43% /
  98.45% figures are therefore the best current estimate, not a
  pristine independent-test result; §7 defines the fully independent
  protocol still needed.

### 2.4 Global 4,001 model — indicative checks only

| Check | Images | Top-1 | Top-5 |
|---|---|---|---|
| Reference photos | 400 | 63.0% | 75.5% |
| Wikimedia photos | 35 | 40.0% | 57.1% |

These are **indicative** checks, not a representative held-out
evaluation: the reference-photo set may not reflect field photos, and
the Wikimedia set is very small (35 images). No headline accuracy
should be quoted for the Global 4,001 model until it has its own
stratified held-out evaluation (§7, item 8).

---

## 3. Test 1 — Reference photos (8 species, 2026-12-14, previous blend)

**Method.** For 8 recognizable species, the `reference_image_url` photo
from `species_info_morocco_750.csv` was classified with the ensemble
pipeline as deployed on 2026-12-14 — that is, with the previous blend
(see §2.2) and the old temperature sharpening for the displayed
percentages. These results are historical and do not measure the
current 0.194 / 0.806 blend.

**Result: ensemble Top-1 7/8, Top-5 8/8.**
EfficientNetV2 alone Top-1 7/8; ConvNeXt alone Top-1 6/8 (the ensemble
rescued carob, which ConvNeXt alone missed).

| True species | Ensemble Top-1 (sharpened %) | True rank |
|---|---|---|
| *Sideroxylon spinosum* (argan) | ✅ *Sideroxylon spinosum* 98.61% | 1 |
| *Olea europaea* (olive) | ❌ *Fraxinus angustifolia* 44.95% | 3 (8.63%) |
| *Salvia rosmarinus* (rosemary) | ✅ *Salvia rosmarinus* 98.97% | 1 |
| *Thymus saturejoides* (thyme) | ✅ *Thymus saturejoides* 60.08% (raw 13.5%) | 1 |
| *Mentha spicata* (mint) | ✅ *Mentha spicata* 98.51% | 1 |
| *Lavandula multifida* (lavender) | ✅ *Lavandula multifida* 98.70% | 1 |
| *Opuntia ficus-indica* (prickly pear) | ✅ *Opuntia ficus-indica* 93.82% | 1 |
| *Ceratonia siliqua* (carob) | ✅ *Ceratonia siliqua* 78.09% (raw 16.8%) | 1 |

**Caveat.** Reference photos come from the same iNaturalist/Wikimedia
pool the dataset was reportedly built from, so they may overlap training
data. This test only verifies that the models, class list, and pipeline
are wired correctly — it says little about generalization.

The 4 user-submitted images in `training_corrections/` were also run
(true labels unknown): Top-1 predictions were *Lamarckia aurea* (raw
8.5%), *Artemisia verlotiorum* (raw 14.4%), *Clematis flammula* (raw
55.0%), and *Euphorbia officinarum* (raw 92.2%).

---

## 4. Test 2 — New Wikimedia Commons photos (12 plants + 6 non-plants, 2026-12-14, previous blend)

**Method.** 12 plant photos and 6 non-plant photos were taken from
Wikimedia Commons (CC BY / CC BY-SA / CC0; source page and license
recorded per image in the test results). None of the plant photos is the
`reference_image_url` for its species in the CSV. Species were chosen to
be common and recognizable and verified to be in the 750 class list; two
different olive photos were included to retest the Test-1 miss. The
pipeline ran **without** temperature sharpening and with the previous
blend (see §2.2). The current app likewise applies its OOD check to raw
probabilities before any temperature scaling (§1), but with the
calibrated 0.194 / 0.806 blend, so the exact percentages below are
historical.

### 4.1 Plant results

**Ensemble Top-1 10/12, Top-5 10/12.**
EfficientNetV2 alone Top-1 9/12; ConvNeXt alone Top-1 10/12.

| True species | Ensemble Top-1 (raw %) | True rank | OOD-flagged? |
|---|---|---|---|
| *Olea europaea* (branch, immature olives) | ✅ *Olea europaea* 42.05% | 1 | No |
| *Olea europaea* (whole tree) | ✅ *Olea europaea* 47.94% | 1 | No |
| *Sideroxylon spinosum* (argan) | ✅ *Sideroxylon spinosum* 95.96% | 1 | No |
| *Ficus carica* (fig) | ✅ *Ficus carica* 97.04% | 1 | No |
| *Punica granatum* (pomegranate) | ✅ *Punica granatum* 79.87% | 1 | No |
| *Phoenix dactylifera* (date palm) | ❌ *Vitis vinifera* 8.49% | 8 (1.77%) | **Yes** |
| *Nerium oleander* (oleander) | ✅ *Nerium oleander* 78.39% | 1 | No |
| *Mentha spicata* (mint) | ✅ *Mentha spicata* 50.51% | 1 | No |
| *Salvia rosmarinus* (rosemary) | ✅ *Salvia rosmarinus* 92.73% | 1 | No |
| *Opuntia ficus-indica* (prickly pear) | ❌ *Opuntia bergeriana* 64.79% | 7 (0.16%) | No |
| *Ceratonia siliqua* (carob) | ✅ *Ceratonia siliqua* 83.01% | 1 | No |
| *Lavandula dentata* (lavender) | ✅ *Lavandula dentata* 87.87% | 1 | No |

**Olive is not a general failure:** both new olive photos rank first
(42.05% and 47.94%). The Test-1 miss was specific to that small
reference photo. Note EfficientNetV2 alone still missed the first olive
photo (*Acacia saligna*, 28.11%); ConvNeXt rescued it — evidence the
ensemble helps.

### 4.2 Non-plant (OOD) results

| Image | Top-1 prediction (raw %) | Normalized entropy | New rule | Old sharpened rule |
|---|---|---|---|---|
| Cat on grass | *Papaver atlanticum* 1.74% | 0.931 | ✅ Rejected | Rejected (10.26%) |
| Car | *Ailanthus altissima* 4.32% | 0.889 | ✅ Rejected | Rejected (24.92%) |
| Building (Kelaa M'Gouna) | *Ailanthus altissima* 27.69% | 0.632 | ❌ **Passes** | Passes (88.12%) |
| Laptop (landscape wallpaper) | *Asplenium ceterach* 7.46% | 0.870 | ✅ Rejected | ❌ Passes (60.07%) |
| Pizza (basil leaves) | *Solanum villosum* 3.93% | 0.899 | ✅ Rejected | Rejected (27.26%) |
| Living-room interior | *Aloe arborescens* 2.12% | 0.902 | ✅ Rejected | Rejected (10.25%) |

**The raw-probability rule rejects 5/6 non-plants; the old sharpened
pipeline rejected 4/6** and presented the laptop and building as
confident identifications (60.07% and 88.12% displayed). Checking OOD
on raw probabilities — as the current app does, before its T = 0.564
display scaling — is a clear improvement in rejection.

### 4.3 Threshold analysis

- Raw top-confidence ranges: plants 0.085–0.970, non-plants
  0.017–0.277. They overlap only because of the building photo
  (ConvNeXt alone gave it *Ailanthus altissima* at 37.61%).
- The main gate `raw_max < 0.08` alone rejects 5/6 non-plants and 0/12
  plants in this test. Raising it to 0.10–0.25 still rejects 5/6
  non-plants but starts losing true plants; 0.30 would catch the
  building but would also reject genuinely uncertain correct plants
  (Test 1 had correct Top-1 results at raw 0.135 and 0.168).
- The entropy clause (`entropy > 0.45 and raw_max < 0.15`) added no
  non-plant rejections here and caused the only false plant rejection
  (date palm — although that prediction was wrong anyway, so flagging
  it was the safe outcome).
- **Recommendation:** keep `raw_max < 0.08` for now. Consider dropping
  the entropy clause, or narrowing it to `entropy > 0.60 and
  raw_max < 0.30` (which would also catch the building), only after
  measuring on a larger OOD set (20+ non-plants and 20+ hard plants).
  Since the app offers "show closest match anyway", a false OOD flag is
  softer than a confident false identification.

---

## 5. Known failure modes (from the 2026-12-14 tests, previous blend)

1. **Congeneric confusion (most dangerous).** The prickly-pear photo was
   confidently classified as *Opuntia bergeriana* (64.79%) with
   *O. stricta* second (20.10%); the true *O. ficus-indica* ranked 7th
   at 0.16%. Both models agreed, so OOD does not flag it. The same
   species was correct in Test 1, so this is photo-dependent (pads
   without clear fruit/flower). Look-alike species within a genus need
   targeted training data and per-genus error analysis.
2. **Fruit-only / partial close-ups.** The date-palm photo (unripe green
   date cluster, no fronds or trunk) produced a flat distribution
   (normalized entropy 0.716, true species rank 8) and was OOD-flagged —
   wrong, but flagged: the safe failure mode. Users should be guided to
   photograph leaves plus flowers/fruit.
3. **Non-plant false positives.** A building facade passed as
   *Ailanthus altissima* at 27.69% raw confidence. No confidence
   threshold separates this case from uncertain true plants; a dedicated
   plant/non-plant gate or a larger OOD calibration set is needed.
4. **Low raw confidence on correct answers.** Several correct Top-1
   results have modest raw confidence (olive 42–48%, mint 50.51%, thyme
   13.5% in Test 1), consistent with a hard 750-class problem. Displayed
   percentages are now temperature-scaled (T = 0.564, fitted on the
   calibration set, §2.3) after the raw OOD check; they should still be
   read as model scores, not as guarantees for any single photo.

## 6. What these tests do not prove

- They do **not** estimate accuracy across all 750 species: 20 plant
  photos of common species cannot represent rare or look-alike classes.
- Test 1 photos may overlap training data; Test 2 photos are curated
  Commons images, which may differ from user phone photos in quality,
  framing, and organ coverage.
- The Global 4,001 model has only the indicative checks in §2.4; the
  geo-prior, multi-organ fusion, Grad-CAM quality, search, and the
  العشاب floating assistant were not evaluated.
- The 13,334-image held-out set (§2.3) comes from the checkpoint-
  selection validation source, so it is not fully independent; the
  underlying split is per image, and the EfficientNetV2 training log,
  dataset source/query, and per-species counts are still unpublished
  (see [TRAINING.md](TRAINING.md)). Earlier 97%+ claims are explained —
  and invalidated — by the leakage analysis in §2.2.
- Tests 1–2 (§3–§4) used the previous blend; they document failure
  modes and the OOD-rule change, not current-blend accuracy.

---

## 7. Protocol for a proper held-out evaluation

To turn this project from "works on examples" into "measured accuracy",
run the following with the original training data and publish the results
in this file:

1. **Freeze a test set before any further training.** Stratified by
   species: ideally ≥10 images per species for the 750 model (≥7,500
   images), sampled so that no image, and no near-duplicate of an image
   (same observation/photo series), appears in training or validation.
   Record the source of every test image (iNaturalist observation ID or
   URL) and its license.
2. **Split by observation, not by image**, when a species has multiple
   photos of the same individual plant, to prevent leakage. Document the
   split method, seed, and per-class counts for train/validation/test.
3. **Report, for each single model and for the ensemble** (with the exact
   deployed TTA/blend): Top-1 and Top-5 accuracy overall, macro-averaged
   per-class Top-1, and accuracy broken down by images-per-species band
   (e.g. <20, 20–50, >50 training images) to expose rare-class weakness.
4. **Confusion analysis:** publish the 30 most frequent confusion pairs
   (true → predicted) with counts, and per-genus accuracy for genera with
   several species in the list (e.g. *Opuntia*, *Acacia*, *Lavandula*,
   *Mentha*, *Thymus*).
5. **OOD set:** ≥100 non-plant images (animals, vehicles, buildings,
   interiors, food, people, screenshots) plus ≥100 hard plant images
   (blurry, fruit-only, bark-only, species outside the 750). Report
   rejection rate at the deployed thresholds and a threshold sweep
   (raw_max from 0.03 to 0.30) so the operating point is chosen from
   data, not from 6 images.
6. **Calibration:** reliability diagram / expected calibration error on
   the independent test set. The current blend weights and temperature
   (T = 0.564) were fitted by grid search on log-loss over the
   12,705-image calibration set (§2.3); re-check them, without refitting
   on the test set, once an independent test set exists.
7. **Ablations:** ensemble vs. single models, TTA on/off, geo-prior
   on/off, multi-organ fusion vs. single photo — each on the same test
   set, so every heuristic in `app.py` is justified by a number.
8. **Repeat for the Global 4,001 model** with its own stratified test
   set before quoting any accuracy for it.
9. **Publish artifacts:** evaluation script, test-set manifest (IDs/URLs
   + labels), and raw predictions (CSV/JSON) in this repository so anyone
   can reproduce the numbers.

Until this protocol is run, the honest summary of this project's measured
performance is: **Top-1 92.43% / Top-5 98.45% on a 13,334-image
held-out set** with the calibrated 0.194 / 0.806 blend (§2.3) —
explicitly limited by that set's checkpoint-selection validation source,
so not fully independent — plus indicative Global 4,001 checks (§2.4)
and two small historical external tests with the previous blend
(7/8 and 10/12 Top-1, §3–§4).
