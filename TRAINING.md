# 🎓 Training Documentation — Morocco Flora AI

**Authors: Hamza Oulbayyad and Rida Bargach.**

This document records how the Morocco Flora AI models were trained, based
on the authors' training notebook (`Train_EfficientNetV2_1600.ipynb`,
reviewed 2026-12-14). Figures below are taken from notebook cell outputs,
not from memory. Items still marked `TODO` are not documented in that
notebook. See [EVALUATION.md](EVALUATION.md) for how these training-time
numbers should — and should not — be interpreted, including an important
data-leakage finding that invalidates the highest numbers in the notebook.

Models covered:

| Model | Artifact | Architecture | Classes |
|---|---|---|---|
| Moroccan ensemble A | `convnext_morocco_750_inf.keras` (114.12 MB, 28,396,878 params) | ConvNeXt-Tiny | 750 |
| Moroccan ensemble B | `effnetv2_morocco_750_inf.keras` (28.48 MB, 6,880,062 params) | EfficientNetV2-B0 | 750 |
| Global model | `best_effnetv2_4001_inference.keras` (125.83 MB) | EfficientNetV2 | 4,001 |
| Earlier model (reference) | `best_species_1600_inference.keras` | MobileNetV2, 192×192 input, 4.31M params | 1,600 |
| Earlier model (reference) | `best_effnetv2_1600_inference.keras` | EfficientNetV2-B0, 224×224 input, 7.97M params | 1,600 |

---

## 1. Dataset (Moroccan 750)

### 1.1 Staging and sanitization (from notebook outputs)

- The dataset was staged as tar shards: `morocco_reused_base.tar` plus
  `morocco_shard_01.tar` … `morocco_shard_08.tar`.
- Extraction produced **172,842 images**.
- A sanitization pass reported **172,624 valid JPEG images** plus
  **218 converted files** (0 removed): 172,624 + 218 = **172,842
  images** in total over 750 species.
- The training split below accounts for the same total:
  146,803 train + 26,039 validation = 172,842.

### 1.2 Sources — still undocumented

- Original image source and exact query/filters per shard (the project
  context suggests iNaturalist Morocco observations, but the notebook
  outputs reviewed do **not** prove the source, query, quality grade,
  license filter, or download date): `TODO`
- How the 750-species list was chosen (which checklist/studies): `TODO`
- Per-species image counts (min/median/max) and a published manifest:
  `TODO`
- Class-imbalance handling (capping, class weights, oversampling):
  `TODO`
- Global 4,001 and earlier 1,600 datasets: sources, sizes, and splits
  are **not** in this notebook: `TODO`

### 1.3 Metadata enrichment

The 750-species metadata table (`species_info_morocco_750.csv`) was
enriched in the notebook via GBIF, Wikidata, Wikipedia, and PubChem.
Coverage reported in the enrichment cells includes, for example:
Arabic names for **545/750** species, phytochemical compounds for
**448/750**, and GBIF-documented presence in Morocco for **749/750**
(one cell's accounting). Remaining gaps explain some missing or
machine-translated fields in the app.

### 1.4 Deduplication and leakage controls

- No exact-duplicate hashing or near-duplicate / same-observation
  grouping is documented in the notebook: `TODO` (confirm or document).
- The split is **per image**, stratified by class (below). Multiple
  photos of the same individual plant / observation can therefore fall
  on both sides of the split, which can make validation accuracy
  optimistic relative to field photos.
- A separate, serious leakage problem in later notebook cells is
  documented in §5.2 — it affected the previously deployed ensemble
  blend weight and confidence temperature (both since replaced by
  calibration, §5.1/§5.2), and invalidates the notebook's 97%+ figures.

## 2. Train / validation split (Moroccan 750)

From the training cell:

| Item | Value |
|---|---|
| Method | Deterministic stratified split, **85% train / 15% validation, per class** |
| Seed | 42 |
| Train images | 146,803 |
| Validation images | 26,039 |
| Batch size | 128 |
| Hardware | NVIDIA A100-SXM4-40GB |

- There was **no separate held-out test set** in the notebook: the same
  validation split was used for checkpoint selection and for the
  ensemble validation in §4. That validation source was later divided
  into a 12,705-image calibration set and a 13,334-image held-out set
  (12,705 + 13,334 = 26,039; §4/§5.1) — useful, but **not fully
  independent**, because the source had already driven checkpoint
  selection. A frozen, fully independent test set still needs to be
  built following the protocol in [EVALUATION.md](EVALUATION.md).
- Global 4,001 / 1,600 splits: `TODO`

## 3. Training procedure

### 3.1 ConvNeXt-Tiny (Moroccan 750) — documented in notebook

| Item | Value |
|---|---|
| Pretrained weights | ImageNet |
| Input resolution | 224×224 |
| Augmentation (GPU layers in model) | RandomFlip (horizontal), RandomRotation 0.15, RandomZoom 0.15, RandomContrast 0.1 |
| Regularization | Dropout 0.35, label smoothing 0.1, weight decay 1e-4 |
| Stage 1 — head warmup | Backbone frozen, 2 epochs, AdamW lr 1.5e-3 → val accuracy 37.94% |
| Stage 2 — full fine-tune | 14 epochs, AdamW with cosine decay from lr 2.5e-4 |
| Model selection | Checkpoint on validation accuracy; early stopping patience 4 |
| Best validation | **81.24% Top-1 at epoch 12**, Top-5 93.35% |
| Training accuracy | Reached ≈99.3% — a large train/validation gap indicating overfitting to the training images |

### 3.2 EfficientNetV2-B0 (Moroccan 750) — partially documented

The notebook outputs reviewed do **not** contain this model's training
log or hyperparameters (epochs, learning rate, augmentation, freeze/
fine-tune stages): `TODO`. Its validation performance is documented in
§4 and is substantially stronger than ConvNeXt-Tiny's on the same split,
which makes publishing its training log especially important.

### 3.3 Global 4,001 and earlier 1,600 models

Training procedure and logs are not in this notebook: `TODO`. The
Global 4,001 model has only indicative checks so far — Top-1 63.0% /
Top-5 75.5% on 400 reference photos and 40.0% / 57.1% on 35 Wikimedia
photos (see [EVALUATION.md](EVALUATION.md) §2.4) — not a representative
held-out evaluation.

### 3.4 384×384 experiment (not deployed)

The notebook also contains a 384×384 fine-tune experiment reporting, on
its split, ConvNeXt validation accuracy 96.52% (single model),
EfficientNetV2 91.94%, and an ensemble at 96.91% Top-1. The deployed app
uses the 224×224 models, **not** these. Because the experiment appears
to reuse the same split methodology — and possibly the contaminated
evaluation described in §5.2 — these numbers carry the same leakage
caveat and must not be quoted as deployed-model performance without a
clean re-evaluation.

## 4. Validation and held-out results

Training-time ensemble validation with the TTA pipeline, on the full
26,039-image validation split, with the blends recorded at the time
(history; the current calibrated blend is below):

| Model | Val Top-1 | Val Top-3 | Val Top-5 |
|---|---|---|---|
| EfficientNetV2-B0 alone | **89.68%** | 96.22% | 97.59% |
| ConvNeXt-Tiny alone | 81.64% | 91.04% | 93.55% |
| Ensemble 50/50 | 89.58% | — | **97.76%** |
| Ensemble 0.40 EffNet + 0.60 ConvNeXt | 88.85% | — | 97.62% |

These are the training-time figures as recorded (the 50/50 ensemble at
89.58% Top-1 / 97.76% Top-5 is history, not the current headline), with
the caveats that the split is per-image (possible near-duplicate
leakage, §1.4) and that the validation set was also used for checkpoint
selection.

**Current calibrated result.** The blend weights and display temperature
were later fitted by grid search minimising log-loss on a 12,705-image
calibration set, giving **0.194 ConvNeXt-Tiny / 0.806 EfficientNetV2-B0**
and **T = 0.564**. On the remaining **13,334-image held-out set**, that
blend scores **Top-1 92.43% / Top-5 98.45%**. Because both sets come
from the checkpoint-selection validation source, this held-out result is
**not fully independent** and may still be optimistic for field photos
(see [EVALUATION.md](EVALUATION.md) §2.3).

## 5. Ensemble and threshold choices — and the leakage finding

### 5.1 What the app deploys

Probability blend `0.194 · ConvNeXt + 0.806 · EfficientNetV2`, 4-view TTA
(weights 0.30/0.25/0.25/0.20). The OOD rule runs on the **raw** blended
probabilities (`raw_max < 0.08`, or normalized entropy > 0.45 with
`raw_max < 0.15`); temperature scaling with **T = 0.564** is applied
only afterwards, to the displayed confidences. Blend weights and
temperature were fitted by grid search minimising log-loss on the
12,705-image calibration set and evaluated on the 13,334-image held-out
set (Top-1 92.43% / Top-5 98.45%, with the not-fully-independent caveat
in §4; see EVALUATION.md §2.3). Geo-prior and multi-organ fusion weights
remain heuristics: `TODO` (validate).

### 5.2 ⚠️ Contaminated evaluation in later notebook cells

Later cells report **97.37% Top-1** (23,199 images) and a 97.32%
"isolated validation" figure. **These numbers are not valid and must
not be claimed**, for a concrete reason visible in the notebook itself:

- The 97.37% evaluation set was built by taking **every 7th image from
  the full dataset shards** — i.e. mostly images the models were
  trained on. Scoring training images measures memorization (consistent
  with the ≈99.3% training accuracy), not generalization.
- That contaminated set was then used to **fit the ensemble blend
  weight** (`w_cnx = 0.664`) and the **confidence temperature**
  (0.478; log-loss 0.3217 → 0.1039 on the contaminated set). The
  deployed app then used `w_cnx = 0.662` and temperature 0.477 until
  that old sharpening was removed on 2026-12-14. Both have since been
  replaced by the calibrated values in §5.1.

Consequences:

1. Any 97%+ accuracy figure for this project is a leakage artifact.
   The current headline is the calibrated held-out result in §4
   (Top-1 92.43% / Top-5 98.45% on 13,334 images), with its
   not-fully-independent caveat.
2. The old blend weight favoured ConvNeXt even though ConvNeXt alone is
   much weaker on the validation split (81.64% vs. 89.68%), and on that
   split a 50/50 blend (89.58%) and even EfficientNetV2 alone (89.68%)
   matched or beat ConvNeXt-heavy blends. The old deployed weight was
   therefore itself a leakage artifact — which is why it is mentioned
   only in this leakage history.
3. **Fix applied:** the blend weight and display temperature were
   re-fitted by grid search minimising log-loss on the 12,705-image
   calibration set (0.194 ConvNeXt / 0.806 EfficientNetV2, T = 0.564,
   display only after the raw-probability OOD check) and evaluated on
   the disjoint 13,334-image held-out set. What remains is a fully
   independent, observation-level test set sharing no images — ideally
   no observations — with training or checkpoint selection, following
   EVALUATION.md's protocol.

## 6. Export and hosting

Inference-only export (optimizer state stripped), from notebook outputs:

| Model | Training artifact | Inference artifact | Reduction |
|---|---|---|---|
| EfficientNetV2-B0 750 | 130.5 MB | 27.2 MB | ≈79% |
| ConvNeXt-Tiny 750 | 542.4 MB | 108.8 MB | ≈80% |

Hosted on Hugging Face: `ECOzero/morocco-flora-750-models`.
Artifact SHA-256 checksums and HF revision: `TODO`.

> 🔐 **Before publishing notebooks:** strip all cell outputs and search
> for tokens/secrets. Notebook files embed outputs, and credentials
> pasted or printed during a session remain inside the `.ipynb` file
> even if the cell is later edited. Rotate any credential that was ever
> saved in a notebook that left your machine.

## 7. Reproducibility checklist

- [x] Training notebook reviewed; key logs extracted into this document
- [ ] Training notebooks/scripts published (cleaned of outputs/secrets)
- [ ] EfficientNetV2 750 training log published
- [ ] Dataset manifest (image IDs/URLs + labels + split) published
- [ ] Per-species image counts published
- [x] Dataset counts reconciled (172,842 = 172,624 valid JPEG + 218
  converted; 146,803 train + 26,039 validation)
- [x] Blend weight and temperature re-fit by grid search on log-loss
  over the 12,705-image calibration set; evaluated on the 13,334-image
  held-out set (§4, §5.2)
- [ ] Fully independent held-out test evaluation run per
  [EVALUATION.md](EVALUATION.md) (current held-out set comes from the
  checkpoint-selection validation source)
- [ ] Global 4,001 / 1,600 training documented
- [ ] Model checksums recorded above
- [ ] `requirements.txt` pinned to the versions used for training
