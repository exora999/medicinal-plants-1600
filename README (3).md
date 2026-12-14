# 🌿 Morocco Flora AI — Moroccan & Global Plant Identification

## نظام ذكي للتعرف على النباتات المغربية وتقييم استخداماتها الطبية

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ECOzero%2Fmorocco--flora--750--models-yellow)](https://huggingface.co/ECOzero/morocco-flora-750-models)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Morocco Flora AI** is a computer-vision web application for identifying
plants from photos, with a focus on the flora of Morocco. It offers two
models:

- **🇲🇦 Moroccan Flora (750 species)** — a weighted ensemble of
  **ConvNeXt-Tiny** and **EfficientNetV2-B0**.
- **🌍 Global Flora (4,001 species)** — a single **EfficientNetV2** model.

Beyond identification, the app shows a botanical and medicinal profile for
each species (family, PFAF medicinal/edibility ratings, toxicity alerts,
Moroccan ethnobotanical context, phytochemical compounds), a Grad-CAM
attention heatmap, an ecological distribution map of Morocco, search by
Moroccan Darija vernacular names, and a built-in plant assistant
(FloraMind). The interface is trilingual — Arabic (RTL, default), French,
and English.

**▶️ Live app:** https://medicinal-plants-1600-fdggfg9wx6vu3krjasqmre.streamlit.app/

> ⚠️ **Disclaimer.** This is an educational project. The model can and does
> make mistakes (see [EVALUATION.md](EVALUATION.md)). **Do not use it to
> decide whether a plant is safe to eat or to use medicinally.** Always
> verify identifications and medical information with qualified sources.

---

## ✨ Features

- **📸 Photo identification** — upload one or several photos of the same
  plant (leaf, flower, fruit) or use the camera; multiple photos are
  combined with multi-organ fusion. An optional crop tool isolates the
  plant from the background.
- **🧠 Ensemble + TTA (Moroccan model)** — ConvNeXt-Tiny (weight **0.662**)
  blended with EfficientNetV2-B0 (weight **0.338**), each evaluated with
  4-view test-time augmentation (original, mirrored, center crop,
  mirrored center crop; view weights 0.30 / 0.25 / 0.25 / 0.20). The app
  shows the Top-5 species with **raw (unsharpened) confidence values**.
- **🛡️ Out-of-distribution (OOD) rejection** — images whose top raw
  confidence is below 0.08, or whose normalized prediction entropy is
  above 0.45 while top confidence is below 0.15, are flagged as
  "low confidence / not clearly a trained species" instead of being
  presented as a firm identification. The user can still ask to see the
  closest match.
- **🔍 Grad-CAM explainability** — a heatmap from the last convolutional
  layer of the EfficientNetV2 model highlights the plant structures that
  drove the prediction.
- **📍 Optional geo-prior** — selecting an observation region (Rif &
  North, Atlantic Plains, Middle Atlas, High Atlas, Souss-Massa &
  Anti-Atlas, Moroccan Sahara) reweights predictions toward species
  documented in that region.
- **🔎 Search by name or use** — search all species by scientific name,
  Moroccan Darija vernacular name (e.g. أزير / Azir, فليو / Fliou,
  الشيبة / Chiba, الزعتر / Zaatar, أركان / Argan), or medicinal use, with a
  filter for species documented in Moroccan medicinal studies.
- **🗺️ Ecological distribution map** — species presence across six
  Moroccan bioclimatic zones.
- **🚨 Toxicity alerts & phytochemistry** — safety warnings cross-referenced
  from Plants For A Future (PFAF) and Moroccan ethnobotanical studies,
  with live chemical-compound lookups from PubChem and reference photos
  from iNaturalist/Wikipedia.
- **🤖 FloraMind assistant** — an in-app chatbot tab answering questions
  about plants from the integrated species data.
- **🌍 Trilingual UI** — Arabic (RTL), French, and English.
- **🔄 Human-in-the-loop corrections** — users can validate a prediction or
  submit a correction (image + correct label), which the app saves to this
  GitHub repository via the REST API for future dataset iterations.
  ⚠️ Submitted correction images and labels become **public** in this
  repository (see [Privacy note](#-privacy-note-on-corrections)).

---

## 🏗️ Models & inference pipeline

Model weights are hosted on Hugging Face Hub
([`ECOzero/morocco-flora-750-models`](https://huggingface.co/ECOzero/morocco-flora-750-models))
and downloaded/cached at runtime; files present locally in this repository
are used in preference to the Hub copies.

| Model | File | Size | Parameters | Input | Output |
|---|---|---|---|---|---|
| ConvNeXt-Tiny (Moroccan 750) | `convnext_morocco_750_inf.keras` | 114.12 MB | 28,396,878 | 224×224×3 | 750 |
| EfficientNetV2-B0 (Moroccan 750) | `effnetv2_morocco_750_inf.keras` | 28.48 MB | 6,880,062 | 224×224×3 | 750 |
| EfficientNetV2 (Global 4,001) | `best_effnetv2_4001_inference.keras` | 125.83 MB | — | 224×224×3 | 4,001 |

Inference pipeline (as implemented in `app.py`):

1. EXIF orientation is applied; the image is converted to RGB and resized
   to 224×224 and fed as `float32` pixel values (no `/255` — the models
   contain their own augmentation/rescaling layers).
2. Four TTA views are evaluated per model and averaged with weights
   `[0.30, 0.25, 0.25, 0.20]`.
3. For the Moroccan model the two models' probabilities are blended:
   `0.662 · ConvNeXt-Tiny + 0.338 · EfficientNetV2-B0`. Displayed
   confidences are these raw blended probabilities.
4. OOD check on the raw probabilities (rule above), optional geo-prior
   reweighting, then Top-5 display with Grad-CAM heatmap and species card.

The repository also contains two earlier **1,600-species** inference models
kept for reference (`best_species_1600_inference.keras`, MobileNetV2,
192×192 input, 4.31M parameters; `best_effnetv2_1600_inference.keras`,
EfficientNetV2-B0, 224×224 input, 7.97M parameters). They are not used by
the current app.

### Data sources

Species metadata in `species_info_morocco_750.csv` (750 rows) and
`species_info_4001.csv` combines, per the author, observations and
reference photos from **iNaturalist**, medicinal/edibility ratings and
properties from **Plants For A Future (PFAF)**, and Moroccan
ethnobotanical field studies (Moroccan Sahara and a national COVID-19
medicinal-plant survey). Chemical compounds are retrieved live from
**PubChem**; reference photos may also come from Wikipedia.

> **Training-data note.** The Moroccan 750 dataset contains
> **172,624 valid images** after sanitization (≈172.8k extracted; small
> count discrepancies between notebook cells are documented in
> [TRAINING.md](TRAINING.md)), split stratified 85/15 per class
> (146,803 train / 26,039 validation, seed 42). Training procedure,
> validation results, and a data-leakage analysis invalidating earlier
> 97%+ figures are documented in [TRAINING.md](TRAINING.md) and
> [EVALUATION.md](EVALUATION.md). The original collection query, the
> EfficientNetV2 training log, and the Global 4,001 training details are
> not yet published.

---

## 📊 Evaluation (verified)

Training-time validation (author's notebook, stratified 85/15 split,
26,039 validation images, TTA ensemble) and independent tests run on
2026-12-14 against the deployed pipeline (full methodology, tables, and
caveats in [EVALUATION.md](EVALUATION.md)):

| Test | Result |
|---|---|
| Validation split, ensemble 50/50 | Top-1 **89.58%**, Top-5 **97.76%** |
| Validation split, EfficientNetV2 alone | Top-1 **89.68%**, Top-5 **97.59%** |
| Validation split, ConvNeXt-Tiny alone | Top-1 **81.64%**, Top-5 **93.55%** |
| 8 reference photos (from `species_info_morocco_750.csv`) | Top-1 **7/8**, Top-5 **8/8** |
| 12 new Wikimedia Commons plant photos | Top-1 **10/12**, Top-5 **10/12** |
| 6 non-plant photos (OOD rejection) | **5/6 rejected** |

Honest caveats: the validation split is per image (near-duplicate photos
may cross it) and was used for checkpoint selection, so ≈89.6% Top-1 may
be optimistic for field photos; the small external tests cover common,
recognizable species only. Earlier 97%+ figures came from an evaluation
set contaminated with training images and are **not** valid — see the
leakage analysis in [EVALUATION.md](EVALUATION.md). The deployed blend
weight (0.662 ConvNeXt) was fitted on that contaminated set and should
be re-fit on clean held-out data. A proper held-out evaluation protocol
is described in [EVALUATION.md](EVALUATION.md).

---

## 🚀 Running locally

Requirements: Python 3.10+.

```bash
git clone https://github.com/exora999/medicinal-plants-1600.git
cd medicinal-plants-1600
pip install -r requirements.txt
streamlit run app.py
```

On first run, the app downloads the model weights from Hugging Face Hub
(about 143 MB for the Moroccan ensemble; about 126 MB more if you switch
to the Global model), so the first identification can take a while and
needs an internet connection. Live features (PubChem compounds, iNaturalist
reference photos, translation) also need internet access.

### Optional: enable correction submissions

The "submit correction" feature writes to a GitHub repository and needs two
[Streamlit secrets](https://docs.streamlit.io/develop/concepts/connections/secrets-management).
Locally, create `.streamlit/secrets.toml`:

```toml
GITHUB_TOKEN = "your-token"
GITHUB_REPO = "your-username/your-repo"
```

On Streamlit Community Cloud, add the same two entries under
**App settings → Secrets**. Without them the app still runs; correction
submission is simply disabled.

> 🔐 **Never commit secrets to Git.** Keep tokens only in Streamlit secrets
> or environment variables, use a fine-grained token limited to the single
> corrections repository, and rotate it immediately if it is ever pasted
> into a chat, issue, or commit.

### 🔒 Privacy note on corrections

When a user submits a correction, the app uploads a resized (224×224)
copy of their photo and the submitted label to the configured GitHub
repository and opens a public issue there. Anyone can see these images and
labels. Do not submit photos you do not want to be public, and treat
submitted labels as unverified until reviewed.

---

## 📂 Repository structure

```text
├── app.py                              # Main Streamlit application (identification, search, map, Grad-CAM, corrections)
├── floramind_assistant.py              # FloraMind in-app plant assistant tab
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── EVALUATION.md                       # Independent test methodology and results
├── TRAINING.md                         # Training documentation, validation results, leakage analysis
├── LICENSE                             # MIT license
├── class_names_morocco_750.json        # Ordered list of the 750 Moroccan-model species
├── species_info_morocco_750.csv        # Botanical/medicinal metadata for the 750 species
├── reference_urls_morocco_750.json     # Reference photo URLs for the 750 species
├── species_info_4001.csv               # Botanical/medicinal metadata for the 4,001 global species
├── class_names_1600.json               # Ordered list of the earlier 1,600-species models
├── reference_urls_1600.json            # Reference URLs for the 1,600-species models (currently empty)
├── best_species_1600_inference.keras   # Earlier 1,600-species MobileNetV2 model (192×192, reference only)
├── best_effnetv2_1600_inference.keras  # Earlier 1,600-species EfficientNetV2-B0 model (224×224, reference only)
└── training_corrections/               # User-submitted correction images (public)
```

The 750- and 4,001-species model weights, `class_names_4001.json`, and
`reference_urls_4001.json` are hosted on
[Hugging Face](https://huggingface.co/ECOzero/morocco-flora-750-models)
and fetched at runtime.

---

## ⚠️ Limitations

- Identification quality varies by species and photo: look-alike species
  from the same genus (e.g. *Opuntia* species) can be confidently confused,
  and photos showing only fruit, or a small part of the plant without
  leaves/flowers, are often unreliable. See the failure analysis in
  [EVALUATION.md](EVALUATION.md).
- The OOD filter reduces, but does not eliminate, false identifications of
  non-plant images.
- Species metadata (Arabic names, descriptions, medicinal properties) is
  aggregated from external sources and may contain errors or machine
  translation artifacts.
- The geo-prior and multi-organ fusion weights are heuristics that have
  not yet been validated on a held-out set.
- Large model files mean slow cold starts and high memory use on small
  hosting tiers.

## 👤 Author

**Hamza Oulbayyad** — DUT Ingénierie des Données, École Supérieure de
Technologie de Dakhla (Université Ibn Zohr – Agadir).

This project evolved from an earlier binary medicinal/non-medicinal plant
classifier developed with Rida Bargach.

## 📄 License

Released under the [MIT License](LICENSE). Species data and images remain
subject to the licenses of their original sources (iNaturalist observers,
PFAF, Wikimedia contributors, PubChem).
