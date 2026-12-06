# 🌿 Morocco Flora AI — 750 Moroccan & Medicinal Plant Species

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ECOzero%2Fmorocco--flora--750--models-yellow)](https://huggingface.co/ECOzero/morocco-flora-750-models)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Morocco Flora AI** is an end-to-end computer vision and ethnobotanical intelligence web application capable of identifying **750 wild and medicinal plant species documented across Morocco**. It combines a **weighted Dual-Model Deep Learning Ensemble (`ConvNeXt-Tiny` + `EfficientNetV2-B0`)** with explainable AI (**Grad-CAM**), **Out-of-Distribution (OOD) detection**, **Moroccan Darija vernacular search**, **interactive ecological mapping**, and live **PubChem** phytochemical retrieval.

---

## ✨ Key Features

- **🧠 Dual-Model Weighted Ensemble + TTA:** Combines `ConvNeXt-Tiny` (`0.65` weight) and `EfficientNetV2-B0` (`0.35` weight) with Test-Time Augmentation (original + horizontally mirrored `224×224` views) for robust Top-1 and Top-5 species classification.
- **🛡️ Out-of-Distribution (OOD) Filtering:** Uses Top-1 confidence thresholds and normalized Shannon entropy to detect blurry, non-plant, or unindexed images before displaying predictions.
- **🔍 Explainable AI (Grad-CAM):** Generates real-time visual attention heatmaps from the last convolutional layer of `EfficientNetV2-B0` to highlight the exact leaves, stems, or flowers driving the prediction.
- **🔎 Reverse Botanical & Moroccan Darija Search:** Search across all 750 species—or filter specifically for plants documented in Moroccan medicinal studies—using Moroccan Darija names (e.g., *أزير / Azir*, *فليو / Fliou*, *الشيبة / Chiba*, *الزعتر / Zaatar*, *أركان / Argan*), scientific names, or therapeutic uses.
- **🗺️ Interactive Ecological Distribution Map of Morocco:** Visualizes species presence across six Moroccan bioclimatic zones (*Rif & North*, *Atlantic Plains*, *Middle Atlas & East*, *High Atlas*, *Souss-Massa & Anti-Atlas*, and *Moroccan Sahara*).
- **🚨 Toxicity Alerts & Phytochemical Profiles:** Cross-references **Plants For A Future (PFAF)** and Moroccan ethnobotanical field studies for safety warnings, traditional preparation methods, and live active chemical compounds from **PubChem**.
- **🌍 Multilingual Interface (AR / FR / EN):** Full native support for **Arabic (RTL)**, **French**, and **English**, including dynamic botanical text translation.
- **🔄 Human-in-the-Loop Feedback:** Users can validate predictions or submit misclassified samples directly to GitHub via the REST API to improve future dataset iterations.

---

## 🏗️ System Architecture & Data Pipeline

1. **Dataset Curation (`182,847` Images | `750` Species):**
   - Grounded in Moroccan flora observations from **iNaturalist Morocco**.
   - Enriched with structured botanical metadata from **PFAF** and two **Moroccan ethnobotanical field studies** (Moroccan Sahara & National COVID-19 medicinal plant surveys).
2. **Model Optimization & Cloud Hosting:**
   - Trained two distinct vision backbones (`ConvNeXt-Tiny` and `EfficientNetV2-B0`) at `224×224` resolution.
   - Stripped training optimizer states to produce lightweight inference-only `.keras` artifacts (~80% size reduction).
   - Hosted model weights and metadata on Hugging Face Hub ([`ECOzero/morocco-flora-750-models`](https://huggingface.co/ECOzero/morocco-flora-750-models)) with local caching via `@st.cache_resource`.

---

## 📂 Repository Structure

```text
├── app.py                              # Main Streamlit application (v4.0 Ensemble + Grad-CAM + Search + Map)
├── requirements.txt                    # Python dependencies
├── class_names_morocco_750.json        # Ordered list of 750 target scientific names
├── species_info_morocco_750.csv        # Integrated PFAF + Moroccan ethnobotanical metadata
├── reference_urls_morocco_750.json     # Curated iNaturalist/Wikipedia reference photo URLs
└── README.md                           # Project documentation

