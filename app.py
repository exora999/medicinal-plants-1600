import json
import urllib.request
import urllib.parse
import hashlib
import html
import base64
import io as _io
import time
import textwrap
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.cm as cm
import streamlit as st
from PIL import Image, ImageOps, ImageDraw, ImageFont
import tensorflow as tf
from huggingface_hub import hf_hub_download

from floramind_assistant import (
    render_plant_chatbot_section,
    render_floating_assistant,
)

try:
    from streamlit_cropper import st_cropper
    HAS_CROPPER = True
except ImportError:
    HAS_CROPPER = False

st.set_page_config(
    page_title="Morocco Flora AI",
    page_icon="🌿",
    layout="wide"
)

HF_REPO_ID = "ECOzero/morocco-flora-750-models"

LANGUAGES = {
    "العربية": "ar",
    "Français": "fr",
    "English": "en"
}

MODELS = {
    "morocco_750": {
        "ar": "النباتات المغربية (750)",
        "fr": "Flore du Maroc (750)",
        "en": "Moroccan Flora (750)"
    },
    "global_4001": {
        "ar": "🌍 النباتات العالمية (4,001)",
        "fr": "🌍 Flore Mondiale (4 001)",
        "en": "🌍 Global Flora (4,001)"
    }
}

TEXT = {
    "en": {
        "hero": "Morocco Flora AI",
        "sub_morocco_750": "Moroccan Flora Model (750 Species)",
        "sub_global_4001": "Global Flora Model (4,001 Species)",
        "mode_photo": "📸 Identify by Photo (AI)",
        "mode_search": "🔎 Search by Name or Use",
        "search_header": "🔎 Smart Botanical & Moroccan Vernacular Search",
        "search_header_global": "🔎 Smart Botanical Search by Scientific or Common Name",
        "mode_photo_title": "Identify by Photo",
        "mode_photo_sub": "Using artificial intelligence",
        "mode_search_title": "Search by Name",
        "mode_search_sub": "Moroccan or scientific name",
        "upload_btn": "Upload",
        "search_placeholder": "Type Moroccan Darija name (e.g., أزير, فليو, الشيبة, أركان), scientific name, or medicinal use (e.g., cough, antiseptic)...",
        "filter_all_morocco_750": "All 750 Moroccan Flora Species",
        "filter_all_global_4001": "🌍 All 4,001 Global Flora Species",
        "filter_morocco": "🏥 Documented in Moroccan Medicinal Studies",
        "search_matches": "Matching Species Found:",
        "search_select": "Select a species to view its full botanical card, reference photos & Morocco map:",
        "search_prompt": "🔎 Type a name above to display a species card. No species is shown by default.",
        "map_legend_doc": "🟢 documented presence",
        "map_legend_est": "🟡 estimated presence",
        "search_empty": "No matching species found. Try another keyword (e.g., Thymus, Mentha, أزير, الزعتر, fever).",
        "map_title": "🗺️ Indicative Geographical Distribution in Morocco",
        "map_title_doc": "🗺️ Geographical Distribution in Morocco (documented)",
        "map_title_mixed": "🗺️ Geographical Distribution in Morocco (documented / estimated)",
        "map_regions_lbl": "Estimated / documented ecological regions:",
        "map_not_native": "Global species (Not documented in local Moroccan flora studies)",
        "input": "📸 Input Plant Image(s)",
        "upload_tab": "📁 Upload Photo(s)",
        "camera_tab": "📷 Take Photo",
        "upload": "Upload one or multiple photos of the same plant (leaf, flower, stem)",
        "multi_hint": "💡 Tip: You can select multiple photos of the same plant (leaf + flower) for Multi-Organ Fusion.",
        "fusion_ready": "✅ {n} Photos Ready (Multi-Organ Fusion)",
        "fusion_badge": "🧬 Multi-Organ Fusion ({n} photos)",
        "geo_label": "📍 Observation region (optional, helps ranking)",
        "geo_all": "🌍 Auto / All Regions (No Geo-Bias)",
        "geo_rif": "⛰️ Rif & Northern Morocco",
        "geo_atlantic": "🌊 Atlantic Plains & Plateaus",
        "geo_middle_atlas": "🌲 Middle Atlas & Oriental",
        "geo_high_atlas": "🏔️ High Atlas Mountains",
        "geo_souss": "🌵 Souss-Massa & Anti-Atlas",
        "geo_sahara": "🏜️ Moroccan Sahara & Southern Provinces",
        "geo_badge": "📍 Region weighting active: {reg}",
        "capture": "Capture plant photo",
        "crop_toggle": "✂️ Crop Plant / Isolate Background",
        "crop_hint": "Drag the green box edges to frame the leaf or flower closely before clicking Analyse.",
        "crop_zoom_fallback": "🔍 Center Zoom / Crop (%)",
        "ready_img": "✅ Image Ready",
        "analyse": "📊  |  Analyse Plant  ➔",
        "upload_first": "Please upload or capture at least one plant photo first.",
        "running": "🌿 Analysing plant image(s) & generating visual attention map...",
        "fetching": "🧪 Retrieving chemical compounds from PubChem...",
        "ood_title": "⚠️ Low Confidence / Out-of-Distribution Image Detected",
        "ood_body": "This image does not clearly match any of the trained plant species in the active model (it may be a non-plant object, a blurry photo, or an unindexed species). Try cropping closer to the leaves or flowers.",
        "ood_override": "👁️ Show Closest Species Match Anyway",
        "uncertain_title": "⚠️ Uncertain identification",
        "uncertain_body": "The top species are close, or confidence is low. Compare the Top-5 candidates and add a clearer photo of leaves, flowers or fruits before relying on the medicinal information below.",
        "top5_title": "🎯 Top 5 Predicted Species",
        "gradcam_title": "🔍 AI Visual Attention (Grad-CAM Explainability)",
        "gradcam_orig": "Analysed Input",
        "gradcam_heat": "Model Focus Heatmap (Leaves / Flowers)",
        "gradcam_desc": "Warm regions (red/yellow) highlight the exact botanical structures that drove the neural network's prediction.",
        "ref_gallery": "🖼️ Visual Reference Comparison (iNaturalist / Wikipedia)",
        "plant_id": "Plant Identification",
        "scientific": "Scientific Name",
        "common": "Common Name",
        "vernacular": "Moroccan Vernacular",
        "confidence": "Top-1 Confidence",
        "plant_info": "Botanical & Medicinal Profile (PFAF)",
        "family": "🌱 Family",
        "med_rating": "⭐ Medicinal Rating (0–5)",
        "edib_rating": "🍽️ Edibility Rating (0–5)",
        "range": "🗺️ Native / global range (PFAF)",
        "properties": "💊 Medicinal Properties",
        "morocco_sec": "Moroccan Ethnobotanical Context",
        "sahara_lbl": "🏜️ Moroccan Sahara Study",
        "covid_lbl": "🏥 Moroccan National Study (COVID-19)",
        "not_morocco": "Not listed in the integrated Moroccan medicinal field studies.",
        "toxic_banner": "🚨 SAFETY & TOXICITY ALERT",
        "safe_banner": "✅ No toxicity alerts recorded in integrated Moroccan or PFAF records.",
        "uncertain_safe_banner": "⚠️ Identification uncertain: toxicity information is not reliable until the species is confirmed. Do not rely on it for safety.",
        "src_national": "national study",
        "src_sahara": "Sahara study",
        "chemicals": "Chemical Compounds (PubChem)",
        "chem_note": "Chemical compound names are kept in their standard scientific form.",
        "export_sec": "📤 Share & Export Botanical Card",
        "export_png": "🖼️ Download Card as Image (PNG)",
        "export_pdf": "📄 Download Card as PDF",
        "evaluate": "🎯 Evaluate Model Prediction",
        "evaluate_help": "Is the model's top prediction accurate for this plant?",
        "yes": "✅ Yes, Prediction is Correct",
        "no": "❌ No, Prediction is Wrong",
        "thanks": "Thank you for validating the model's prediction! 🎉",
        "select_true": "Select from Top-5 candidates or type the true scientific name:",
        "custom_sp": "Or enter exact scientific name (e.g., Sideroxylon spinosum):",
        "submit": "📨 Submit Correction",
        "saving": "Saving correction...",
        "loading_fiche": "Loading species sheet...",
        "saved": "Correction saved! Thank you for helping improve the dataset 🎉",
        "save_error": "Error saving feedback: ",
        "ready": "Ready to Analyse",
        "ready_help": "Upload or capture one or more plant photos and click&nbsp;<b>Analyse Plant</b>",
        "footer_disclaimer": "⚠️ This model can make mistakes. Please verify its answers and double-check important botanical or medical information."
    },
    "fr": {
        "hero": "Morocco Flora AI",
        "sub_morocco_750": "Modèle Flore du Maroc (750 Espèces)",
        "sub_global_4001": "Modèle Flore Mondiale (4 001 Espèces)",
        "mode_photo": "📸 Identifier par Photo (IA)",
        "mode_search": "🔎 Rechercher par Nom ou Usage",
        "search_header": "🔎 Recherche Botanique & Vernaculaire Marocaine",
        "search_header_global": "🔎 Recherche botanique par nom scientifique ou commun",
        "mode_photo_title": "Identifier par photo",
        "mode_photo_sub": "Avec l'intelligence artificielle",
        "mode_search_title": "Rechercher par nom",
        "mode_search_sub": "Nom marocain ou scientifique",
        "upload_btn": "Choisir une image",
        "search_placeholder": "Tapez un nom marocain (ex. أزير, فليو, الشيبة, أركان), nom scientifique, ou usage médical (ex. cough, antiseptic)...",
        "filter_all_morocco_750": "Toutes les 750 Espèces Marocaines",
        "filter_all_global_4001": "🌍 Toutes les 4 001 Espèces Mondiales",
        "filter_morocco": "🏥 Documentées dans les études médicinales marocaines",
        "search_matches": "Espèces correspondantes :",
        "search_select": "Sélectionnez une espèce pour afficher sa fiche complète, ses photos et sa carte au Maroc :",
        "search_prompt": "🔎 Tapez un nom ci-dessus pour afficher une fiche. Aucune espèce n'est affichée par défaut.",
        "map_legend_doc": "🟢 présence documentée",
        "map_legend_est": "🟡 présence estimée",
        "search_empty": "Aucune espèce trouvée. Essayez un autre mot-clé (ex. Thymus, Mentha, أزير, الزعتر).",
        "map_title": "🗺️ Répartition géographique indicative au Maroc",
        "map_title_doc": "🗺️ Répartition géographique au Maroc (documentée)",
        "map_title_mixed": "🗺️ Répartition géographique au Maroc (documentée / estimée)",
        "map_regions_lbl": "Régions écologiques estimées / documentées :",
        "map_not_native": "Espèce mondiale (Non répertoriée dans la flore locale marocaine)",
        "input": "📸 Image(s) de la plante",
        "upload_tab": "📁 Importer photo(s)",
        "camera_tab": "📷 Prendre une photo",
        "upload": "Importer une ou plusieurs photos de la même plante (feuille, fleur, tige)",
        "multi_hint": "💡 Astuce : Sélectionnez plusieurs photos de la même plante (feuille + fleur) pour la fusion multi-organes.",
        "fusion_ready": "✅ {n} photos prêtes (Fusion Multi-Organes)",
        "fusion_badge": "🧬 Fusion Multi-Organes ({n} photos)",
        "geo_label": "📍 Région d'observation (optionnel, aide au classement)",
        "geo_all": "🌍 Automatique / Toutes régions",
        "geo_rif": "⛰️ Rif & Nord du Maroc",
        "geo_atlantic": "🌊 Plaines Atlantiques & Plateaux",
        "geo_middle_atlas": "🌲 Moyen Atlas & Oriental",
        "geo_high_atlas": "🏔️ Haut Atlas",
        "geo_souss": "🌵 Souss-Massa & Anti-Atlas",
        "geo_sahara": "🏜️ Sahara Marocain & Provinces du Sud",
        "geo_badge": "📍 Pondération régionale active : {reg}",
        "capture": "Photographier une plante",
        "crop_toggle": "✂️ Recadrer la plante / Isoler l'arrière-plan",
        "crop_hint": "Ajustez le cadre vert autour de la feuille ou de la fleur avant d'analyser.",
        "crop_zoom_fallback": "🔍 Zoom / Recadrage central (%)",
        "ready_img": "✅ Image prête",
        "analyse": "📊  |  Analyser la plante  ➔",
        "upload_first": "Veuillez importer ou prendre au moins une photo d’une plante.",
        "running": "🌿 Analyse de la plante et génération de la carte Grad-CAM...",
        "fetching": "🧪 Récupération des composés chimiques (PubChem)...",
        "ood_title": "⚠️ Image hors distribution / Confiance trop faible",
        "ood_body": "Cette image ne correspond clairement à aucune espèce entraînée dans le modèle actif. Essayez de recadrer plus près des feuilles ou fleurs.",
        "ood_override": "👁️ Afficher quand même l’espèce la plus proche",
        "uncertain_title": "⚠️ Identification incertaine",
        "uncertain_body": "Les espèces proposées sont proches, ou la confiance est faible. Comparez le Top-5 et ajoutez une photographie plus claire des feuilles, fleurs ou fruits avant de vous fier aux informations médicinales ci-dessous.",
        "top5_title": "🎯 Top 5 des espèces prédites",
        "gradcam_title": "🔍 Attention visuelle de l’IA (Grad-CAM)",
        "gradcam_orig": "Image analysée",
        "gradcam_heat": "Zones de décision (Feuilles / Fleurs)",
        "gradcam_desc": "Les zones chaudes (rouge/jaune) montrent les structures botaniques utilisées par le réseau de neurones.",
        "ref_gallery": "🖼️ Comparaison visuelle (iNaturalist / Wikipédia)",
        "plant_id": "Identification de la plante",
        "scientific": "Nom scientifique",
        "common": "Nom commun",
        "vernacular": "Nom vernaculaire marocain",
        "confidence": "Confiance Top-1",
        "plant_info": "Profil botanique et médicinal (PFAF)",
        "family": "🌱 Famille",
        "med_rating": "⭐ Note médicinale (0–5)",
        "edib_rating": "🍽️ Note comestible (0–5)",
        "range": "🗺️ Aire d'origine / répartition mondiale (PFAF)",
        "properties": "💊 Propriétés médicinales",
        "morocco_sec": "Contexte ethnobotanique marocain",
        "sahara_lbl": "🏜️ Étude du Sahara marocain",
        "covid_lbl": "🏥 Étude nationale marocaine (COVID-19)",
        "not_morocco": "Absente des deux études médicinales marocaines intégrées.",
        "toxic_banner": "🚨 ALERTE DE SÉCURITÉ ET DE TOXICITÉ",
        "safe_banner": "✅ Aucune alerte de toxicité enregistrée dans les bases marocaines ou PFAF.",
        "uncertain_safe_banner": "⚠️ Identification incertaine : les informations de toxicité ne sont pas fiables tant que l'espèce n'est pas confirmée. Ne vous y fiez pas pour la sécurité.",
        "src_national": "étude nationale",
        "src_sahara": "étude du Sahara",
        "chemicals": "Composés chimiques (PubChem)",
        "chem_note": "Les noms des composés chimiques sont conservés sous leur forme scientifique normalisée.",
        "export_sec": "📤 Partager & Exporter la Fiche Botanique",
        "export_png": "🖼️ Télécharger la fiche en Image (PNG)",
        "export_pdf": "📄 Télécharger la fiche en PDF",
        "evaluate": "🎯 Évaluer la prédiction du modèle",
        "evaluate_help": "La prédiction principale du modèle est-elle correcte ?",
        "yes": "✅ Oui, la prédiction est correcte",
        "no": "❌ Non, la prédiction est incorrecte",
        "thanks": "Merci d’avoir validé la prédiction du modèle ! 🎉",
        "select_true": "Choisissez parmi le Top 5 ou saisissez le nom scientifique exact :",
        "custom_sp": "Ou entrez le nom scientifique (ex. Sideroxylon spinosum) :",
        "submit": "📨 Envoyer la correction",
        "saving": "Enregistrement de la correction...",
        "loading_fiche": "Chargement de la fiche...",
        "saved": "Correction enregistrée ! Merci pour votre contribution 🎉",
        "save_error": "Erreur lors de l’enregistrement : ",
        "ready": "Prêt à analyser",
        "ready_help": "Importez une ou plusieurs photos de plante puis cliquez sur&nbsp;<b>Analyser la plante</b>",
        "footer_disclaimer": "⚠️ Ce modèle peut commettre des erreurs. Veuillez vérifier ses réponses avant de vous y fier."
    },
    "ar": {
        "hero": "نظام التعرّف على النباتات",
        "sub_morocco_750": "نموذج النباتات المغربية (750 نوعاً)",
        "sub_global_4001": "نموذج النباتات العالمية (4,001 نوع)",
        "mode_photo": "📸 التعرّف بالصورة (ذكاء اصطناعي)",
        "mode_search": "🔎 البحث بالاسم المغربي أو العالمي",
        "search_header": "🔎 البحث الذكي بالاسم المغربي أو الاستعمال العلاجي",
        "search_header_global": "🔎 البحث الذكي بالاسم العلمي أو الشائع أو الاستعمال العلاجي",
        "mode_photo_title": "التعرّف بالصورة",
        "mode_photo_sub": "باستخدام الذكاء الاصطناعي",
        "mode_search_title": "البحث بالاسم",
        "mode_search_sub": "بالاسم المغربي أو العلمي",
        "upload_btn": "ارفع صورة",
        "search_placeholder": "اكتب الاسم بالدارجة (مثل: أزير، فليو، الشيبة، الزعتر، أركان) أو الاسم العلمي أو المرض (مثل: cough, stomach)...",
        "filter_all_morocco_750": "جميع الأنواع المغربية (750 نوعاً)",
        "filter_all_global_4001": "🌍 جميع الأنواع العالمية (4,001 نوع)",
        "filter_morocco": "🏥 الموثقة في الدراسات الطبية المغربية",
        "search_matches": "الأنواع المطابقة : ",
        "search_select": "اختر النبتة لعرض بطاقتها العلمية وصورها وخريطة انتشارها في المغرب:",
        "search_prompt": "🔎 اكتب اسماً في الأعلى لعرض بطاقة النبتة. لا تُعرض أي نبتة افتراضياً.",
        "map_legend_doc": "🟢 حضور موثق",
        "map_legend_est": "🟡 حضور تقديري",
        "search_empty": "لم يتم العثور على نتائج مطابقة. جرّب كلمة أخرى (مثل: أزير، الزعتر، Thymus، Mentha، antiseptic).",
        "map_title": "🗺️ خريطة الانتشار الجغرافي التقديري للنبتة في المغرب",
        "map_title_doc": "🗺️ خريطة الانتشار الجغرافي للنبتة في المغرب (موثقة)",
        "map_title_mixed": "🗺️ خريطة الانتشار الجغرافي للنبتة في المغرب (موثقة / تقديرية)",
        "map_regions_lbl": "المناطق البيئية المقدّرة / الموثقة:",
        "map_not_native": "نبتة عالمية (غير موثقة ضمن الفلورا المحلية بالمغرب)",
        "input": "📸 صورة أو صور النبتة",
        "upload_tab": "📁 رفع صورة أو أكثر",
        "camera_tab": "📷 التقاط صورة",
        "upload": "ارفع صورة أو عدة صور لنفس النبتة (ورقة + زهرة + ساق)",
        "multi_hint": "💡 نصيحة: يمكنك اختيار عدة صور لنفس النبتة (ورقة + زهرة) لدمج التوقعات ورفع الدقة.",
        "fusion_ready": "✅ {n} صور جاهزة للدمج (Multi-Organ Fusion)",
        "fusion_badge": "🧬 دمج متعدد الأعضاء ({n} صور)",
        "geo_label": "📍 منطقة الالتقاط (اختياري لترجيح التوقع)",
        "geo_all": "🌍 تلقائي / جميع المناطق (بدون ترجيح)",
        "geo_rif": "⛰️ الريف والشمال",
        "geo_atlantic": "🌊 السهول الأطلسية والهضاب",
        "geo_middle_atlas": "🌲 الأطلس المتوسط والشرق",
        "geo_high_atlas": "🏔️ الأطلس الكبير",
        "geo_souss": "🌵 سوس ماسة والأطلس الصغير",
        "geo_sahara": "🏜️ الأقاليم الجنوبية والصحراء",
        "geo_badge": "📍 ترجيح جغرافي مفعّل: {reg}",
        "capture": "التقط صورة للنبتة",
        "crop_toggle": "✂️ قص النبتة وعزل الخلفية",
        "crop_hint": "اسحب حدود المربع الأخضر لتحديد الورقة أو الزهرة بدقة قبل الضغط على تحليل النبتة.",
        "crop_zoom_fallback": "🔍 تقريب وقص مركز الصورة (%)",
        "ready_img": "✅ الصورة جاهزة",
        "analyse": "📊  |  تحليل النبتة  ➔",
        "upload_first": "يرجى رفع صورة النبتة أو التقاطها أولاً.",
        "running": "🌿 جارٍ تحليل النبتة ودمج الصور وتوليد خريطة التركيز البصري...",
        "fetching": "🧪 جارٍ جلب المركبات الكيميائية من PubChem...",
        "ood_title": "⚠️ تنبيه: الصورة خارج النطاق أو غير واضحة",
        "ood_body": "هذه الصورة لا تطابق بشكل موثوق أياً من الأنواع المدرَّبة في النموذج الحالي. جرّب تفعيل خيار قص النبتة لتحديد الأوراق أو الأزهار بوضوح.",
        "ood_override": "👁️ عرض أقرب تخمين على أي حال",
        "uncertain_title": "⚠️ تعرّف غير مؤكد",
        "uncertain_body": "الأنواع المقترحة متقاربة أو الثقة منخفضة. قارن بين الأنواع الخمسة وأضف صورة أوضح للأوراق أو الأزهار أو الثمار قبل الاعتماد على المعلومات الطبية أسفله.",
        "top5_title": "🎯 أكثر 5 أنواع متوقعة",
        "gradcam_title": "🔍 تفسير قرار الذكاء الاصطناعي (خريطة تركيز Grad-CAM)",
        "gradcam_orig": "الصورة المحلَّلة",
        "gradcam_heat": "مناطق تركيز النموذج (الأوراق / الأزهار)",
        "gradcam_desc": "المناطق الدافئة (الأحمر والأصفر) تُظهر أجزاء النبتة التي اعتمد عليها النموذج لاتخاذ قراره.",
        "ref_gallery": "🖼️ صور مرجعية للمقارنة البصرية (iNaturalist / Wikipedia)",
        "plant_id": "بطاقة هوية النبتة",
        "scientific": "الاسم العلمي",
        "common": "الاسم الشائع",
        "vernacular": "الاسم بالدارجة المغربية",
        "confidence": "نسبة ثقة التعرف",
        "plant_info": "الملف النباتي والطبي (PFAF)",
        "family": "🌱 العائلة النباتية",
        "med_rating": "⭐ التقييم الطبي (0–5)",
        "edib_rating": "🍽️ التقييم الغذائي (0–5)",
        "range": "🗺️ الموطن الأصلي / الانتشار العالمي (PFAF)",
        "properties": "💊 الخصائص والاستعمالات الطبية",
        "morocco_sec": "السياق الإثنوبوتاني المغربي",
        "sahara_lbl": "🏜️ دراسة أقاليم الصحراء المغربية",
        "covid_lbl": "🏥 الدراسة الوطنية المغربية (كوفيد-19)",
        "not_morocco": "غير مدرجة في الدراستين الطبيتين المغربيتين المدمجتين.",
        "toxic_banner": "🚨 تنبيه السلامة والسمية",
        "safe_banner": "✅ لا توجد تنبيهات سمية مسجلة في السجلات المغربية أو PFAF.",
        "uncertain_safe_banner": "⚠️ التعرّف غير مؤكد: معلومات السمية غير موثوقة حتى يتم تأكيد النوع. لا تعتمد عليها للسلامة.",
        "src_national": "وطني",
        "src_sahara": "الصحراء",
        "chemicals": "المركبات الكيميائية الفعّالة (PubChem)",
        "chem_note": "تُترك أسماء المركبات الكيميائية بصيغتها العلمية القياسية حفاظاً على دقتها.",
        "export_sec": "📤 مشاركة وتصدير بطاقة النبتة",
        "export_png": "🖼️ تحميل البطاقة كصورة (PNG)",
        "export_pdf": "📄 تحميل البطاقة كملف (PDF)",
        "evaluate": "🎯 تقييم دقة النموذج",
        "evaluate_help": "هل التوقع الأول للنموذج صحيح لهذه النبتة؟",
        "yes": "✅ نعم، التوقع صحيح",
        "no": "❌ لا، التوقع غير صحيح",
        "thanks": "شكراً لتأكيد نتيجة النموذج! 🎉",
        "select_true": "اختر النوع الصحيح من القائمة أو اكتب اسمه العلمي:",
        "custom_sp": "أو اكتب الاسم العلمي الصحيح (مثال: Sideroxylon spinosum):",
        "submit": "📨 إرسال التصحيح",
        "saving": "جارٍ حفظ التصحيح...",
        "loading_fiche": "جارٍ تحميل بطاقة النبتة...",
        "saved": "تم حفظ التصحيح بنجاح! شكراً لمساهمتك في تحسين قاعدة البيانات 🎉",
        "save_error": "خطأ أثناء حفظ الملاحظة: ",
        "ready": "جاهز للتحليل",
        "ready_help": "ارفع صورة أو عدة صور للنبتة من الجهة الجانبية ثم اضغط على&nbsp;<b>تحليل النبتة</b>",
        "footer_disclaimer": "⚠️ قد يرتكب هذا النموذج أخطاءً. يُرجى التحقق من إجابته والتأكد من المعلومات قبل الاعتماد عليها."
    }
}

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=Cairo:wght@500;600;700;800&display=swap');

  html, body, [class*="css"] {
      font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
  }
  header[data-testid="stHeader"] {
      background: transparent !important;
  }
  .block-container {
      padding-top: 2.0rem !important;
  }
  .stApp {
      background: radial-gradient(circle at 50% -15%, #063729 0%, #0b1324 45%, #030712 100%);
      color: #f8fafc;
  }
  .top-lang-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid rgba(52, 211, 153, 0.32);
      border-radius: 999px;
      padding: 7px 16px;
      font-size: 0.85rem;
      font-weight: 700;
      color: #cbd5e1;
      backdrop-filter: blur(10px);
      margin-top: 4px;
      transition: all 0.25s ease;
  }
  .top-lang-badge:hover {
      border-color: #34d399;
      color: #ffffff;
      transform: translateY(-1px);
  }
  div[data-testid="stSelectbox"] > label {
      display: none !important;
  }
  div[data-testid="stSelectbox"] > div > div {
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.88)) !important;
      border: 1px solid rgba(52, 211, 153, 0.35) !important;
      border-radius: 14px !important;
      color: #f8fafc !important;
      font-weight: 700 !important;
      backdrop-filter: blur(12px);
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3);
      transition: all 0.25s ease !important;
      cursor: pointer !important;
  }
  div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
  div[data-testid="stSelectbox"] input {
      color: #f8fafc !important;
      -webkit-text-fill-color: #f8fafc !important;
      caret-color: #f8fafc !important;
  }
  div[data-testid="stSelectbox"] > div > div:hover {
      border-color: #4ade80 !important;
      transform: translateY(-2px);
      box-shadow: 0 0 18px rgba(74, 222, 128, 0.28);
  }
  div[data-testid="stSelectbox"] svg {
      fill: #4ade80 !important;
  }
  .hero-box {
      background: linear-gradient(135deg, rgba(6, 78, 59, 0.85), rgba(15, 118, 110, 0.75), rgba(15, 23, 42, 0.92));
      backdrop-filter: blur(14px);
      border: 1px solid rgba(74, 222, 128, 0.32);
      border-radius: 24px;
      padding: 20px 24px;
      text-align: center;
      color: white;
      margin-top: 8px;
      margin-bottom: 22px;
      box-shadow: 0 20px 45px -15px rgba(16, 185, 129, 0.28);
      transition: transform 0.3s ease, border-color 0.3s ease;
  }
  .hero-box:hover {
      border-color: rgba(74, 222, 128, 0.55);
  }
  .ood-alert-box {
      background: linear-gradient(135deg, rgba(120, 53, 15, 0.88), rgba(146, 64, 14, 0.72));
      border: 1.5px solid #fbbf24;
      border-radius: 20px;
      padding: 20px 22px;
      margin-bottom: 18px;
      color: #fef3c7;
      box-shadow: 0 14px 32px rgba(217, 119, 6, 0.25);
  }
  .model-card-primary {
      background: linear-gradient(180deg, rgba(15, 23, 42, 0.88) 0%, rgba(17, 24, 39, 0.95) 100%);
      backdrop-filter: blur(12px);
      border: 1.5px solid rgba(74, 222, 128, 0.45);
      border-radius: 22px;
      padding: 22px 22px;
      box-shadow: 0 12px 32px -10px rgba(0, 0, 0, 0.45);
      margin-bottom: 18px;
      transition: transform 0.25s ease, border-color 0.25s ease;
  }
  .model-card-primary:hover {
      transform: translateY(-3px);
      border-color: #4ade80;
  }
  .active-boost-pill {
      display: inline-block;
      background: rgba(16, 185, 129, 0.18);
      border: 1px solid rgba(52, 211, 153, 0.45);
      color: #6ee7b7;
      border-radius: 999px;
      padding: 4px 12px;
      font-size: 0.78rem;
      font-weight: 700;
      margin: 0 6px 10px 0;
  }
  .bar-wrap {
      margin: 8px 0 10px 0;
      padding: 8px 12px;
      border-radius: 12px;
      background: rgba(30, 41, 59, 0.42);
      border: 1px solid rgba(255, 255, 255, 0.05);
      transition: all 0.22s ease;
  }
  .bar-wrap:hover {
      background: rgba(30, 41, 59, 0.82);
      border-color: rgba(74, 222, 128, 0.35);
      transform: translateX(4px);
  }
  .bar-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.95rem;
      font-weight: 700;
      margin-bottom: 6px;
      color: #f8fafc;
  }
  .bar-track {
      background: rgba(2, 6, 23, 0.85);
      border-radius: 999px;
      height: 16px;
      width: 100%;
      overflow: hidden;
      border: 1px solid rgba(255, 255, 255, 0.08);
      padding: 2px;
  }
  .bar-fill-top {
      height: 10px;
      border-radius: 999px;
      background: linear-gradient(90deg, #16a34a, #22c55e, #4ade80);
  }
  .bar-fill-sub {
      height: 10px;
      border-radius: 999px;
      background: linear-gradient(90deg, #0284c7, #0d9488, #2dd4bf);
  }
  .ref-card {
      background: rgba(15, 23, 42, 0.88);
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-radius: 18px;
      padding: 10px;
      text-align: center;
      margin-bottom: 10px;
      transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
  }
  .ref-card:hover {
      transform: translateY(-4px);
      border-color: #4ade80;
      box-shadow: 0 14px 28px rgba(0, 0, 0, 0.4), 0 0 18px rgba(74, 222, 128, 0.18);
  }
  .ref-card img {
      width: 100%;
      height: 185px;
      object-fit: cover;
      border-radius: 12px;
      margin-bottom: 8px;
  }
  .ref-caption {
      font-size: 0.84rem;
      font-weight: 700;
      color: #a7f3d0;
  }
  .toxic-alert-box {
      background: linear-gradient(135deg, rgba(127, 29, 29, 0.85), rgba(153, 27, 27, 0.65));
      border: 1.5px solid #f87171;
      border-radius: 18px;
      padding: 16px 20px;
      margin: 14px 0;
      color: #fef2f2;
      box-shadow: 0 10px 26px rgba(220, 38, 38, 0.25);
  }
  .safe-alert-box {
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(52, 211, 153, 0.35);
      border-radius: 16px;
      padding: 13px 18px;
      margin: 14px 0;
      color: #a7f3d0;
      font-weight: 600;
  }
  .feedback-box {
      background: rgba(15, 23, 42, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 18px;
      padding: 18px 22px;
      margin-top: 16px;
  }
  .morocco-map-card {
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.94), rgba(6, 78, 59, 0.35));
      border: 1px solid rgba(52, 211, 153, 0.35);
      border-radius: 20px;
      padding: 18px;
      margin: 10px 0 18px 0;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
  }
  .region-pill-active {
      display: inline-block;
      background: rgba(16, 185, 129, 0.22);
      border: 1px solid #34d399;
      color: #a7f3d0;
      border-radius: 999px;
      padding: 5px 13px;
      margin: 4px 5px 4px 0;
      font-size: 0.82rem;
      font-weight: 700;
  }
  .region-pill-documented {
      display: inline-block;
      background: rgba(34, 197, 94, 0.22);
      border: 1px solid #22c55e;
      color: #bbf7d0;
      border-radius: 999px;
      padding: 5px 13px;
      margin: 4px 5px 4px 0;
      font-size: 0.82rem;
      font-weight: 700;
  }
  .region-pill-estimated {
      display: inline-block;
      background: rgba(245, 158, 11, 0.20);
      border: 1px solid #f59e0b;
      color: #fde68a;
      border-radius: 999px;
      padding: 5px 13px;
      margin: 4px 5px 4px 0;
      font-size: 0.82rem;
      font-weight: 700;
  }
  .region-pill-inactive {
      display: inline-block;
      background: rgba(30, 41, 59, 0.65);
      border: 1px solid rgba(148, 163, 184, 0.2);
      color: #94a3b8;
      border-radius: 999px;
      padding: 5px 13px;
      margin: 4px 5px 4px 0;
      font-size: 0.80rem;
  }

  .stButton>button, [data-testid="stDownloadButton"]>button, [data-testid="stFormSubmitButton"]>button {
      border-radius: 14px !important;
      font-weight: 700 !important;
      background: rgba(30, 41, 59, 0.88) !important;
      border: 1px solid rgba(148, 163, 184, 0.25) !important;
      color: #ffffff !important;
      padding: 11px 18px !important;
      transition: transform 0.18s ease, box-shadow 0.22s ease, background 0.22s ease, border-color 0.22s ease !important;
      width: 100% !important;
      cursor: pointer !important;
  }
  .stButton>button:hover, [data-testid="stDownloadButton"]>button:hover, [data-testid="stFormSubmitButton"]>button:hover {
      background: linear-gradient(135deg, #16a34a, #15803d) !important;
      border-color: #4ade80 !important;
      transform: translateY(-3px) !important;
      box-shadow: 0 12px 24px -4px rgba(34, 197, 94, 0.48) !important;
  }
  .stButton>button:active, [data-testid="stDownloadButton"]>button:active {
      transform: translateY(1px) scale(0.98) !important;
  }
  .st-key-wrong_btn_trigger button:hover {
      background: linear-gradient(135deg, #dc2626, #991b1b) !important;
      border-color: #f87171 !important;
      box-shadow: 0 12px 24px -4px rgba(220, 38, 38, 0.55) !important;
  }
  .st-key-analyse_btn button {
      background: linear-gradient(90deg, #16a34a 0%, #22c55e 50%, #10b981 100%) !important;
      border: 1.5px solid #4ade80 !important;
      border-radius: 999px !important;
      color: #ffffff !important;
      font-size: 1.05rem !important;
      font-weight: 800 !important;
      padding: 14px 24px !important;
      box-shadow: 0 8px 25px -4px rgba(34, 197, 94, 0.55) !important;
  }
  .st-key-analyse_btn button:hover {
      background: linear-gradient(90deg, #15803d 0%, #16a34a 50%, #059669 100%) !important;
      box-shadow: 0 14px 34px -2px rgba(74, 222, 128, 0.78) !important;
      transform: translateY(-3px) !important;
  }

  [data-testid="stFileUploader"] section {
      background: rgba(15, 23, 42, 0.75) !important;
      border: 1.5px dashed rgba(148, 163, 184, 0.35) !important;
      border-radius: 20px !important;
      padding: 16px !important;
      transition: all 0.25s ease !important;
  }
  [data-testid="stFileUploader"] section:hover {
      border-color: #4ade80 !important;
      background: rgba(30, 41, 59, 0.65) !important;
  }
  .preview-wrapper {
      position: relative;
      background: #ffffff;
      border-radius: 22px;
      padding: 10px;
      margin-top: 12px;
      margin-bottom: 14px;
      box-shadow: 0 14px 32px -8px rgba(0, 0, 0, 0.6);
      border: 2px solid rgba(74, 222, 128, 0.35);
      overflow: hidden;
  }
  .preview-wrapper img {
      width: 100%;
      border-radius: 14px;
      display: block;
      object-fit: contain;
      max-height: 290px;
  }
  .multi-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
      margin-top: 8px;
  }
  .multi-grid img {
      width: 100%;
      height: 125px;
      object-fit: cover;
      border-radius: 12px;
      border: 1px solid rgba(74, 222, 128, 0.35);
  }
  .ready-pill {
      position: absolute;
      top: 18px;
      right: 18px;
      background: rgba(220, 252, 231, 0.95);
      color: #15803d;
      border: 1px solid #86efac;
      border-radius: 999px;
      padding: 5px 14px;
      font-size: 0.8rem;
      font-weight: 800;
  }

  /* Main tabs: two large, clear choices (photo / search).
     The assistant lives in the floating L3CHAB circle, not in a tab. */
  .stTabs [data-baseweb="tab-list"] {
      display: flex !important;
      width: 100% !important;
      gap: 12px;
      background: linear-gradient(180deg, rgba(6,63,46,.55), rgba(10,35,27,.65));
      border: 1px solid rgba(232,220,195,.30);
      border-radius: 20px;
      padding: 8px;
      margin: 6px 0 18px;
      box-shadow: 0 14px 30px rgba(3,32,23,.32), inset 0 1px 0 rgba(255,255,255,.07);
  }
  .stTabs [data-baseweb="tab"] {
      flex: 1 1 0 !important;
      width: auto !important;
      max-width: none !important;
      justify-content: center;
      text-align: center;
      min-height: 60px;
      background: rgba(232,220,195,.07);
      border: 1.5px solid rgba(232,220,195,.22);
      border-radius: 15px;
      padding: 13px 20px;
      color: #f2fbf5 !important;
      font-size: 1.08rem;
      font-weight: 800;
      letter-spacing: .01em;
      transition: all 0.2s ease !important;
  }
  .stTabs [data-baseweb="tab"]:hover {
      border-color: rgba(167,243,208,.75) !important;
      background: rgba(14,159,110,.22) !important;
      color: #ffffff !important;
      transform: translateY(-1px);
  }
  .stTabs [aria-selected="true"] {
      background: linear-gradient(135deg, #0e9f6e, #0a5c40) !important;
      border-color: rgba(232,220,195,.85) !important;
      color: #ffffff !important;
      box-shadow: 0 10px 24px rgba(6,63,46,.5), inset 0 1px 0 rgba(255,255,255,.22);
  }
  .stTabs [data-baseweb="tab-highlight"],
  .stTabs [data-baseweb="tab-border"] { display: none !important; }
  .stTabs [data-baseweb="tab-panel"] { padding-top: 4px; }
  .stTabs [data-baseweb="tab"] > div { justify-content: center; width: 100%; text-align: center; }
  .stTabs [data-baseweb="tab"][aria-selected="false"],
  .stTabs [data-baseweb="tab"][aria-selected="false"] * { color: #eaf7ee !important; opacity: 1 !important; }
  /* Mode selector (radio with stable values, replaces st.tabs so the
     active mode survives a language switch): pill look like the tabs. */
  .st-key-active_mode [data-testid="stRadio"] > div,
  div[data-testid="stRadio"].st-key-active_mode > div { gap: 12px !important; width: 100%; }
  .st-key-active_mode label[data-baseweb="radio"] {
      flex: 1 1 0; justify-content: center; text-align: center;
      min-height: 60px; align-items: center;
      background: rgba(232,220,195,.07);
      border: 1.5px solid rgba(232,220,195,.22);
      border-radius: 15px; padding: 13px 20px; margin: 0 !important;
      color: #f2fbf5 !important; font-size: 1.08rem; font-weight: 800;
      cursor: pointer; transition: all 0.2s ease;
  }
  .st-key-active_mode label[data-baseweb="radio"]:has(input:checked) {
      background: linear-gradient(135deg, #0e9f6e, #0a5c40) !important;
      border-color: rgba(232,220,195,.85) !important; color: #ffffff !important;
      box-shadow: 0 10px 24px rgba(6,63,46,.5);
  }
  .st-key-active_mode label[data-baseweb="radio"] > div:first-child { display: none !important; }
  /* Upload dropzone + search inputs: one clean, generous surface */
  [data-testid="stFileUploaderDropzone"] {
      border: 1.8px dashed rgba(167,243,208,.55) !important;
      border-radius: 20px !important;
      background: radial-gradient(420px 170px at 50% 0%, rgba(14,159,110,.20), transparent 65%),
                  rgba(6,63,46,.35) !important;
      padding: 18px 16px !important;
      min-height: 90px !important;
      display: flex !important; align-items: center !important;
      justify-content: center !important; flex-wrap: wrap !important;
      gap: 10px !important;
  }
  [data-testid="stFileUploaderDropzone"]:hover {
      border-color: #a7f3d0 !important;
      background: radial-gradient(420px 170px at 50% 0%, rgba(14,159,110,.30), transparent 65%),
                  rgba(6,63,46,.45) !important;
  }
  [data-testid="stFileUploaderDropzoneInstructions"] { display: none !important; }
  /* Uploaded-file list keeps full width inside the flex dropzone */
  [data-testid="stFileUploader"] ul,
  [data-testid="stFileUploaderFile"] {
      flex: 1 1 100% !important; width: 100% !important; }
  /* Uploaded-file delete (×) button must stay visible/clickable:
     earlier broad uploader CSS hid it (width 0 in browser). */
  [data-testid="stFileUploaderFile"] button,
  [data-testid="stFileUploader"] ul button,
  [data-testid="stFileUploader"] button[aria-label*="Delete"],
  [data-testid="stFileUploader"] button[aria-label*="Remove"],
  [data-testid="stFileUploader"] button[title*="Delete"],
  [data-testid="stFileUploader"] button[title*="Remove"] {
      display: inline-flex !important; visibility: visible !important;
      opacity: 1 !important; pointer-events: auto !important;
      width: 28px !important; min-width: 28px !important; max-width: 28px !important;
      height: 28px !important; min-height: 28px !important; max-height: 28px !important;
      align-items: center !important; justify-content: center !important;
      padding: 0 !important; margin: 0 4px !important; flex: 0 0 auto !important;
      border-radius: 50% !important;
      background: rgba(148,163,184,.18) !important;
      border: 1px solid rgba(148,163,184,.45) !important;
      color: #e2e8f0 !important; box-shadow: none !important;
      font-size: 0 !important; line-height: 1 !important; overflow: hidden !important;
  }
  /* No text overlay may ever land on the delete (×) button: the
     localized Upload ::after below is scoped away from it, and this
     reset kills any inherited/generated content regardless. */
  [data-testid="stFileUploaderFile"] button::after,
  [data-testid="stFileUploaderFile"] button::before,
  [data-testid="stFileUploader"] ul button::after,
  [data-testid="stFileUploader"] ul button::before,
  [data-testid="stFileUploader"] button[aria-label*="Delete"]::after,
  [data-testid="stFileUploader"] button[aria-label*="Remove"]::after {
      content: none !important; display: none !important;
  }
  [data-testid="stFileUploaderFile"] button:hover,
  [data-testid="stFileUploader"] ul button:hover {
      background: rgba(248,113,113,.25) !important;
      border-color: rgba(248,113,113,.6) !important; color: #ffffff !important;
  }
  [data-testid="stFileUploaderFile"] button svg,
  [data-testid="stFileUploader"] ul button svg {
      display: block !important; visibility: visible !important;
      width: 14px !important; height: 14px !important; opacity: 1 !important;
      color: inherit !important; fill: currentColor !important;
  }
  /* Browse/Upload button only — never the uploaded-file delete (×),
     which can live inside the dropzone element in newer Streamlit. */
  [data-testid="stFileUploaderDropzone"] button:not([data-testid="stFileUploaderFile"] button):not([aria-label*="Delete"]):not([aria-label*="Remove"]):not([title*="Delete"]):not([title*="Remove"]) {
      border-radius: 999px !important;
      height: 36px !important; min-height: 36px !important; max-height: 36px !important;
      width: auto !important; max-width: 200px !important;
      flex: 0 0 auto !important; align-self: center !important;
      font-size: 14px !important; font-weight: 700 !important;
      line-height: 1 !important; padding: 6px 18px !important;
      background: linear-gradient(135deg, #0e9f6e, #0a5c40) !important;
      color: #ffffff !important; border: 1px solid rgba(232,220,195,.6) !important;
      box-shadow: 0 4px 14px -4px rgba(14,159,110,.55) !important;
  }
  [data-testid="stTextInput"] input {
      min-height: 56px !important; font-size: 1.05rem !important;
      border-radius: 999px !important; padding-inline: 22px !important;
      border: 1.5px solid rgba(232,220,195,.45) !important;
      background: rgba(4,36,26,.82) !important; color: #ffffff !important;
  }
  [data-testid="stTextInput"] input:focus {
      border-color: #0e9f6e !important;
      box-shadow: 0 0 0 3px rgba(14,159,110,.30) !important;
  }
  div[data-testid="stSelectbox"] > div > div {
      min-height: 56px !important; border-radius: 999px !important;
      border: 1.5px solid rgba(232,220,195,.4) !important;
  }

  .plant-section-heading {
      display: flex;
      align-items: center;
      gap: 11px;
      margin: 20px 0 12px 0;
      padding: 12px 16px;
      border-radius: 15px;
      background: linear-gradient(100deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.78));
      border: 1px solid rgba(148, 163, 184, 0.22);
      color: #f8fafc;
      font-size: 1.06rem;
      font-weight: 800;
  }
  .plant-section-heading .section-mark {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 32px;
      height: 32px;
      border-radius: 10px;
      background: rgba(52, 211, 153, 0.14);
      border: 1px solid rgba(52, 211, 153, 0.32);
      color: #6ee7b7;
      flex: 0 0 32px;
  }
  .plant-info-card {
      position: relative;
      min-height: 90px;
      height: calc(100% - 10px);
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.84) 60%, rgba(17, 24, 39, 0.96) 100%);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 17px;
      padding: 16px 19px 17px 21px;
      margin: 6px 0 12px 0;
      box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
      transition: transform 0.24s ease, border-color 0.24s ease;
  }
  .plant-info-card::before {
      content: "";
      position: absolute;
      top: 12px;
      bottom: 12px;
      left: 0;
      width: 4px;
      border-radius: 0 5px 5px 0;
      background: linear-gradient(180deg, #4ade80, #0d9488);
  }
  .plant-info-card:hover {
      transform: translateY(-4px);
      border-color: rgba(74, 222, 128, 0.65);
  }
  .plant-info-title {
      display: block;
      font-size: .79rem;
      color: #6ee7b7;
      font-weight: 800;
      margin-bottom: 7px;
  }
  .plant-info-value {
      font-size: .97rem;
      line-height: 1.72;
      color: #f1f5f9;
      overflow-wrap: anywhere;
      white-space: pre-wrap;
  }
  .chemical-panel {
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.78));
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-radius: 18px;
      padding: 15px 17px;
      margin: 8px 0 16px 0;
  }
  .chemical-pill {
      display: inline-block;
      direction: ltr;
      background: rgba(30, 41, 59, 0.9);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 10px;
      padding: 7px 12px;
      margin: 5px 6px 5px 0;
      color: #bae6fd;
      font-size: .84rem;
      font-weight: 700;
  }
  [dir="rtl"] .plant-info-card {
      padding: 16px 21px 17px 19px;
      text-align: right;
  }
  [dir="rtl"] .plant-info-card::before {
      left: auto;
      right: 0;
      border-radius: 5px 0 0 5px;
  }
  [dir="rtl"] .bar-wrap:hover {
      transform: translateX(-4px);
  }

  /* ===== Morocco Flora AI — unified botanical palette (2026-12-14) ===== */
  :root {
      --flora-deep: #052e22;
      --flora-green: #0b6e4f;
      --flora-emerald: #10b981;
      --flora-mint: #6ee7b7;
      --flora-sand: #e7c98a;
      --flora-sand-soft: rgba(231, 201, 138, 0.16);
      --flora-ink: #07131f;
      --flora-card: rgba(13, 30, 38, 0.88);
      --flora-border: rgba(110, 231, 183, 0.28);
      --flora-text: #f4fbf7;
      --flora-muted: #b7cdc2;
      --flora-radius: 18px;
      --flora-shadow: 0 14px 34px rgba(0, 0, 0, 0.38);
  }
  html, body { overflow-x: hidden !important; }
  .stApp {
      background:
          radial-gradient(circle at 85% -10%, rgba(231,201,138,0.14) 0%, transparent 34%),
          radial-gradient(circle at 50% -15%, #0a4a36 0%, #0a1a26 48%, #040b12 100%) !important;
      color: var(--flora-text) !important;
  }
  .block-container { max-width: 1180px; padding-left: 1rem; padding-right: 1rem; }
  img { max-width: 100%; }
  .hero-box {
      background: linear-gradient(135deg, rgba(5,46,34,0.96), rgba(11,110,79,0.88) 55%, rgba(7,19,31,0.96)) !important;
      border: 1px solid var(--flora-border) !important;
      border-radius: 26px !important;
      box-shadow: var(--flora-shadow) !important;
      padding: 26px 22px 20px !important;
  }
  .stat-chips {
      display: flex; flex-wrap: wrap; gap: 8px; justify-content: center;
      margin-top: 16px;
  }
  .stat-chip {
      display: inline-flex; align-items: center; gap: 7px;
      background: rgba(4, 20, 16, 0.55);
      border: 1px solid rgba(231, 201, 138, 0.45);
      color: #f3e5c3; border-radius: 999px;
      padding: 7px 15px; font-size: 0.86rem; font-weight: 700;
      backdrop-filter: blur(8px);
  }
  .stat-chip b { color: var(--flora-sand); font-size: 0.98rem; }
  .model-card-primary, .plant-info-card, .morocco-map-card, .feedback-box, .chemical-panel {
      background: linear-gradient(150deg, var(--flora-card), rgba(7, 24, 30, 0.94)) !important;
      border: 1px solid var(--flora-border) !important;
      border-radius: var(--flora-radius) !important;
      box-shadow: var(--flora-shadow) !important;
  }
  .plant-section-heading {
      background: linear-gradient(100deg, rgba(5,46,34,0.95), rgba(11,110,79,0.55)) !important;
      border: 1px solid var(--flora-border) !important;
      border-radius: 15px !important;
  }
  .confidence-track {
      height: 12px; border-radius: 999px; margin-top: 9px;
      background: rgba(255,255,255,0.10); overflow: hidden;
      border: 1px solid rgba(255,255,255,0.08);
  }
  .confidence-fill { height: 100%; border-radius: 999px; transition: width .5s ease; }
  .bar-rank {
      display: inline-flex; align-items: center; justify-content: center;
      width: 26px; height: 26px; border-radius: 50%; flex: 0 0 26px;
      background: var(--flora-sand-soft); border: 1px solid rgba(231,201,138,0.55);
      color: var(--flora-sand); font-size: 0.82rem; font-weight: 800;
  }
  .bar-name { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .bar-name i { overflow-wrap: anywhere; }
  .map-legend {
      display: flex; flex-wrap: wrap; gap: 7px 14px; justify-content: center;
      margin-top: 12px; font-size: 0.8rem; color: var(--flora-muted); font-weight: 600;
  }
  .map-legend .swatch {
      display: inline-block; width: 13px; height: 13px; border-radius: 4px;
      margin-inline-end: 5px; vertical-align: -2px;
      border: 1px solid rgba(255,255,255,0.35);
  }
  /* Tap targets + inputs */
  .stButton > button, [data-testid="stDownloadButton"] > button,
  [data-testid="stFormSubmitButton"] > button {
      min-height: 48px !important; border-radius: 14px !important;
  }
  .stTabs [data-baseweb="tab"] { min-height: 48px !important; }
  div[data-testid="stSelectbox"] > div > div { min-height: 48px !important; }
  [data-testid="stTextInput"] input {
      min-height: 48px !important; font-size: 1rem !important;
      background: rgba(7, 24, 30, 0.92) !important; color: var(--flora-text) !important;
      border: 1px solid var(--flora-border) !important; border-radius: 14px !important;
  }
  [data-testid="stTextInput"] input::placeholder { color: #8fb3a4 !important; }
  /* Mobile */
  @media (max-width: 720px) {
      .block-container { padding: 0.8rem 0.65rem 2rem !important; }
      .hero-box { padding: 20px 14px 16px !important; border-radius: 20px !important; }
      .hero-box h1 { font-size: 1.55rem !important; line-height: 1.35 !important; }
      .stat-chip { font-size: 0.78rem; padding: 6px 11px; }
      div[data-testid="stHorizontalBlock"] {
          flex-direction: column !important; gap: 0.6rem !important;
      }
      div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
          width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;
      }
      .stTabs [data-baseweb="tab-list"] {
          gap: 8px; padding: 6px; border-radius: 17px; margin-bottom: 14px;
      }
      .stTabs [data-baseweb="tab"] {
          padding: 12px 8px !important; font-size: 0.98rem !important;
          min-height: 58px; white-space: normal !important;
          text-align: center; line-height: 1.45;
      }
      .plant-info-card { min-height: 0 !important; padding: 14px 16px !important; }
      .plant-info-value { font-size: 1rem !important; }
      .bar-header { font-size: 0.9rem !important; }
      .ref-card img { height: 170px !important; }
      .morocco-map-card { padding: 12px !important; }
      .top-lang-badge { font-size: 0.8rem; padding: 6px 12px; }
  }
</style>
""", unsafe_allow_html=True)

for k in (
    "top5", "feedback_sent", "img_bytes", "chemicals", "ref_photos",
    "is_ood", "ood_override", "gradcam_pair", "prev_model_key",
    "used_geo_region", "used_fusion_count", "upload_signature"
):
    if k not in st.session_state:
        st.session_state[k] = None

if "ui_theme" not in st.session_state:
    st.session_state["ui_theme"] = "dark"
top_left, top_mid, top_right, top_theme = st.columns([2.0, 1.25, 0.85, 0.55])
with top_theme:
    _is_light = st.session_state["ui_theme"] == "light"
    if st.button("🌙" if _is_light else "☀️", key="ui_theme_toggle",
                 help="Dark / Light mode", use_container_width=True):
        st.session_state["ui_theme"] = "dark" if _is_light else "light"
        st.rerun()
with top_left:
    st.markdown(
        '<div class="top-lang-badge">🌿 Morocco Flora AI</div>',
        unsafe_allow_html=True
    )
with top_right:
    _old_lang_labels = {"🇲🇦 العربية": "العربية", "🇫🇷 Français": "Français",
                        "🇬🇧 English": "English"}
    if st.session_state.get("site_language") in _old_lang_labels:
        st.session_state["site_language"] = _old_lang_labels[st.session_state["site_language"]]
    language_label = st.selectbox(
        "Language",
        list(LANGUAGES.keys()),
        index=0,
        key="site_language",
        label_visibility="collapsed"
    )

LANG = LANGUAGES[language_label]
if st.session_state.get("_prev_lang") not in (None, LANG):
    # Both mode panels stay mounted (inactive hidden by CSS); a language
    # switch could leave PFAF/export/ask-button labels in the previous
    # language in the hidden panel. One extra rerun flushes stale deltas
    # so every label recomputes from the current LANG.
    st.session_state["_prev_lang"] = LANG

    st.rerun()
st.session_state["_prev_lang"] = LANG

# Localize ONLY the dropzone browse button label (Streamlit renders
# "Upload" in every UI language). The uploaded-file delete (x) button
# can live INSIDE stFileUploaderDropzone (inside stFileUploaderFile),
# so every selector below explicitly excludes it — otherwise the
# ::after label lands on the delete button as a garbled green circle.
_upload_lbl = {"ar": "ارفع صورة", "fr": "Choisir une image", "en": "Upload"}.get(LANG, "Upload")
_browse_btn = ('[data-testid="stFileUploaderDropzone"] '
               'button:not([data-testid="stFileUploaderFile"] button)'
               ':not([aria-label*="Delete"]):not([aria-label*="Remove"])'
               ':not([title*="Delete"]):not([title*="Remove"])')
st.markdown(f"""<style>
  {_browse_btn} {{ font-size: 0 !important; position: relative; }}
  {_browse_btn} > * {{ display: none !important; }}
  {_browse_btn}::after {{
      content: "{_upload_lbl}"; font-size: 14px; font-weight: 700;
      line-height: 1; color: #ffffff; pointer-events: none; white-space: nowrap;
  }}
</style>""", unsafe_allow_html=True)

if st.session_state.get("ui_theme") == "light":
    st.markdown("""<style>
  .stApp {
      background: radial-gradient(circle at 85% -10%, rgba(231,201,138,0.35) 0%, transparent 34%),
                  linear-gradient(180deg, #f4faf6 0%, #e7f3ec 55%, #dcefe3 100%) !important;
      color: #10231b !important;
  }
  .top-lang-badge { background: rgba(255,255,255,0.85) !important; color: #0b3d2c !important;
      border-color: rgba(11,110,79,0.45) !important; }
  .hero-box { background: linear-gradient(135deg, #0a5c40, #0e9f6e 60%, #0b6e4f) !important; }
  .model-card-primary, .plant-info-card, .morocco-map-card, .feedback-box, .chemical-panel {
      background: linear-gradient(150deg, #ffffff, #eef7f1) !important;
      border-color: rgba(11,110,79,0.35) !important;
      box-shadow: 0 14px 34px rgba(6,63,46,0.14) !important; color: #10231b !important; }
  .plant-info-value { color: #10231b !important; }
  .plant-section-heading { background: linear-gradient(100deg, #dff2e6, #cdeedd) !important;
      border-color: rgba(11,110,79,0.35) !important; color: #0b3d2c !important; }
  .stApp h2, .stApp h3, .stApp h4 { color: #0b3d2c !important; }
  [data-testid="stMarkdownContainer"] { color: #10231b; }
  .hero-box [data-testid="stMarkdownContainer"], .hero-box p { color: #eafff3 !important; }
  .stTabs [data-baseweb="tab-list"] {
      background: linear-gradient(180deg, #ffffff, #e7f3ec) !important;
      border-color: rgba(11,110,79,0.35) !important;
      box-shadow: 0 14px 30px rgba(6,63,46,0.14) !important; }
  .stTabs [data-baseweb="tab"] { background: rgba(11,110,79,0.07) !important;
      border-color: rgba(11,110,79,0.30) !important; color: #0b3d2c !important; }
  .stTabs [data-baseweb="tab"]:hover { background: rgba(14,159,110,0.18) !important; color: #063f2e !important; }
  .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #0e9f6e, #0a5c40) !important;
      color: #ffffff !important; }
  [data-testid="stTextInput"] input { background: #ffffff !important; color: #10231b !important;
      border-color: rgba(11,110,79,0.45) !important; }
  [data-testid="stTextInput"] input::placeholder { color: #5b7a6c !important; }
  div[data-testid="stSelectbox"] > div > div { background: #ffffff !important;
      color: #10231b !important; border-color: rgba(11,110,79,0.45) !important; }
  div[data-testid="stSelectbox"] input { color: #10231b !important; -webkit-text-fill-color: #10231b !important; }
  [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
      background: #ffffff !important; color: #10231b !important; }
  [data-testid="stFileUploaderDropzone"] {
      background: radial-gradient(420px 170px at 50% 0%, rgba(14,159,110,.14), transparent 65%),
                  rgba(255,255,255,.85) !important;
      border-color: rgba(11,110,79,.55) !important; color: #10231b !important; }
  [data-testid="stFileUploaderDropzone"] * { color: #23483a !important; }
  [data-testid="stFileUploaderDropzone"] button:not([data-testid="stFileUploaderFile"] button) { color: #ffffff !important; }
  [data-testid="stFileUploaderFile"] button {
      background: rgba(100,116,139,.14) !important;
      border-color: rgba(100,116,139,.45) !important; color: #334155 !important; }
  .stButton > button, [data-testid="stDownloadButton"] > button,
  [data-testid="stFormSubmitButton"] > button {
      background: #ffffff !important; color: #0b3d2c !important;
      border: 1.5px solid rgba(11,110,79,0.5) !important; }
  .stButton > button:hover { background: #e7f3ec !important; }
  .st-key-l3chab_fab button, .st-key-l3chab_close button,
  [class*="st-key-l3chab_ask_"] button { color: #ffffff !important; }
  .confidence-track { background: rgba(11,110,79,0.15) !important;
      border-color: rgba(11,110,79,0.20) !important; }
  .bar-header, .bar-name { color: #10231b !important; }
  .map-legend { color: #23483a !important; }
  .region-pill-documented { color: #14532d !important; background: rgba(34,197,94,.18) !important; }
  .region-pill-estimated { color: #92400e !important; background: rgba(245,158,11,.18) !important; }
  .region-pill-inactive { color: #475569 !important; background: rgba(148,163,184,.15) !important; }
  .st-key-active_mode label[data-baseweb="radio"] { color: #0b3d2c !important;
      background: rgba(11,110,79,.07); border-color: rgba(11,110,79,.30) !important; }
  .st-key-active_mode label[data-baseweb="radio"]:has(input:checked) { color: #ffffff !important; }
  [data-testid="stExpander"] { background: #ffffff !important; color: #10231b !important;
      border-color: rgba(11,110,79,0.35) !important; }
  [data-testid="stCaptionContainer"], .stCaption { color: #46655a !important; }
  </style>""", unsafe_allow_html=True)

def _on_geo_region_change():
    st.session_state["selected_geo_region_key"] = st.session_state.get(
        "geo_prior_region_select", "all"
    )

def _on_model_change():
    # Only a real user interaction fires this callback, so this is the
    # single place where the persistent model choice is updated.
    st.session_state["selected_model_key"] = st.session_state.get(
        "active_model_selector", "morocco_750"
    )

with top_mid:
    model_keys = list(MODELS.keys())
    # Root cause of the reset: Streamlit re-creates the selectbox widget
    # when its rendered options change (format_func labels are translated),
    # and the re-created widget falls back to index 0 on the next rerun
    # (e.g. search Enter after a language change), overwriting the widget
    # state. So the widget state is NOT the source of truth:
    # "selected_model_key" is, updated only via on_change, and the widget
    # is re-seeded from it before instantiation on every run.
    if st.session_state.get("selected_model_key") not in model_keys:
        st.session_state["selected_model_key"] = "morocco_750"
    st.session_state["active_model_selector"] = st.session_state["selected_model_key"]
    selected_model_key = st.selectbox(
        "Model",
        model_keys,
        index=model_keys.index(st.session_state["selected_model_key"]),
        format_func=lambda k: MODELS[k][LANG],
        key="active_model_selector",
        on_change=_on_model_change,
        label_visibility="collapsed"
    )
    # A widget re-creation may return index 0 without firing on_change;
    # trust the persistent key unless the callback recorded a user change.
    selected_model_key = st.session_state["selected_model_key"]

if st.session_state.prev_model_key is not None and st.session_state.prev_model_key != selected_model_key:
    for k in ("top5", "feedback_sent", "chemicals", "ref_photos", "is_ood", "ood_override", "gradcam_pair", "used_geo_region", "used_fusion_count"):
        st.session_state[k] = None
st.session_state.prev_model_key = selected_model_key

def tr(key):
    return TEXT[LANG].get(key, TEXT["en"].get(key, key))

def display_sci_name(raw_name: str) -> str:
    return str(raw_name).replace("_", " ").strip()

def is_truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    return str(val).strip().lower() in ("true", "1", "yes", "vrai")

def _normalize_search_text(text: str) -> str:
    s = str(text or "").lower().strip()
    s = re.sub(r"[أإآ]", "ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي")
    s = re.sub(r"[\u064b-\u0652]", "", s)  # Arabic diacritics
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s

def _search_name_variants(value) -> list:
    """Split a name field into comparable variants (commas, slashes, parens)."""
    raw = str(value or "")
    if not raw or raw.lower() in ("nan", "none"):
        return []
    parts = re.split(r"[,/|;()\[\]]", raw)
    out = []
    for part in parts:
        v = _normalize_search_text(part)
        if v:
            out.append(v)
            if v.startswith("ال") and len(v) > 3:
                out.append(v[2:])
    return out

def _search_rank(row, q_clean: str) -> int:
    """0 exact name, 1 name starts-with, 2 word starts-with,
    3 name contains, 4 matched only in the full text blob.
    Fixes e.g. الزيتون ranking Chamaerops humilis above Olea europaea."""
    if not q_clean:
        return 4
    q_variants = {q_clean}
    if q_clean.startswith("ال") and len(q_clean) > 3:
        q_variants.add(q_clean[2:])
    name_values = [
        row.get("scientific_name"), row.get("class_name"),
        row.get("common_name_ar"), row.get("common_name_fr"),
        row.get("common_name_en"), row.get("Common Name"), row.get("common_name"),
        row.get("moroccan_vernacular_name"), row.get("covid_vernacular"),
    ]
    sci = str(row.get("scientific_name", "")).lower()
    name_values += [v for k, v in ARABIC_MOROCCAN_ALIASES.items() if k in sci]
    variants = []
    for val in name_values:
        variants.extend(_search_name_variants(val))
        # alias strings are space-separated token lists
        for tok in _normalize_search_text(val).split():
            variants.append(tok)
            if tok.startswith("ال") and len(tok) > 3:
                variants.append(tok[2:])
    best = 4
    for v in variants:
        for q in q_variants:
            if v == q:
                return 0
            if v.startswith(q):
                best = min(best, 1)
            elif any(w.startswith(q) for w in v.split()):
                best = min(best, 2)
            elif q in v:
                best = min(best, 3)
    return best

def _split_text_chunks(text: str, max_len: int = 1300):
    chunks = []
    remaining = text.strip()
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break
        cut = max(
            remaining.rfind("\n", 0, max_len),
            remaining.rfind(". ", 0, max_len),
            remaining.rfind("; ", 0, max_len),
            remaining.rfind(", ", 0, max_len),
            remaining.rfind(" ", 0, max_len),
        )
        if cut < 200:
            cut = max_len
        else:
            cut += 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    return chunks

def _google_translate_chunk(chunk: str, target: str) -> str:
    params = urllib.parse.urlencode({
        "client": "gtx",
        "sl": "auto",
        "tl": target,
        "dt": "t",
        "q": chunk,
    })
    url = f"https://translate.googleapis.com/translate_a/single?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    parts = [seg[0] for seg in payload[0] if seg and seg[0]]
    return "".join(parts).strip()


# Offline fallback for PFAF range/description headers and common terms:
# if Google Translate fails, the Arabic/French fiche must not stay fully
# English (live audit deduction). Longest keys replaced first.
_RANGE_TERM_TR = {
    "ar": {
        "TEMPERATE ASIA": "آسيا المعتدلة", "TROPICAL ASIA": "آسيا الاستوائية",
        "ASIA": "آسيا", "EUROPE": "أوروبا", "AFRICA": "أفريقيا",
        "NORTHERN AMERICA": "أمريكا الشمالية", "SOUTHERN AMERICA": "أمريكا الجنوبية",
        "AUSTRALASIA": "أسترالاسيا", "PACIFIC": "المحيط الهادئ",
        "Mediterranean": "البحر الأبيض المتوسط", "North Africa": "شمال أفريقيا",
        "Canary Islands": "جزر الكناري", "Madeira Islands": "جزر ماديرا",
        "Saudi Arabia": "المملكة العربية السعودية", "Former Yugoslavia": "يوغوسلافيا السابقة",
        "Morocco": "المغرب", "Algeria": "الجزائر", "Tunisia": "تونس", "Libya": "ليبيا",
        "Egypt": "مصر", "Spain": "إسبانيا", "Portugal": "البرتغال", "France": "فرنسا",
        "Italy": "إيطاليا", "Greece": "اليونان", "Turkey": "تركيا", "Cyprus": "قبرص",
        "Israel": "إسرائيل", "Jordan": "الأردن", "Yemen": "اليمن", "Lebanon": "لبنان",
        "Syria": "سوريا", "Iraq": "العراق", "Iran": "إيران", "Crete": "كريت",
        "Albania": "ألبانيا", "Madagascar": "مدغشقر", "Mauritius": "موريشيوس",
        "Reunion": "ريونيون", "including": "بما في ذلك", "native to": "موطنه الأصلي",
        "widely distributed": "واسع الانتشار", "cultivated": "يُزرع", "shrub": "شجيرة",
        "tree": "شجرة", "perennial": "معمّر", "annual": "حولي", "leaves": "الأوراق",
        "flowers": "الأزهار", "fruits": "الثمار", "seeds": "البذور", "roots": "الجذور",
    },
    "fr": {
        "TEMPERATE ASIA": "Asie tempérée", "TROPICAL ASIA": "Asie tropicale",
        "ASIA": "Asie", "EUROPE": "Europe", "AFRICA": "Afrique",
        "NORTHERN AMERICA": "Amérique du Nord", "SOUTHERN AMERICA": "Amérique du Sud",
        "AUSTRALASIA": "Australasie", "PACIFIC": "Pacifique",
        "Mediterranean": "Méditerranée", "North Africa": "Afrique du Nord",
        "Canary Islands": "îles Canaries", "Madeira Islands": "îles Madère",
        "Saudi Arabia": "Arabie saoudite", "Former Yugoslavia": "ex-Yougoslavie",
        "Morocco": "Maroc", "Algeria": "Algérie", "Tunisia": "Tunisie", "Libya": "Libye",
        "Egypt": "Égypte", "Spain": "Espagne", "Portugal": "Portugal", "Italy": "Italie",
        "Greece": "Grèce", "Turkey": "Turquie", "Cyprus": "Chypre", "Jordan": "Jordanie",
        "Yemen": "Yémen", "Lebanon": "Liban", "Syria": "Syrie", "Iraq": "Irak",
        "including": "y compris", "native to": "originaire de",
        "widely distributed": "largement répandu", "cultivated": "cultivé",
        "shrub": "arbuste", "tree": "arbre", "perennial": "vivace", "annual": "annuelle",
        "leaves": "feuilles", "flowers": "fleurs", "fruits": "fruits",
        "seeds": "graines", "roots": "racines",
    },
}

def _range_fallback_translate(text, target):
    mapping = _RANGE_TERM_TR.get(target) or {}
    out = str(text)
    for en in sorted(mapping, key=len, reverse=True):
        out = re.sub(r"\b" + re.escape(en) + r"\b", mapping[en], out)
    return out

_TRANSLATE_CACHE = {}

def translate_botanical_text(value, target):
    # Manual cache storing ONLY successes: st.cache_data also cached the
    # English fallback when Google Translate failed, so PFAF properties
    # stayed English in the Arabic fiche for 24h (final live test).
    if value is None:
        return value
    original = str(value).strip()
    if not original or original in ("—", "nan", "None") or target == "en":
        return original
    _key = (original, target)
    if _key in _TRANSLATE_CACHE:
        return _TRANSLATE_CACHE[_key]
    try:
        chunks = _split_text_chunks(original, max_len=1300)
        out = "\n".join(_google_translate_chunk(c, target) for c in chunks)
        if out and out != original:
            _TRANSLATE_CACHE[_key] = out
            return out
        # Translate returned the source unchanged: offline dictionary
        # fallback so range/description headers are not left English.
        return _range_fallback_translate(original, target)
    except Exception:
        return _range_fallback_translate(original, target)

def resolve_asset_file(base_dir: Path, filename: str) -> str:
    local_path = base_dir / filename
    if local_path.exists():
        return str(local_path)
    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)

ARABIC_MOROCCAN_ALIASES = {
    "artemisia absinthium": "الشيبة شيبة chiba absinthe",
    "artemisia arborescens": "الشيبة شيبة chiba",
    "artemisia herba-alba": "الشيح شيح chih",
    "rosmarinus officinalis": "أزير ازير إكليل الجبل اكليل الجبل azir romarin rosemary",
    "salvia rosmarinus": "أزير ازير إكليل الجبل azir romarin rosemary",
    "mentha pulegium": "فليو fliou pouliot",
    "mentha spicata": "النعناع نعناع naanaa menthe",
    "mentha piperita": "النعناع الفلفلي نعناع",
    "thymus": "الزعتر زعتر زعيترة zaatar zaitra thym thyme",
    "origanum": "الزعتر زعيترة مرددوش zaatar origan",
    "peganum harmala": "الحرمل حرمل harmel",
    "aloe vera": "الصبار صبار ألوفيرا",
    "lavandula": "الخزامى خزامى khzama lavande lavender",
    "salvia officinalis": "السالمية سالمية الميرمية salmiya sauge",
    "alpinia officinarum": "خنجلان خولنجان khoudenjal",
    "zingiber officinale": "سكنجبير الزنجبيل زنجبيل skenjbir gingembre ginger",
    "curcuma longa": "الخرقوم خرقوم كركم kherkoum curcuma turmeric",
    "cinnamomum": "القرفة قرفة karfa cannelle cinnamon",
    "syzygium aromaticum": "القرنفل قرنفل عود النوار qronfel girofle",
    "trigonella foenum-graecum": "الحلبة حلبة helba fenugrec",
    "nigella sativa": "السانوج الحبة السوداء حبة البركة sanouj nigelle",
    "linum usitatissimum": "زريعة الكتان كتان zriat lktan lin",
    "lepidium sativum": "حب الرشاد رشاد hab rchad",
    "foeniculum vulgare": "النافع نافع البسباس nafaa fenouil",
    "pimpinella anisum": "حبة حلاوة ينسون habbat hlawa anis",
    "cuminum cyminum": "الكمون كمون kamoun cumin",
    "coriandrum sativum": "القزبر قزبر kosbor coriandre",
    "petroselinum crispum": "المعدنوس معدنوس maadnous persil",
    "ocimum basilicum": "الحبق حبق ريحان hbaq basilic",
    "matricaria chamomilla": "البابونج بابونج babounj camomille",
    "verbena officinalis": "اللويزة لويزة lwiza verveine",
    "aloysia citrodora": "اللويزة لويزة lwiza verveine",
    "juniperus": "العرعار عرعار araar genevrier",
    "capparis spinosa": "الكبار كبار kabbar caprier",
    "euphorbia": "الدغموس دغموس daghmous euphorbe",
    "ziziphus lotus": "السدرة النبق سدر sedra jujubier",
    "argania spinosa": "أركان اركان أرغان argan arganier",
    "sideroxylon spinosum": "أركان اركان أرغان argan arganier",
    "olea europaea": "الزيتون زيتون zitoun olivier",
    "punica granatum": "الرمان رمان romman grenadier",
    "ficus carica": "الكرموس التين تين karmos figuier",
    "urtica dioica": "الحريكة حريكة القراص harriga ortie",
    "malva": "البقولة الخبيزة خبيزة bakoula mauve",
    "portulaca oleracea": "الرجلة رجلة rejla pourpier",
    "laurus nobilis": "ورقة سيدنا موسى الرند rand laurier",
    "myrtus communis": "الريحان ريحان rihan myrte",
    "pistacia lentiscus": "الضرو ضرو drou lentisque",
    "ceratonia siliqua": "الخروب خروب kharroub caroubier",
    "opuntia ficus-indica": "الهندية الصبار هندية hendiya figue de barbarie",
    "allium sativum": "الثومة ثوم touma ail",
    "allium cepa": "البصلة بصل basla oignon",
}

def prepare_species_dataframe(csv_path: str):
    df = pd.read_csv(csv_path, low_memory=False)
    if "scientific_name" not in df.columns:
        if "clean_scientific_name" in df.columns:
            df["scientific_name"] = df["clean_scientific_name"]
        elif "Scientific Name" in df.columns:
            df["scientific_name"] = df["Scientific Name"]
        elif "class_name" in df.columns:
            df["scientific_name"] = df["class_name"].apply(display_sci_name)

    df["scientific_name"] = df["scientific_name"].astype(str).apply(display_sci_name)
    df = df.drop_duplicates(subset=["scientific_name"]).copy()

    lookup = {}
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        sname = str(row_dict.get("scientific_name", "")).strip()
        cname = str(row_dict.get("class_name", "")).strip()
        if sname:
            lookup[sname] = row_dict
            lookup[sname.replace(" ", "_")] = row_dict
        if cname:
            lookup[cname] = row_dict
            lookup[display_sci_name(cname)] = row_dict

    search_cols = [
        "scientific_name", "class_name", "Common Name", "common_name",
        "common_name_en", "common_name_fr", "common_name_ar",
        "Family", "family", "moroccan_vernacular_name", "covid_vernacular",
        "therapeutic_use_morocco", "Medicinal Properties", "medicinal_uses",
        "native_range", "Native Range", "description",
        "description_fr", "description_ar", "conservation_status",
        "chemical_compounds"
    ]
    existing_cols = [c for c in search_cols if c in df.columns]

    def _enrich_search_row(row):
        base_txt = " | ".join(str(row[c]) for c in existing_cols if pd.notna(row[c])).lower()
        sci = str(row.get("scientific_name", "")).lower()
        extra = [v for k, v in ARABIC_MOROCCAN_ALIASES.items() if k in sci]
        full = base_txt + (" | " + " ".join(extra) if extra else "")
        return _normalize_search_text(full)

    df["_search_blob"] = df.apply(_enrich_search_row, axis=1)
    return df, lookup

def build_gradcam_extractor(model_eff):
    grad_model = None
    head_layer = None
    bn_layer = None
    try:
        backbone = next(
            (l for l in model_eff.layers if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower()),
            None
        )
        if backbone is not None:
            last_conv = next(
                (l.name for l in reversed(backbone.layers) if isinstance(l, tf.keras.layers.Conv2D)),
                None
            )
            if last_conv:
                grad_model = tf.keras.Model(
                    inputs=backbone.inputs,
                    outputs=[backbone.get_layer(last_conv).output, backbone.output]
                )
        try:
            head_layer = model_eff.get_layer("morocco_head")
        except Exception:
            head_layer = next(
                (l for l in reversed(model_eff.layers) if isinstance(l, tf.keras.layers.Dense)),
                None
            )
        # Global model: backbone output is unpooled (7x7x1280), then
        # GlobalAveragePooling -> BatchNormalization -> Dense. Capture the
        # BN so its per-channel affine can be folded into the Grad-CAM
        # logits; Moroccan model has no such BN (head directly on pooled).
        bn_layer = next(
            (l for l in model_eff.layers
             if isinstance(l, tf.keras.layers.BatchNormalization)),
            None
        )
    except Exception:
        grad_model = None
        head_layer = None
        bn_layer = None
    return grad_model, head_layer, bn_layer

@st.cache_resource(show_spinner="⏳ جاري تحميل نموذج النباتات المغربية (750)...")
def load_morocco_assets():
    base_dir = Path(__file__).resolve().parent

    cls_path = resolve_asset_file(base_dir, "class_names_morocco_750.json")
    csv_path = resolve_asset_file(base_dir, "species_info_morocco_750.csv")
    ref_path = resolve_asset_file(base_dir, "reference_urls_morocco_750.json")
    eff_path = resolve_asset_file(base_dir, "effnetv2_morocco_750_inf.keras")
    cnx_path = resolve_asset_file(base_dir, "convnext_morocco_750_inf.keras")

    with open(cls_path, "r", encoding="utf-8") as f:
        all_species = json.load(f)

    model_eff = tf.keras.models.load_model(eff_path, compile=False)
    model_cnx = tf.keras.models.load_model(cnx_path, compile=False)

    df, lookup = prepare_species_dataframe(csv_path)

    with open(ref_path, "r", encoding="utf-8") as f:
        raw_refs = json.load(f)
    ref_urls = {}
    for k, v in raw_refs.items():
        if v:
            ref_urls[k] = v
            ref_urls[display_sci_name(k)] = v

    grad_model, head_layer, bn_layer = build_gradcam_extractor(model_eff)
    return model_eff, model_cnx, all_species, df, lookup, ref_urls, grad_model, head_layer, bn_layer

@st.cache_resource(show_spinner="⏳ جاري تحميل نموذج النباتات العالمية (4,001)...")
def load_global_assets():
    base_dir = Path(__file__).resolve().parent

    cls_path = resolve_asset_file(base_dir, "class_names_4001.json")
    csv_path = resolve_asset_file(base_dir, "species_info_4001.csv")
    ref_path = resolve_asset_file(base_dir, "reference_urls_4001.json")
    eff_path = resolve_asset_file(base_dir, "best_effnetv2_4001_inference.keras")

    with open(cls_path, "r", encoding="utf-8") as f:
        all_species = json.load(f)

    model_eff = tf.keras.models.load_model(eff_path, compile=False)
    df, lookup = prepare_species_dataframe(csv_path)

    with open(ref_path, "r", encoding="utf-8") as f:
        raw_refs = json.load(f)
    ref_urls = {}
    for k, v in raw_refs.items():
        if v:
            ref_urls[k] = v
            ref_urls[display_sci_name(k)] = v

    grad_model, head_layer, bn_layer = build_gradcam_extractor(model_eff)
    return model_eff, all_species, df, lookup, ref_urls, grad_model, head_layer, bn_layer

if selected_model_key == "morocco_750":
    model_effnet, model_convnext, all_species, species_df, species_lookup, ref_urls_map, gradcam_backbone, gradcam_head, gradcam_bn = load_morocco_assets()
else:
    model_effnet, all_species, species_df, species_lookup, ref_urls_map, gradcam_backbone, gradcam_head, gradcam_bn = load_global_assets()
    model_convnext = None

# --- Scope-independent fiche evidence -------------------------------------
# The fiche (ethnobotany, map documented/estimated regions, PFAF range)
# must not change when the user switches Moroccan 750 <-> Global 4001:
# previously species_lookup came from the selected model, so e.g. olive
# showed GBIF-documented regions + Moroccan-region text as "native range"
# in Moroccan scope, but estimated regions + PFAF global range in Global
# scope. Both CSVs are therefore loaded (data only, no models) and every
# fiche record is merged deterministically: Moroccan 750 record primary
# when the species exists there, Global 4001 only as fallback / filler.
@st.cache_resource(show_spinner=False)
def _load_fiche_lookups():
    base_dir = Path(__file__).resolve().parent
    lookups, dfs = {}, {}
    for key, fname in (("morocco", "species_info_morocco_750.csv"),
                       ("global", "species_info_4001.csv")):
        try:
            _df, _lookup = prepare_species_dataframe(resolve_asset_file(base_dir, fname))
            lookups[key] = _lookup
            dfs[key] = _df
        except Exception:
            lookups[key] = {}
            dfs[key] = None
    # Assistant must see BOTH databases in either scope: in Global scope
    # Acacia saligna (Moroccan 750 only) was absent, so العشاب claimed no
    # documented data for السنط الصفصافي; in Moroccan scope Vachellia
    # seyal etc. (Global only) were absent.
    _frames = [d for d in (dfs.get("morocco"), dfs.get("global")) if d is not None and len(d)]
    if _frames:
        _merged = pd.concat(_frames, ignore_index=True, sort=False)
        _merged = _merged.drop_duplicates(subset=["scientific_name"], keep="first").copy()
        if "_search_blob" not in _merged.columns:
            _merged["_search_blob"] = ""
        _merged["_search_blob"] = _merged["_search_blob"].fillna("")
    else:
        _merged = None
    return lookups["morocco"], lookups["global"], _merged

MOROCCO_FICHE_LOOKUP, GLOBAL_FICHE_LOOKUP, ASSISTANT_SPECIES_DF = _load_fiche_lookups()
ASSISTANT_LOOKUP = {**GLOBAL_FICHE_LOOKUP, **MOROCCO_FICHE_LOOKUP}

def _fiche_val_empty(v) -> bool:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return True
    return str(v).strip().lower() in ("", "nan", "none", "null")

def _looks_like_morocco_region_range(txt: str) -> bool:
    # Moroccan CSV stores GBIF Moroccan regions in native_range, e.g.
    # "Atlantic Plains Morocco, High Atlas Mountains Morocco, ...".
    # That is NOT the PFAF native/global range and must never be shown
    # under that label.
    t = str(txt or "").strip().lower()
    if not t:
        return False
    region_words = ("atlantic plains morocco", "high atlas", "middle atlas",
                    "rif & northern morocco", "souss-massa", "anti-atlas morocco")
    return "morocco" in t and sum(w in t for w in region_words) >= 2

def get_fiche_info(species_raw: str) -> dict:
    clean_sp = display_sci_name(species_raw)
    keys = (clean_sp, species_raw, clean_sp.replace(" ", "_"))
    mor = next((MOROCCO_FICHE_LOOKUP[k] for k in keys if MOROCCO_FICHE_LOOKUP.get(k)), None)
    glob = next((GLOBAL_FICHE_LOOKUP[k] for k in keys if GLOBAL_FICHE_LOOKUP.get(k)), None)
    if glob is None:
        # Synonym fallback: e.g. Salvia rosmarinus is stored in the
        # Global/PFAF data as Rosmarinus officinalis, so its native
        # range showed '—'. Fill empty fields from the synonym record.
        _SYNONYMS = {"Salvia rosmarinus": "Rosmarinus officinalis",
                     "Rosmarinus officinalis": "Salvia rosmarinus"}
        _syn = _SYNONYMS.get(clean_sp)
        if _syn:
            glob = GLOBAL_FICHE_LOOKUP.get(_syn) or MOROCCO_FICHE_LOOKUP.get(_syn)
    current = next((species_lookup[k] for k in keys if species_lookup.get(k)), None)
    if mor:
        info = dict(glob or current or {})
        for k, v in mor.items():
            if not _fiche_val_empty(v):
                info[k] = v
        # PFAF native/global range always from the Global record, in
        # both scopes; never the Moroccan-regions text.
        g_range = ""
        if glob:
            g_range = ("" if _fiche_val_empty(glob.get("native_range")) else str(glob.get("native_range")).strip()) or \
                      ("" if _fiche_val_empty(glob.get("Native Range")) else str(glob.get("Native Range")).strip())
        if g_range and not _looks_like_morocco_region_range(g_range):
            info["native_range"] = g_range
            info["Native Range"] = g_range
        elif _looks_like_morocco_region_range(info.get("native_range", "")):
            info["native_range"] = ""
            info["Native Range"] = ""
        info["_in_morocco_750"] = True
        info["_fiche_source"] = "morocco_750"
        return info
    info = dict(glob or current or {})
    if _looks_like_morocco_region_range(info.get("native_range", "")):
        info["native_range"] = ""
        info["Native Range"] = ""
    info["_in_morocco_750"] = False
    info["_fiche_source"] = "global_4001"
    return info

def _truncate_text(text, limit: int) -> str:
    """Truncate at a word boundary with ellipsis (never mid-word)."""
    txt = str(text or "")
    if len(txt) <= limit:
        return txt
    cut = txt[:limit]
    # Prefer a sentence end, else last word boundary (incl. Arabic
    # punctuation). Never fall back to a hard mid-word cut: safety and
    # description texts were ending mid-phrase ('الحذر مطلوب في حالة').
    idx = max(cut.rfind(". "), cut.rfind("۔ "), cut.rfind("! "), cut.rfind("? "))
    if idx < limit * 0.55:
        idx = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind(","),
                  cut.rfind(";"), cut.rfind("،"), cut.rfind("؛"))
    if idx <= 0:
        return "…"
    return cut[:idx].rstrip(" ,;:.-،؛") + "…"

_PROP_JUNK_TOKENS = {"bach", "باخ"}  # truncated PFAF category, not a property

def _clean_props_text(value) -> str:
    """Drop truncated/vague PFAF property tokens (e.g. 'Bach', 'Bach…')."""
    raw = clean_val(value, "")
    if not raw:
        return raw
    parts = re.split(r"[,;\n•·|،]+", raw)
    kept, seen = [], set()
    for p in parts:
        p = p.strip(" .-")
        if len(p) < 3 or "…" in p or p.endswith("..."):
            continue
        if p.lower() in _PROP_JUNK_TOKENS or p.lower() in seen:
            continue
        seen.add(p.lower())
        kept.append(p)
    return ", ".join(kept) if kept else ""

def _dedupe_props_display(text: str) -> str:
    """Dedupe properties after translation, incl. Arabic comma separators
    (Demulcent/Emollient/Laxative can all translate to ملين)."""
    parts = re.split(r"[,;،•·|]+", str(text or ""))
    kept, seen = [], set()
    for p in parts:
        p = p.strip(" .-")
        key = re.sub(r"[\u064b-\u0652]", "", p.lower())
        if not p or key in _PROP_JUNK_TOKENS or key in seen:
            continue
        seen.add(key)
        kept.append(p)
    return ", ".join(kept)

def _clean_range_text(raw: str) -> str:
    """Fix misleading PFAF range grouping from the source CSV, e.g.
    'AFRICA: Spain, Canarias, Portugal, Madeira Islands, Algeria…'
    (the Canaries are Spanish, Madeira Portuguese — mainland Spain and
    Portugal are not in Africa)."""
    txt = str(raw or "")
    txt = re.sub(r"AFRICA:\s*Spain,\s*Canarias,\s*Portugal,\s*Madeira Islands,",
                 "AFRICA: Canary Islands (Spain), Madeira Islands (Portugal),", txt)
    txt = re.sub(r",(?=[A-Z])", ", ", txt)  # 'Yemen,Saudi Arabia'
    return txt

def _fmt_pct(value, lang, decimals=1):
    """Percent with French decimal comma + space: 63,0 %.
    Tiny non-zero values show <0.1% instead of a misleading 0.0%."""
    _v = float(value)
    if 0 < _v < 0.05:
        return "<0,1 %" if lang == "fr" else "<0.1%"
    txt = f"{_v:.{decimals}f}"
    if lang == "fr":
        return txt.replace(".", ",") + " %"
    return txt + "%"

def _fmt_int(value, lang):
    txt = f"{int(value):,}"
    return txt.replace(",", " ") if lang == "fr" else txt

def clean_val(val, default="—"):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "null") else default

def infer_morocco_regions_detailed(info: dict, is_morocco_model: bool):
    sahara_doc = is_truthy(info.get("documented_in_morocco_sahara", False))
    covid_doc = is_truthy(info.get("documented_in_morocco_national_covid", False))
    found_ma = is_truthy(info.get("found_in_morocco", False))
    native_range = (clean_val(info.get("native_range"), "") or clean_val(info.get("Native Range"), "")).lower()
    use_mor = clean_val(info.get("therapeutic_use_morocco"), "").lower()
    gbif_raw = clean_val(info.get("gbif_morocco_regions"), "")

    valid_region_codes = {"rif", "atlantic_plains", "middle_atlas", "high_atlas", "souss", "sahara"}
    regions = set()

    if gbif_raw:
        for code in gbif_raw.split(","):
            c = code.strip()
            if c in valid_region_codes:
                regions.add(c)

    if sahara_doc or any(k in native_range for k in ("sahara", "desert", "arid", "mauritania")):
        regions.add("sahara")
        regions.add("souss")
    if any(k in native_range for k in ("atlas", "mountain", "alpine", "montane")):
        regions.add("high_atlas")
        regions.add("middle_atlas")
    if any(k in native_range for k in ("mediterranean", "spain", "portugal", "iberia", "algeria", "tunisia", "north africa")):
        regions.add("rif")
        regions.add("atlantic_plains")
        regions.add("middle_atlas")
    if "morocco" in native_range or "maroc" in native_range or found_ma:
        if not regions:
            regions.update(["high_atlas", "souss", "rif", "atlantic_plains"])
    if covid_doc and not regions:
        regions.update(["rif", "atlantic_plains", "middle_atlas", "high_atlas", "souss"])
    if "souss" in use_mor or "anti-atlas" in native_range:
        regions.add("souss")

    if is_morocco_model and not regions and (not native_range or "africa" in native_range or "europe" in native_range):
        regions.update(["rif", "atlantic_plains", "middle_atlas"])

    # Documented = explicit source flag only (GBIF region list, or the
    # Moroccan Sahara study for the Sahara zone). Everything else the
    # heuristics added is estimated and must not carry a ✅/🟢 marker.
    documented = {c.strip() for c in gbif_raw.split(",") if c.strip() in valid_region_codes}
    if sahara_doc:
        documented.add("sahara")
    elif "sahara" in documented:
        # GBIF region list is generic (Acacia saligna listed in all 6
        # zones incl. Sahara, implausible as documented presence):
        # Sahara counts documented only with explicit Sahara-study flag.
        documented.discard("sahara")
    documented &= regions
    is_present = len(regions) > 0
    return is_present, regions, documented

def infer_morocco_regions(info: dict, is_morocco_model: bool):
    is_present, regions, _doc = infer_morocco_regions_detailed(info, is_morocco_model)
    return is_present, regions

def apply_geo_prior_reweighting(probs: np.ndarray, region_code: str) -> np.ndarray:
    if not region_code or region_code == "all":
        return probs
    weights = np.ones_like(probs, dtype=np.float32)
    for idx, sp_raw in enumerate(all_species):
        info = get_fiche_info(sp_raw)
        _, sp_regions = infer_morocco_regions(info, is_morocco_model=bool(info.get("_in_morocco_750")))
        if region_code in sp_regions:
            weights[idx] = 1.28
        elif len(sp_regions) > 0:
            weights[idx] = 1.0
        else:
            weights[idx] = 0.90
    reweighted = probs * weights
    total = float(np.sum(reweighted))
    return reweighted / total if total > 0 else probs

def render_morocco_distribution_map(info: dict, lang: str, page_dir: str):
    is_present, active_regions, documented_regions = infer_morocco_regions_detailed(info, is_morocco_model=bool(info.get("_in_morocco_750")))

    region_labels = {
        "rif": {"ar": "الريف والشمال", "fr": "Rif & Nord", "en": "Rif & North"},
        "atlantic_plains": {"ar": "السهول الأطلسية والهضاب", "fr": "Plaines Atlantiques", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط والشرق", "fr": "Moyen Atlas & Oriental", "en": "Middle Atlas & East"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة والأطلس الصغير", "fr": "Souss-Massa & Anti-Atlas", "en": "Souss-Massa & Anti-Atlas"},
        "sahara": {"ar": "الأقاليم الجنوبية والصحراء", "fr": "Sahara Marocain", "en": "Moroccan Sahara"},
    }

    # Fill colour encodes evidence status, matching the legend/pills:
    # documented = green, estimated = amber, absent = grey. (Previously
    # each zone had its own hue, so amber-looking zones contradicted the
    # 🟢/🟡 legend.)
    status_colors = {"documented": "#22c55e", "estimated": "#f59e0b", "absent": "#64748b"}

    def _region_status(code):
        if code in documented_regions:
            return "documented"
        if code in active_regions:
            return "estimated"
        return "absent"

    def r_style(code):
        status = _region_status(code)
        if status != "absent":
            return f'fill="{status_colors[status]}" fill-opacity="0.85" stroke="#f4fbf7" stroke-width="1.8"'
        return f'fill="{status_colors[status]}" fill-opacity="0.85" stroke="#3d5a52" stroke-width="1.1"'

    _map_short = {
        "rif": {"ar": "الريف", "fr": "Rif", "en": "Rif"},
        "atlantic_plains": {"ar": "السهول الأطلسية", "fr": "Plaines Atl.", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط", "fr": "Moyen Atlas", "en": "Middle Atlas"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة", "fr": "Souss-Massa", "en": "Souss-Massa"},
        "sahara": {"ar": "الصحراء", "fr": "Sahara", "en": "Sahara"},
    }
    def _ms(code):
        return html.escape(_map_short[code].get(lang, _map_short[code]["en"]))
    svg_map = f"""
    <svg viewBox="0 0 360 360" style="width:100%;max-width:310px;height:auto;display:block;margin:0 auto;filter:drop-shadow(0 8px 18px rgba(0,0,0,0.45));">
      <defs><linearGradient id="mapBg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#07271c"/><stop offset="1" stop-color="#07131f"/></linearGradient></defs><rect x="0" y="0" width="360" height="360" rx="18" fill="url(#mapBg)" />
      <path d="M 215,24 L 268,32 L 282,58 L 235,68 L 204,55 Z" {r_style("rif")} />
      <path d="M 204,55 L 235,68 L 222,122 L 168,136 L 178,92 Z" {r_style("atlantic_plains")} />
      <path d="M 235,68 L 282,58 L 315,105 L 275,142 L 222,122 Z" {r_style("middle_atlas")} />
      <path d="M 168,136 L 222,122 L 275,142 L 245,176 L 154,168 Z" {r_style("high_atlas")} />
      <path d="M 154,168 L 245,176 L 218,215 L 132,208 L 142,182 Z" {r_style("souss")} />
      <path d="M 132,208 L 218,215 L 178,262 L 118,332 L 58,332 L 94,256 Z" {r_style("sahara")} />
      <text x="242" y="49" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("rif")}</text><text x="196" y="100" fill="#f8fafc" font-size="10.5" font-weight="700" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("atlantic_plains")}</text>
      <text x="272" y="104" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("middle_atlas")}</text>
      <text x="215" y="152" fill="#f8fafc" font-size="11.5" font-weight="800" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("high_atlas")}</text>
      <text x="178" y="194" fill="#f8fafc" font-size="11" font-weight="700" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("souss")}</text>
      <text x="135" y="274" fill="#f8fafc" font-size="12" font-weight="800" text-anchor="middle" style="paint-order:stroke" stroke="rgba(4,20,16,0.65)" stroke-width="2.5">{_ms("sahara")}</text>
    </svg>
    """

    pills_html = []
    for code, names in region_labels.items():
        cls = ("region-pill-documented" if code in documented_regions
               else "region-pill-estimated" if code in active_regions
               else "region-pill-inactive")
        prefix = "🟢 " if code in documented_regions else ("🟡 " if code in active_regions else "• ")
        pills_html.append(f'<span class="{cls}">{prefix}{html.escape(names[lang])}</span>')

    status_note = tr("map_regions_lbl") if is_present else tr("map_not_native")

    _estimated_regions = set(active_regions) - set(documented_regions)
    if documented_regions and _estimated_regions:
        _map_title = TEXT[lang].get("map_title_mixed", tr("map_title"))
    elif documented_regions:
        _map_title = TEXT[lang].get("map_title_doc", tr("map_title"))
    else:
        _map_title = tr("map_title")
    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🗺️</span>{html.escape(_map_title)}</div>',
        unsafe_allow_html=True,
    )
    _absent_lbl = {"ar": "⚪ غير موجودة / لا بيانات", "fr": "⚪ absente / pas de données",
                   "en": "⚪ absent / no data"}.get(lang, "⚪ absent / no data")
    legend_items = [
        f'<span><span class="swatch" style="background:{status_colors["documented"]};"></span>{html.escape(tr("map_legend_doc"))}</span>',
        f'<span><span class="swatch" style="background:{status_colors["estimated"]};"></span>{html.escape(tr("map_legend_est"))}</span>',
        f'<span><span class="swatch" style="background:{status_colors["absent"]};"></span>{html.escape(_absent_lbl)}</span>',
    ]
    legend_html = f'<div class="map-legend" dir="{page_dir}">{"".join(legend_items)}</div>'

    mc1, mc2 = st.columns([1.05, 1.45], gap="medium")
    with mc1:
        st.markdown(f'<div class="morocco-map-card">{svg_map}{legend_html}</div>', unsafe_allow_html=True)
    with mc2:
        st.markdown(
            f'<div dir="{page_dir}" class="morocco-map-card" style="height:calc(100% - 28px);display:flex;flex-direction:column;justify-content:center;">'
            f'<div style="font-size:0.95rem;font-weight:800;color:#6ee7b7;margin-bottom:10px;">{html.escape(status_note)}</div>'
            f'<div>{"".join(pills_html)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

def generate_gradcam_overlay(img: Image.Image, top_class_idx: int):
    try:
        orig_rgb = img.convert("RGB")
        resized = orig_rgb.resize((224, 224))
        inp = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)

        if gradcam_backbone is not None and gradcam_head is not None:
            inp_tensor = tf.convert_to_tensor(inp)
            with tf.GradientTape() as tape:
                conv_outputs, features = gradcam_backbone(inp_tensor, training=False)
                feats = tf.cast(features, tf.float32)
                if len(feats.shape) == 4:
                    # Global model: backbone is unpooled; apply the same
                    # global average pooling the model itself uses.
                    feats = tf.reduce_mean(feats, axis=(1, 2))
                if gradcam_bn is not None:
                    # Fold BatchNormalization (inference mode) so channel
                    # weighting matches the real forward pass.
                    feats = tf.nn.batch_normalization(
                        feats,
                        tf.cast(gradcam_bn.moving_mean, tf.float32),
                        tf.cast(gradcam_bn.moving_variance, tf.float32),
                        tf.cast(gradcam_bn.beta, tf.float32) if gradcam_bn.beta is not None else None,
                        tf.cast(gradcam_bn.gamma, tf.float32) if gradcam_bn.gamma is not None else None,
                        gradcam_bn.epsilon,
                    )
                logits = tf.matmul(feats, tf.cast(gradcam_head.kernel, tf.float32)) + tf.cast(gradcam_head.bias, tf.float32)
                class_score = logits[:, top_class_idx]
            grads = tape.gradient(class_score, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.reduce_sum(tf.cast(conv_outputs[0], tf.float32) * tf.cast(pooled_grads, tf.float32), axis=-1).numpy()
            heatmap = np.maximum(heatmap, 0)
            if np.max(heatmap) > 0:
                heatmap /= np.max(heatmap)
        else:
            # No gradient extractor: show no heatmap rather than a
            # colour-based fake presented as Grad-CAM.
            return None, None

        heat_img = Image.fromarray(np.uint8(heatmap * 255)).resize(orig_rgb.size, resample=Image.Resampling.BILINEAR)
        heat_arr = np.array(heat_img, dtype=np.float32) / 255.0
        colored = (cm.jet(heat_arr)[:, :, :3] * 255).astype(np.uint8)
        overlay = Image.blend(orig_rgb, Image.fromarray(colored), alpha=0.42)

        buf_orig = _io.BytesIO()
        orig_rgb.save(buf_orig, format="JPEG", quality=88)
        buf_heat = _io.BytesIO()
        overlay.save(buf_heat, format="JPEG", quality=88)
        return (
            base64.b64encode(buf_orig.getvalue()).decode("utf-8"),
            base64.b64encode(buf_heat.getvalue()).decode("utf-8"),
        )
    except Exception:
        return None, None

@st.cache_data(ttl=86400, show_spinner=False)
def get_reference_photo_url_cached(species_key: str, mapped_url: str):
    clean_sp = display_sci_name(species_key)
    if mapped_url:
        return mapped_url
    try:
        q = urllib.parse.quote(clean_sp)
        url = f"https://api.inaturalist.org/v1/taxa?q={q}&per_page=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results", [])
        if results and results[0].get("default_photo"):
            return results[0]["default_photo"].get("medium_url", "")
    except Exception:
        pass
    return ""

def get_reference_photo_url(species_key: str):
    clean_sp = display_sci_name(species_key)
    mapped = ref_urls_map.get(species_key) or ref_urls_map.get(clean_sp) or ""
    return get_reference_photo_url_cached(species_key, mapped)

def _predict_single_image_probs(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    w, h = rgb.size

    img_224 = rgb.resize((224, 224))
    flip_224 = ImageOps.mirror(img_224)

    margin_w = int(w * 0.10)
    margin_h = int(h * 0.10)
    if (w - 2 * margin_w) >= 32 and (h - 2 * margin_h) >= 32:
        center_crop = rgb.crop((margin_w, margin_h, w - margin_w, h - margin_h)).resize((224, 224))
    else:
        center_crop = img_224
    center_flip = ImageOps.mirror(center_crop)

    batch_224 = np.stack([
        np.array(img_224, dtype=np.float32),
        np.array(flip_224, dtype=np.float32),
        np.array(center_crop, dtype=np.float32),
        np.array(center_flip, dtype=np.float32),
    ], axis=0)

    tta_weights = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float32)

    preds_eff = model_effnet.predict(batch_224, verbose=0)
    probs_eff = np.tensordot(tta_weights, preds_eff, axes=(0, 0))

    if selected_model_key == "morocco_750" and model_convnext is not None:
        preds_cnx = model_convnext.predict(batch_224, verbose=0)
        probs_cnx = np.tensordot(tta_weights, preds_cnx, axes=(0, 0))
        # Blend weight refitted 2026-12-14 on a clean calibration half of
        # the original seed-42 validation split (12,705 images), then
        # verified on the untouched held-out half (13,334 images):
        # Top-1 92.43% vs 89.90% for the old 0.662 ConvNeXt weight, which
        # had been fitted on contaminated (mostly training) images.
        blended = 0.194 * probs_cnx + 0.806 * probs_eff
        # Return raw blended probabilities; OOD uses these. Displayed
        # confidence is temperature-calibrated separately below.
        return blended / np.sum(blended)
    return probs_eff

def predict_top5_active_model(images: list, region_code: str = "all"):
    per_img_probs = [_predict_single_image_probs(im) for im in images]

    if len(per_img_probs) == 1:
        raw_probs = per_img_probs[0]
    else:
        img_weights = np.array([0.35 + float(np.max(p)) for p in per_img_probs], dtype=np.float32)
        img_weights /= np.sum(img_weights)
        raw_probs = np.zeros_like(per_img_probs[0], dtype=np.float32)
        for w_im, p_im in zip(img_weights, per_img_probs):
            raw_probs += w_im * p_im

    eps = 1e-12
    raw_entropy = -float(np.sum(raw_probs * np.log(raw_probs + eps)))
    norm_entropy = raw_entropy / float(np.log(len(raw_probs)))
    raw_max_prob = float(np.max(raw_probs))

    if selected_model_key == "morocco_750" and model_convnext is not None:
        # Thresholds recalibrated for unsharpened probabilities (2026-12-14
        # reference test: correct Top-1 raw confidence 0.135-0.705, the one
        # miss 0.105). Validate on non-plant photos before tightening.
        is_ood = (raw_max_prob < 0.08) or (norm_entropy > 0.45 and raw_max_prob < 0.15)
    else:
        is_ood = (raw_max_prob < 0.10) or (norm_entropy > 0.85 and raw_max_prob < 0.18)

    final_probs = apply_geo_prior_reweighting(raw_probs, region_code)
    if selected_model_key == "morocco_750" and model_convnext is not None:
        # Temperature calibration fitted with the blend weight on the
        # clean calibration half (log-loss 0.497 -> 0.279 on held-out).
        # Applied only for display, after the OOD check above which uses
        # raw probabilities; ranking is unchanged.
        log_p = np.log(final_probs + eps) / 0.564
        log_p = log_p - np.max(log_p)
        final_probs = np.exp(log_p)
        final_probs = final_probs / np.sum(final_probs)
    top5_idx = np.argsort(final_probs)[::-1][:5]
    top1_idx = int(top5_idx[0])
    top5 = [(all_species[i], float(final_probs[i])) for i in top5_idx]
    max_prob = float(final_probs[top1_idx])

    best_img_idx = int(np.argmax([float(p[top1_idx]) for p in per_img_probs]))
    return top5, top1_idx, is_ood, max_prob, norm_entropy, best_img_idx

@st.cache_data(ttl=86400, show_spinner=False)
def get_chemical_compounds(scientific_name: str):
    if not scientific_name:
        return []
    try:
        encoded_name = urllib.parse.quote(scientific_name)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded_name}/JSON?MaxRecords=5"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))
        compounds = data.get("PC_Compounds", [])
        names = []
        for compound in compounds[:5]:
            for prop in compound.get("props", []):
                urn = prop.get("urn", {})
                if urn.get("label") == "IUPAC Name":
                    value = prop.get("value", {}).get("sval", "")
                    if value:
                        names.append(value)
                    break
        return names[:5]
    except Exception:
        return []

def get_plant_chemicals_fast(species_raw: str) -> list:
    clean_sp = display_sci_name(species_raw)
    info = get_fiche_info(species_raw)
    cached_str = clean_val(info.get("pubchem_compounds"), "") or clean_val(
        info.get("chemical_compounds"), ""
    )
    if cached_str:
        return [c.strip() for c in cached_str.split("|") if c.strip()][:5]
    return get_chemical_compounds(clean_sp)

_AR_FORMS = {
    "\u0621": ("\uFE80", "", "", ""),
    "\u0622": ("\uFE81", "", "", "\uFE82"),
    "\u0623": ("\uFE83", "", "", "\uFE84"),
    "\u0624": ("\uFE85", "", "", "\uFE86"),
    "\u0625": ("\uFE87", "", "", "\uFE88"),
    "\u0626": ("\uFE89", "\uFE8B", "\uFE8C", "\uFE8A"),
    "\u0627": ("\uFE8D", "", "", "\uFE8E"),
    "\u0628": ("\uFE8F", "\uFE91", "\uFE92", "\uFE90"),
    "\u0629": ("\uFE93", "", "", "\uFE94"),
    "\u062A": ("\uFE95", "\uFE97", "\uFE98", "\uFE96"),
    "\u062B": ("\uFE99", "\uFE9B", "\uFE9C", "\uFE9A"),
    "\u062C": ("\uFE9D", "\uFE9F", "\uFEA0", "\uFE9E"),
    "\u062D": ("\uFEA1", "\uFEA3", "\uFEA4", "\uFEA2"),
    "\u062E": ("\uFEA5", "\uFEA7", "\uFEA8", "\uFEA6"),
    "\u062F": ("\uFEA9", "", "", "\uFEAA"),
    "\u0630": ("\uFEAB", "", "", "\uFEAC"),
    "\u0631": ("\uFEAD", "", "", "\uFEAE"),
    "\u0632": ("\uFEAF", "", "", "\uFEB0"),
    "\u0633": ("\uFEB1", "\uFEB3", "\uFEB4", "\uFEB2"),
    "\u0634": ("\uFEB5", "\uFEB7", "\uFEB8", "\uFEB6"),
    "\u0635": ("\uFEB9", "\uFEBB", "\uFEBC", "\uFEBA"),
    "\u0636": ("\uFEBD", "\uFEBF", "\uFEC0", "\uFEBE"),
    "\u0637": ("\uFEC1", "\uFEC3", "\uFEC4", "\uFEC2"),
    "\u0638": ("\uFEC5", "\uFEC7", "\uFEC8", "\uFEC6"),
    "\u0639": ("\uFEC9", "\uFECB", "\uFECC", "\uFECA"),
    "\u063A": ("\uFECD", "\uFECF", "\uFED0", "\uFECE"),
    "\u0641": ("\uFED1", "\uFED3", "\uFED4", "\uFED2"),
    "\u0642": ("\uFED5", "\uFED7", "\uFED8", "\uFED6"),
    "\u0643": ("\uFED9", "\uFEDB", "\uFEDC", "\uFEDA"),
    "\u0644": ("\uFEDD", "\uFEDF", "\uFEE0", "\uFEDE"),
    "\u0645": ("\uFEE1", "\uFEE3", "\uFEE4", "\uFEE2"),
    "\u0646": ("\uFEE5", "\uFEE7", "\uFEE8", "\uFEE6"),
    "\u0647": ("\uFEE9", "\uFEEB", "\uFEEC", "\uFEEA"),
    "\u0648": ("\uFEED", "", "", "\uFEEE"),
    "\u0649": ("\uFEEF", "", "", "\uFEF0"),
    "\u064A": ("\uFEF1", "\uFEF3", "\uFEF4", "\uFEF2"),
}
_LAM_ALIF = {
    "\u0622": ("\uFEF5", "\uFEF6"),
    "\u0623": ("\uFEF7", "\uFEF8"),
    "\u0625": ("\uFEF9", "\uFEFA"),
    "\u0627": ("\uFEFB", "\uFEFC"),
}

_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\u200d"
    "]+",
    flags=re.UNICODE,
)

def _strip_emojis_for_card(text: str) -> str:
    if not text:
        return ""
    cleaned = _EMOJI_RE.sub("", str(text))
    return re.sub(r"\s{2,}", " ", cleaned).strip()

def _shape_text_for_pillow(text: str) -> str:
    text = _strip_emojis_for_card(text)
    if not text:
        return ""
    has_ar = any("\u0600" <= ch <= "\u06FF" for ch in text)
    if not has_ar:
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        pass

    def _shape_ar_word(word: str) -> str:
        chars = [c for c in word if not ("\u064B" <= c <= "\u065F")]
        merged = []
        i = 0
        while i < len(chars):
            if chars[i] == "\u0644" and i + 1 < len(chars) and chars[i + 1] in _LAM_ALIF:
                merged.append(("LA", chars[i + 1]))
                i += 2
            else:
                merged.append(("CH", chars[i]))
                i += 1
        out = []
        for idx, (kind, val) in enumerate(merged):
            prev_connects = False
            if idx > 0:
                pk, pv = merged[idx - 1]
                if pk == "CH" and pv in _AR_FORMS and _AR_FORMS[pv][1]:
                    prev_connects = True
            next_connects = False
            if idx + 1 < len(merged):
                nk, nv = merged[idx + 1]
                if nk == "LA" or (nk == "CH" and nv in _AR_FORMS):
                    next_connects = True
            if kind == "LA":
                out.append(_LAM_ALIF[val][1] if prev_connects else _LAM_ALIF[val][0])
            elif val in _AR_FORMS:
                forms = _AR_FORMS[val]
                if prev_connects and next_connects and forms[2]:
                    out.append(forms[2])
                elif prev_connects and forms[3]:
                    out.append(forms[3])
                elif next_connects and forms[1]:
                    out.append(forms[1])
                else:
                    out.append(forms[0])
            else:
                out.append(val)
        return "".join(reversed(out))

    tokens = text.split(" ")
    runs = []
    for tok in tokens:
        if any("\u0600" <= c <= "\u06FF" for c in tok):
            runs.append(("AR", _shape_ar_word(tok)))
        else:
            if runs and runs[-1][0] == "LTR":
                runs[-1] = ("LTR", runs[-1][1] + " " + tok)
            else:
                runs.append(("LTR", tok))
    return " ".join(val for _, val in reversed(runs))


# ===== Botanical card export (2026-12-16 redesign) =====
# Arabic font (Noto Naskh Arabic, OFL) is embedded compressed in this file
# so the downloaded card never depends on a runtime font download or on
# fonts installed on Streamlit Cloud -- that dependency was why Arabic
# rendered as boxes. Shaping uses Pillow/libraqm when available, with the
# presentation-form shaper above as fallback.
import zlib as _zlib
import base64 as _b64

_CARD_FONT_REG_B85 = """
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
A+EQDA7tqiYDAU8mpwg8OfOeWBH5rJWtXTh06nb6rf/U7do9BkQbCGPTMHcwzB06zN34BlzyHuQvuQnqTxPq2froHSTdtmr63VxE
y+8eXqRrHxb1+SNa/m7pd3NVlh/3/F9tzms9/7xeEoKyrY5Cf7BOXtZ08qvmU80ow0R1mF/BU5pOMCbPMHlWGmh7z/PN/2x/D8Ho
34Mx7e/xNj3URpIZNT2SZAfqU2IVyaI+1dXKATAN9jTOGoKSHIGCFHRyHO8wiTz1YXEBdQSyJMoXsyVmLV+GkqSubqoOQjA6Mjhd
nc5n8VSqzYI8eQAOGDyZLSbUpoFPX3Hbq+2awVTCYQraneGAw59zxSwFX/dq7FqX01XipM0kSyGvxSGbuPJc9wo9u5tVZ119HgFr
wf7Gnv4K16ESAatEkURFpxJ6bq/FxGGdyPQohXodgvra+vzkeHWwt5zPRsJMMSNwxHp6xfz5Vb5DPT7v2zQBo8P20U4dBfNv2xyY
Ueir1aM1Wj185nyR1jNRXw/XaPWwW/rdeA8Y8/lvgW80/42tHfo3Qy2saD6/GuZu7mbtPfvAr8lZnbhevGJ4z83ae1bD3M31aO85
Aj5N7p5CjKt6iXq0t3RH3I1v62I6idO2ize2bes1nRjS2QzjBlQnySq7Si7rwSs3eIi3wyLnw0NabfZTYLOfpUI6abfiQ1q6zzBq
GzRaU/vqtXrsE4Za71qTjtldOxID+O7EhU1eT2woOVhIp01Z2WZ1DQ76EnJkZ7bqcNlqu4cXDTORroQ3nkJVRApFo32JTRuj5UrJ
bBZD5XBPJmwVbWZrKhCfn/aniKRvco+AfUh/g41KAR/MyXnIVGr3i0gyyTg9h1PsurVZG56O1HSHJetkg5GDh4hw+7btOdznL7qn
N3oDNpeUeXcDjfXPTPn7/A6lujSxtPKmTiCvxxR0psp2t2xKhWWzpW42K7ag1RT3hkYG3GF11nAD/Fdk0SLzrG83p9hc/ZQ2s4hk
JZgSxcCxdkzzadQm/z13H5cXHyee8asHfsQQP2II/NxOEP9GEX/TjsBfCI9jBJAo4hPtiKdIKfdrpTz/yHGGOM4Qj5FS7tdKef6h
dgQt5X6tlOc/14ZA8i5iL9Z0EgJ7m04WEzp1GGR/TSchcKgdQ2+r1t0QHlJOMYT+Push3Q3hoRfbEGCO1ijGBffjm1eGtNmAIQ2F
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
8+HtCxeMHIHQzg92fvDeu2/88ZWXd//mice2P/3w09dde81Vl2+54Lxjjj7i8OVLFxy/8PjOMSPmj5wPvVSdCeQr7SgfqU71Mx8o
ift82T7bnXpeZGyyVpjKU4V8OVwWx7Ol6dZ7CtubrGRmsJ6i0Rsvop9G3X86w0T7b+b8IHN0PzYQzmDWpEK9IEw5tGrsmGAhX9Ec
TlTltM7W5Jjqlsm5/KSCUek4lW21udHjFzLP0KrMJAqMpUQYmmb3vCSKI5ppjhZ9spayaIFjGezXfXs2Go1Nhhqt90/dEOV1MZ2M
R4EyGDbL8ThdIwj1GXnU4r+/+h9SC2qVN8G/2votJh3vDmYhCxNPVR2bsRLJoOEYTr4ukswXBHEyRQtBxwpp3G04c2hlJW+NyThT
fn7H98hUjeSnZJfetVCPqq1nLJz8oxZzWDjzjC+spFhu0TwjYYycHAonVDVhVo60QJvwwyvB8WuGrv5PCUwvjRjUJOWuQY18iY7E
paiFyGD8iHjLOAw9gc4AfpXwf4FM4Ibkz3p0JLoY7QJteRU+DJ+EL8DX4rvxk/gV/D7+ByVTUaqWGkXNoJZRB1PHU+dQW0AmuI/a
Sf2OztLn0h8wBWYYM5VZzGxijmPOYi5nbmUeZnYzbzCfsBRrsRm2mR3OjmXnsWvYH7A/Za9iH2BfZD/kEOfjMlwzN55bwK3lfsCd
yv2cu5l7kNvFvc59xCPe5NN8E9/Jz+FX80fwp/BX8vfzz/N/4b8RdCEpNApThdXCscIFwq3CU8IbwleiJEbEanG4OE1cJh4sHi+e
I14lbhUfFZ8X3xY/kzjJkQrSUGmytEjaIB0jnSFdKz0kvSR9KBVlQ07JTfJYea68Wj5CflPZpLyndqnL1EPUk9SL1RvU+9Sd6u/U
D9SvNUWLajXaCK1LW6wdpB2vnaNdpW3THtNe0N7WPtcFPaRX6SP06fpy/RD9RP1C/Xr9Pv05/X2DMsLGQuPnxs3GQ8bLxnvGFyZP
wqGZbeZks8fcaB5rXmDebD5o/tr8vflXc49P9yV89b4JviW+Tb5jfY9baavJ6rRmWyutQ6yfWOdb11r3WE9bv7M+9PP+pL/B3+Gf
6V/uP9h/vP9s/xX+rXbIrrSH2VPtJfYm+1j7zEAk8KCzKFgb/Hvo2NBFodtDO0PvhD4P82EnXAgPC08NLwl/L/yz8NXhB8Mvhz+J
yJFsZGTkoejc6O9jc2KrY0fGfha7NHZT7MHYrtjrsY9BQvbFM/GR8QXx78dPixcT5yXN5I+SZyevTG5N7ki+kHwn+XmKTwVTlan2
1NTUg+lZ6Qcz4Ux1ZnhmaqYnszFzTOb0zM8zd2aeybyd+TqrZuPZuuzo7Mzsiuz3sz/O/izH5OxcITc0Nzm3MndM7vzczbmHcs/m
Xs99lBfy6Xx7fnZ+Vf6w/In5Cwp64bDCSxWzK1ZVHFZxYsUFFddW3F3xZMUrFZ9WqpW5ylGVf6q6rpqvXlX9VM3omok1M2pW1Bxa
c2LNBTXX1txd86ual2v+VPNVrVQbqa2tHV07s3ZF7aG1J9VeWHtd7b21O2t/X/tRnViXqRtZt6Du+3Wn1V1T92B9TUO+4d3GOY2r
G49s/FnjpY03NT7YuKvx9cZPmugmf1OuqaVpQtPypqOazmu6qenBpl1Nrzd93Cw1Z5tHNs9vPrj51Oarmx8Yog05fMj2lqqWdS1b
Wm5teaTl+ZZ3Wr5oFVsjrbWto1tnta5qPbz1lNbNrTe2Ptj6bOsbrZ+20W3+tpPaLmy7qm1b22NtL7a9MbRt6O3DrGEbhh097PRh
W4bdMuyhYS8P+7hdaE+2r21/uH13+5vt/xzuH147fMLwBcPXDt86whqxZSQ70hlZNbJp5PdGPjwqMKpi1PBR00etGPXE6Is6VnVs
6Dim44yOyzpu7Xi4Y3fHmx2fjmHGHDLmvTFfdcqdkc7qzuGdUzuXdn6/84TOCzqv67y387HOZ8cuGvvR2OI4fVxqXPO48eMWjFs7
7ofjfjZu83ht/CHjTxx/4fjrxt8z/qnxr47/y/ivJ2gTkhMaJ3ROmDdh7YSjJ5w54YoJWyc8PeHNCd9MDE5smtg18cCJP5x4+sRr
Jj4w8bGJz0z8/cQPJ6FJvklVkzonzZ104KTjJl046fpJ9016ftIHk/ZMNiZXTu6cPHfygZN/MPnUKf4pp0zZPOXGKQ9OeXbKG1M+
nUpPtabmprZNPX3q76Z+1EV1+bvyXaO7Fnat7zqm64KuW7oe7nqu6+2ub6YFplVOGzFt9rRV0zZMO2baGdMum3brtIen/WbaH6d9
PB1PN6enpjdO75w+Z/oB0w+ffvL0i6ffMP2+6Tun/376h9OLM/QZiRn1M0bPmDlj5YxDZ5w4Y8uMu2bsmvHujC9mCjNDMytnts+c
OnPxzI0zj5t59swrZ26duWPmCzPfmfn5LH5WaFb1rJGzZsxaPuv7s34y67xZv5h196ynZr0266+zirPN2ZnZI2ZPnH387HNm3zF7
++ynZ784+53Zn81h5xhzTp9LzbXmZue2zJ04t3vuhrnHzD1j7pa5N899aO6zc1+f+9Hc4jx9XmReYV7zvNHzZszrmbdm3pHzTph3
1rxL5103b9u87fN2znt53lvzPpr3z/n8fGt+Yn71/OHzp87vmb9m/qHzT5h/3vyr5986//75O+e/Nv8v879YQC/QF0QWFBY0Lxi7
YM6CVQsOXXDCgrMWXLrgugXbFmxfsHPBywveWvDRgn8u5BdaCxMLqxe2LRy7cMbCnoVrFh668EcLT1t46cIbF969cMfC5xe+tfDT
brpb7450F7qbu0d3T+3u6V7TfWj3Cd3ndV/efWP33d07up/tfq37ve5Pu4uL5EXOosyi+kXDF01cNGfRqkWHLvrRotMWXbToukXb
Fm1ftHPRa4v+suiLHrpH74n0FHraeib2LOhZ03Nkzwk9Z/Vc2nNdz7ae7T07e17ueavno57iYnmxszizuH7x6MUzFi9bvGHxkYtP
WHzW4ksXX7d42+Lti3cufnnxe4u/WMIvcZZkltQvGb5k4pI5S5Yt2bDkyCWnLLloyXVLti3ZvmTnkteWvLfk06X0UmtpYmn10ral
Y5fOWNqzdM3SQ5eesPS8pZcvvXHp/Ut3Ln156VtLP1r6z2X8MmtZYln1srZlY5fNWNazbM2yI5edsuyiZdct27Zs+7Kdy15e9tay
j5b9czm/3FqeWd68fPTyqct7lm9YfvTy05ZftPzq5bcuv3/5r5Y/v/z15X9Z/s8V8orIisKK5hWjV0xdsWDFqhXfW3H0ilNWnLfi
6hXbVmxfsXPFayveW/HpiuJKeaWzMrOyfuXwlVNX9qzcsPLolaesPG/l5StvXHn3yh0rn1352sr3Vn66srhKXuWsyqyqXzV81cRV
c1YtW7Vh1dGrTlt16arrVm1btX3VzlUvr3pr1acH0AdYB2QOaD5g9AFTD+g5YMMBRx9w2gEXHXD1AdsO2LF63uoVqzet/uHqk1Zf
sPoXq+9c/cjqX69+ZfU7qz85UD4we+DIA2ccuO7Anxx46YF3HrjrwPfWoDWhNU1rRq2Zsmb+mgPXHLHm5DUXrrlqzS1rHlqza80f
1ry/5vO13NrA2vzaprWj1k5Zu2jtgWsPWXvc2lPXXrL2l2vvW/v02lfXvr/283XUOt+69LqmdaPWTVk3f93KdQetO2rdyevOXXfV
uq3rHlr39LqX1r257sN1/1jPrfetj6+vWt+6fsL6+etXrj9o/VHrT15/4fqr1t+y/qH1T69/af2b6z9c/48N3AbfhviGug2jNkzf
sGjDgRsO2XDchlM3XLjhqg23bLhvwxMbntvwhw3vb/h8I7VR2xjemN/YtHHUxikb529cufGgjUdtPHnjuRsv2/jLjXdtfHTjro2v
bnx349827tkkbQpsSm+q29S+acKm2ZsO3HTIppM33b/p2U1vbfriIPmgyNFvnHjNiXee+MSJL5/45xP/eZJ60pEnPXgyPrn25B+e
/NtTQqesPeWZUz79afdPt/90z89qf3bIz546lT51/qm3nfriaU2nnXraq6f9+fTw6c2nzzm95/TjTj/59KfOaDqj/YwLz3j7jA/O
rD5z0ZkrzzzrzIvOfOvMv5z56Zn/PIs+a81Z3ztr11kvnV19dvPZw88ee/bUs9eeffrZL5yz9Jz7zqXOHXXu4efeeu7X52047/Hz
g+cfcv49539zwewLzrvgrQv2XJi6cM6FJ12448JPLhpy0fSL1l5000V/vrjh4iMv/u3Ff7z444u/3Iw2C5uNzcHNyc0Vm0dsHre5
a/PczYs3b9x82OZjNv9y89ZLhEseuOR3l/KXTrj06ku/uLT484ot6hZ7S2xLbkvtluu23HrZ2MumXrb2smcuP+Dyw69MX1l1ZdOV
7VfuvmoF/P3sau0a55rHr3npF4VfDPvFuF/cdG3ttQ9f++R1O64fdv3z1792Q+MNF93w9S/n//J3N1bfOOHG22/ceeMrN5120/U3
7bhp5809N195885bhtxy6y0P3LrxtsW3H3j7obdv2apt/enWs7fesI3etmbbYduevmP2HZ/fSd8ZvfPYO9+9a+Rdv7hr61333fXk
XS/e9fu73r/rb3dPunvm3Sfdff898Xum3HPCPafdc8e9/ntn3/vVfXfe779/w/2vPTDzgZ88qDw49cETH3z+oVUPXfzQG9tbt0/f
fuD2s7a/+3Ddw9c+fOfDjz/824c/ekR6JPTI8Y+c9chlj9z8yIOPPPXIq4/8+dGeRw989NhH73z0bzvwDmNHasewHVN29MDfVTsO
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
mNvBaqgaQuezuc/MNs+af5nHzCKzxCw1j5vF5gmzDGfASvOMWWWeM6uxJjqpzuoGc795wMwzT5qn1DF1XH2vTqlf1W/qD1WqtQ7V
kbq+bqAb6XidqBvrNN1ct9BtdZbO1jfo7rqHztf36/l6sV6ql+tn9Qt6jX5Vb9Zb9U69S3+sP9Gf6i/1IX1YH9XH9En9oz6lT+sz
+qw+p88baTTO2+om3NQzMSbWXGWuMa1NO9PB5JiO5kbTy+SZQjPQDDJDzAgz0owyY8w4M8ncY+4Vm8QvKtVOs3fZ6fZuO8PegzPu
IfOwWWCWmxXqR/WT+lmdUefU7zpEV9XVdB1dT1+ho3RDHa1jdYJO0l/rI/oH/ZP+Wf+mLxhljKlvvCbONDFZpre5xeSb/jgxi1Sa
mWAmmslmuplpZpk5ptg8aB4xC9W36jt1Uv2izqrzqkwbXUPX1V6drH06U7fU7XR73UXn6l76Vj1Hz9WP6CX6Cf2U/pd+Ub+mX9dv
6Pf0+3q/PqA/0wf1N/pb/Yv+j/5V/6EvGY+pYeqYBibaNDUtzHUm23QyueZmc6spMIPNUFXFjDZ3mPFmiplh5ptH1Wn1H11dR+gY
Haf76EI9Vd+jf9cXzRWmj7nN3GnuVnvUh2qvXq9f0Tv0O/pD/ZEeqAfpe/V9urVuo6/SV+sOuqNeqBfpVXq1HqJH6nH6Tj1J36If
0iv1Br1Rv63f1Xv1Pl2kB+tZera+Tl+vm+pmOkd30o/px/Vz+nk9VI/S4/UUPVnn6Xn6GT1c364n6ml6gJ6p1+rO+kbdUw/To/UE
/RJ8+wbiCnu9basuaKHp/Wmrw3RNXUun6wx9rW6lb9JddTfdT/fXffVtukA/oIv1Aj1G36FH6Lv0dH23nqGX6RX6af2y9usSvU5v
0dv0m3q73q336A/05/oLfVyfMGGmtqllQkwVE2HqmijT0LQ0rcy15mrT3LQx15tmZpgZbm4yPUwX09V0M/1MXzPVTFM/qEvqoq6i
PTpc19ZNdIq+Ut+sH9Rj9ZOmmmlkxprbzV2mvf7e9NTfmZr6LSNMZ9PWhOpSU9XcoFP1NSZTf6VO6DL9b/2o7m2664fVO+Z52952
tYPUu3aY2mlH2TvU+3aC2m1vUu/ZqeoDe6/6iLVgBP2mh4pQdWFJV1OZ6hrVEpYTXcAeJ+JFokhQIaoqtGNzcQ3sr7aiHTyvLGjK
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
ajnKc1PzKtRb5NbroOGpm5x6HZTYxymlHCVMdEtx0f9XuYRpbmo5mummlqM5CUHPNWFhwtIgWpGwKojWJKwLovL5KEdb3VLK0Q53
fne583vUTS1He125A67cwUrkTiScctZLwvmAHHou3DFw0MhET3CERiZWD6Jwp47EVKeOxCx3JMtRJ3dMy1EvN7VXhbEvcOstcOsd
69YbRGmnaVeknXSQD2esL8QX5ovwNRAiIzWjSfCP8r2+JJ/P1xSoha9NgJc42ckbQJQ3cbqTN3GWkyOx2M0x382xyM2xzM2x0qkt
cbWbd62bd4Obd7Obd5ub9x0372437z4nb9rpxM+cXhIK9DLxkNPLxGPBvCcTTwf72yLxnJP3n0aosnFJX5G+Kn1NOlZjmif1aFp4
GvzptOjUU2mpaWhjWmbq+bSstE6o7aIr153r2FARJSU5TzWSfM7TgLTudF4F5ByUlOR45Uk+xytPinBLKUcN/opQivfPKCkpeb5T
nvP0I6mpm9dFKVtStoPuFKJJq6TOSMlFaJEUHIOkBUmUbwvCUEcuqb0jV543qXfSGVDo0KS+SfBlkmYgDEiajdSNl+Ud7cqNd+Qa
L3Xl5iYtB332MlTegnK02E0tRy+4qeXI76Ltbgt2JsHOS9qP8EXSYdDjCD86rWrcNgXeWMqU/4aSSv+KGptKUGglqJaLIl3U0EVx
Lkpu3CyIMgg1bvU3rcqpBHWtBPWoBOVVgvr/FaXMSJmdMjcF45y8O2VxynJCjYscXuPhLm9a44mBlQMUfFrbeIzzpLLS1DlOasqM
xgecOhpvDZSXvNZ5ZpS82Xlm1HiTW+8mt96Fzi5rvNTZZY1XuHKrXLk1TnmN15WX59QLFKy38Q5Xbpcrt9eVO+iWfNQt+UTjU8Ec
Z50clY1apT0678oJV87jylVP6RvoUXK4K1fflYt25RJcuVRXrokjl+J15FKSXLlMV661W16WW14nRy5lRnJ3px/JvZx+JPcJyi1K
LgiWNzh5ZGAuk8cmT3ZmNXm6m3dWMG+xczYh7zK3jpWu3Gq3jg3OWCVvc8Y0+R1Xbl9Q7rNknPLJFxEOJdMTP5zyyacdXopKCQEN
Q4hIwQmf0gKhQUp70M6Vj0uKz5Vr48rlunK9HTngAcFeDnV3SmVo9F/3UcoCd2ZecNZuit9Zu+Una8oex/+tgPY7/m8F9IXj2aQc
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
eF787DnwRBke1e/wnlLol5SE+F8ihUwU
"""
_CARD_FONT_BOLD_B85 = """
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
wTCDpgf6+woRdnnXPiE+68VeewEJ4+4exDoXWI68LLp3A3m3P3ENtro1GikGMqdP5CNGInv+eazui2clnhMjejyMGSo8nBfF2zSR
AyeaZhUuvK46fZgeUG2fHNI2X12LluxEVm58Ve5PVy5Y339oltVlw3988dcv9pM73s+cOFicC0fW7LFP28XxvBN5R2r8Hehl7tzt
OeitqO7KknpzfZNgLHoYveuj73K+P9v63r2+mWnuqvdKWGFXvXPnF0u/HXC+0rGznGrbWZ5p7mL38llhF7tzfo+zH9rLp7kfevl8
nkxz37iXS9e+cajP/3ZG2E+9PDj2nJ+td+1h16MFwUdy+OdWfc/h5tz6zjVLUMgIbaXff9Ldnh17d4tKpY0GwLjibk/OeRhLX3NH
eSuPl0TXuDS4Z7ovPYXojhxekjJcGgz3+2ec9M+00j9JH3D9mAPu9591tDp8r8y7sqd1jvo36Y/j+1AR5aknifRBV6LmfaJHPPir
Hfhh12fvwb99FfwTHv4e7jp8FcBz7HqimdAJ6v3kO1Vdzo9a35bffcv5UQtt+d2/nJ8Db+Z3f3t+S99aSlMfw2ROMIfvcNJ9ZRlO
ndIGf9LL7wk65NFdIXDi2Xjwc527LHLtcOfO1K+4cHyPA3+qBT/h5tMOd+yEl+FXOvmc7sC/08J/DH/cyeflDvzfWvAbHHi+He7k
8+cenW59Sy34D7Hq5N8BX9zThV9twTvxl9vhu2BfFlG9qx+cQt/rwdv6AYGz0y6cGXTa4XB3vblH8T8CfNxrp8Pd9K3yfTV6bm+e
/ttFT7OffZP7lpffBV4/66oHN+SmYzPe9476INRVnxOd9emh575V6Ll/lfzu7+WP04/Hu/pxG39W/N7s52toxq1vVz8HuNPPx3v6
+YRHZ3c/f4ubT2c/B0sg6OXf0c9Bfr/Dzaer/3f1B/zUb+dv6/uJ5/h+f5Nf7OMuPcxO73sXv1b5Xm2Nky959ewch2tozqtn5zhc
Az6RW8/ucfhRj49d45CpePl3j8NO/NY47MJf7vc/pP4M4Os7+q/brlmAr1ulvdf1tPesl09Pe7v59La3l393e7/PzadHrn3Jy6eH
n14+3Xz7lEdPD9+8fLr51onfxrcO/Bbf2GlHz7ywSy+dwvyHB++QF0sM/w4X3qWXWuXzP3C+H15Fbz3B3Onl26kfTmEYF94tP3jD
zY+50uufXXRyr3XTrTQ+HHnxCy/9Kv1/le+t/s+GPXq7+M+e6qbrGU+d+C3+d+F38/+Obrnr8f+OLjuiyd8Tq8j/Jn/v6O6nHn/v
6JGnbv1PPAd/TjwHf+5YhT8nVuHPHavw50Qvfxx5/kAvfzx4l53VhX/7Ml88eA9fXHg3X9iwh99TLwd+f2+9OvDb6tWBv1yvsx17
65nuerFnOXx4usduiHj4XXD+nS7c08+Hu/u/oLj5rWJPdNNxe0uvdNKxrG866TixCh0netrlbMdefabLDoByHP483WMHRBz4M936
TFBc/NX0v2B437d639/bqf8Z06WzWx8wpznwp9vhTr95yKtvd7856NizT3fLfabg5d+l57kPuvCV9Lwj51w58PTKcg4eV07ftOOe
4O506aEf97530ct+wk1PT7nfu+hbw5zu2M9Pd+tzJujAn+nWSyC3XL50j4+b8LDTnt3joxN/eXx04reND2oj0Em3jw8Hfq8Dp3rH
jQfvGTdePl1yFPqRg7+aHd1V/u2rlN82XjrKbxsvHeW32ou/1cVnHvXGS1d7cR90061iV3fTf+I56L9vFfq7xmGL/q5x2KL//uVx
5ObfO47c/HvHkUdPl13F/Mqjp2d8efn0jC+v3G47YdrjZ+f4ua+NnwvL/Oy2k8n4cdOvPn7cclcfPx69PePHo7dn/Hj86Bk/Hj96
xk8Hftv46cBfbv9H8asA7u/pp9d78C4/UPikA1e7/MBWOkFy03XJ99Z8hXC/l36F/uiW6/Df39OPXujm29OP/tnNr6MflZbWsL9p
m7eHdGTGHsq5pNmOrOHVr7s/HffK6ew3T/BFt5zV2p3LuOlWanenvd7oldfVjpzu5tvTjp34rXbswm9rR+pSgEd75N31Hrxbz3bi
t7V7B/6yfXC/A4+sZs+v8n01+u5bpbzWOBOibn6e3Lu/m9980E23kv/v9hf3e29/cfPtljus4dHR0x+8fHra08PvaU83/9727MBv
a88O/GV+7XH6b7Z7foY1PHiXnmDe7cG76b/CgWd65GPSxe+Rjxtc/FXti/e56VadZ3jU/b7yOAC/JOPlv5qfMObVo1veHXfT9fC1
E39Z3nXiV7v4VFmFT+VV+FTp5hPzUXwXwKs9/sZNHrxzvD3BvZzMF+JRrz8f7vZrubCbbuX5PqA76OXbPa9wmwvvxmff4Ja3qp7K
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
nKgjBhOTicXEEcQviUuIG4kHiKeI3xPvEXtJSE4kv6A6qOOp86jrqK3Uk9Qr1B+pL2iStugs3UwPp6fTy+mj6TPoC+jL6FvoR+ld
9Dv0PxmNKWeGMFOZZczRzBnMFcxtzGPMLuYPzF4WIhGUZpvZEex0dgV7HHsOexV7B7udfYn9gP03Z3PV3HBuBreSO447h7uR287t
5v7Oc3yS78dP4BfyG/hT+Iv43/D380/zb/B/4b8WOCEolAttwlhhrrBGOEk4X7hO2Co8Kbwi/FH4VrTFKnGYOE1cJh4tnileId4q
PiruktqlHfJI+Rb5MflF+UP5K4VRHKVM6a+MUeYoq5XjlXOVa5Q7lG3Ki8oHyj9UQjXVjNqkDlOnqyvUY9Wz1avVO9Xt6kvqh+qX
GoPorl4boy3SjtO26YP0iXq3frx+rn6Nfoe+TX9Bf1f/uwEN3Uga/Y1JRrexwTjFuMi43rjbeMp41fjUpEzLzJirzCfNl80PzH9Y
0NKtpNVoDbdmWCut46xzrBusbdYL1rvWZ9Z3tmxH7Wq7w55g32M/Zb9i/9H+MkAFrEA2sMWpcJ4IPuZ+Fno19FmYDSfDA8Jd4Xnh
teGTwxeFfxO+P/xM+IPwvyN2pDYyOrI4cmLksqgZ/Vfs3fgN8fvjT8d3xz+Of5MQEuFEVaIjMT6xILE+cXbihsTjiTeTE1OtqQ/S
R6XPSF+eviX9SPr59Dvpz9L7MmomkanPDMncm+3I3pkrz7XlxuRm51bljs+dk7sqd1tuR+6d3Jd5KR/N1+QH5ifkF+Y35E/JX5S/
omxm2cqy48vOLbu67P6yF8v+UtZTrpUny+vLB5fPLj+i/NzyG8rvL3+6/I3yP1fMrHisMlV5SeVNlQ9WPlP5ZuUnlf+qEqsiVS1V
E6tWVG2qrq9J1Pyy5sPayXV6nVuXrGusG143vW553TF1Z9VdUXdL3SN1z9e9U/dZXU+9Xp+qb6wfXj+jfkX9sfXn1F9Tf2f99vq3
6r9okBvSDR0NMxrWN5zV8M/G25u2N69qPqH5/OYtzfc0/7b5teY/Nf+zhWsJtVS2tLd0tcxrOarlwpabW55oebnlw5YvWqnWWGu/
1kmty1pPbt3cenPrk/2sfif1e7p/bf81/W/rv63/i/0/6P9FG93mtJW3DWgb17agbUPbqW2XtP1X28Ntz7e92/b3AXCAPiA1YPOA
Gwc8OODZAa8O+GjA3vZx7X/smNfxfMfbHX/r+G6gPDA6sGXghIHLB5488KlB9qDcoNZBEwetHPSLQVcNumPQ9k6+c2Xnp4OfGvza
4L8M/vuQ8iEnDnlzyF+HfDdUG5oe+q/h+vD3hv9l+Ncj+BGhEZUj2kd0jZg74rARJ47468i5I9eO3DTywpFbRm4d+cTIV0f+eeTX
o4RRkVE1ozpHTR71h9GHjz519K9G3zj6wdE7R+8Z/enob8dIYyJjzhvz+VhqbGBsbmzL2BFjp49dNvaosWeOvXLsrWMfGfvC2PfH
ftHFdAW7KrqGdM3qOqLrgq5bun7b9W7X3nHkuNC4+nH9xw0eN2lc97jDx5027ppx9417etyb4/aOZ8e74yvHDxs/b/y68aeMv3L8
veN/N373+E/G/3vCzRPdiZUTOyZOmNg98fCJp028ZOKNEx+cuHNSbNKGSb+cdNmkWyY9Oum1SZ9N6pmsT66YPHTy1MnLJh8z+aLJ
t07eNvmlyX+a/M/J+6ZoU1JTmqaMmDJjyvIpR085Y8rlU26e8tCUZ6e8NeWvU/41VZganlo1tX1q19SZU1dNPX7q6VMvnXrT1Aem
Pj1199RPpv5rmjgtM61j2tRpq6edMO28addMu2Pa49NenPbetL9Ph9PN6ZnpzdNHTJ85fdX0E6afP/266VunPzn9lel/nP7lDGqG
NSM3o9+MMTPmzlgz46QZF8zYMuPhGTtm/HumNLNu5oCZI2ZOmtk9c+PMX8w8b1b7rPtnPT3rjVl/nvX1bGF2ZHb17IGzx8+eP3vd
7E2zL5y9ZfbW2U/M3jX7zdkfzd47B8yR5gTnlM1pmtM5p2vOzDlL5qyfc8KcM+dsnrNlzu1zHpqzY85Lc96Z87c5386V5gbnZuY2
zR02d+rchXMPm3vC3HPnXj335rn3zX1i7q65b879aO6X86h51rzMvKZ5nfO65s2ct2Te+nknzDtz3uZ5W+bdPu+heTvmvTTvnXkf
z/tyPpgvzQ/Oz8yvm98+v2v+3Pkr5h8x/5fzN8+/Yf5985+Yv2v+m/M/mr93/rcLpAXBBZkFTQuGLZi4YO6CFQuOWLBpwbkLLl9w
w4KtCx5b8OyC1xa8v+BvC75eSC20FmYW1i1sXzhq4cyFSxauX3jCwnMXXr3w5oX3LXxi4a6Fby78eOHX3Vx3sLusu6m7s7ure2b3
ku713Sd0n9m9uXtL99bux7qf7X6t+/3uvYvAIm1RZFHZoqZFnYu6Fs1ctGTR+kUnLDpz0eWLbl700KJnF7226P1Ff1v09WJqsbY4
srhscb/FoxbPXLxk8frFJyw+d/Hli29YfN/iHYtfWvzO4o8Xf7kELJGWBJdkljQtGbZk4pK5Sw5bcsKSM5dsXrJlye1LHlqyY8lL
S95Z8vGSL5eCpdLS4NKypf2Wjlo6c+mSpeuXnrD0zKWbl25ZevvSh5buWPra0o+W7l367TJpWWRZ1bL2ZaOWTV22cNlhy45Z9stl
Fy67etntyx5btmvZm8s+WrZ32bfLueXW8sTyquX9lg9bPnX5kuXrl5+w/Nzlly+/YfnW5Y8tf3b5a8vfX/635d+ukFZEVlSt6Ldi
2IqJK+auWLHiiBWbVpy74vIVN6zYuuKxFc+ueG3F+yv+tuLrldRKbWVkZdXK9pVdK2euXLJy/coTVp65cvPKG1bet3LHytdWfrRy
78pvV0mrIquqVrWvGrVq6qolq45YrawOrc6tblg9cPX41fNXr1193OrTV1+8+trVt67esfrd1f88jDssddiAw6YetvawMw7bctjD
h7182CeHfbUGrpHXRNdUr+lYM27NrDVL1xy55rQ1l6y5fs0da7ateWHNu2s+WfPVWrhWXxtdW762ee3gtZPWdq/dsPaUtRetvX7t
HWsfXrtz7VtrP1n71Tq4Tl7nrsuuq1/XsW70ulnrVq47ct0p685bd8W6G9fdvW7bup3rXl/3wbrP1n23Xl7vrs+ur1/fsX7c+lnr
l64/cv0p689bf8X6G9ffvX7b+p3rX1//p/VfbaA36BuiG8o3NG8YvGHchlkblm7YsOHEDWdtuGTD9Rvu2PDwht9teHnDuxs+2fDV
RrhR3uhuzG6s39ixcfTGaRu7N67ZeOzG0zZetPGajbdsvH/jkxtf2PjWxj9t/MfG7w7nD48eXn54x+EbDz/98CsPv/Pwpw5/5ZTj
zk6e3XD20LOnnr3s7GPOPvucIeecfs5z53x17rBzt5z74Xl1511x3hPn58+/6PzXLyAvGHnBtRfsuXDUhddc+NRFqYuOuejhi569
6N8XWxc3X9xx8YKLl198569afjXwV7f96uvNYPPgzRs3H7f5ts33XkJeIl5iXhK+JH3JeZdccil5qXjpoktXXbrx0uMu/cWlv750
x2XKZQ9cLl0+6fLzLt9xBbii64oXr6y+8oQrd1+VuGr1VS9cLVw97+rjr7726pevIa7pvObUaz66pufa0LXd11537WfXtV5313UP
XvfsdS9d9+Z171/38XV7r/t6C9hib4luyW6p3tK8ZfiWcVumbTl9y/lb/nL9Vdc/fv3Hv879+pRfv/brd35D/eaV3+z5zYe/+etv
Pr9hyg1zbhx544QbV934wk1X3HTrzbNvXnTzqps33sLfcs0t19zadOu42665fezt826/8/Ynbn/+juY7Hrxzxp0L7oredd/WcVun
bb3lbvHudXfvvGfqPVvuefhe/t7UvXX3/vu+4H2N9w24b9f92v1t99/4QOsDwx40Hoo8PPnhBQ+f8fCXj1z4yOWP3P2o+Oh5j175
6OePHb9t5Lap29Zse/7xaY8/u33M9hnbF2xfs/247b/YfsH2y7b/Y/s3T9Q8seiJ3z2x98n8k7VPznzy/ic/f+qy30797Y4d7o6T
d3z+u9zv7ntafHrw0xc9E39m6jNbnvniWfHZ9LNdz/7m2U93Lt65cecvdl6y8/adz+x8/bnpzy197ojnTn3uV89d99zW57Y/P/L5
yc+vfP765//w/GfPf7tL3pXd1bJrJPo7YdfCXfft+voF84WOF457YdcL//79wt//5vd/eJF7cfqLJ7/4+ItvvRR46ZyX7n/p45eb
Xz7i5cdeUV5Z88qlr7z+qvzq8FdvfPX+V3/36huv/uU17bXG1y5/7eXX3no9/fqy1599/W9vWG+MfeO/dw/YPX33Vbs/fbPzzdPe
3PLmzjc/ekt567i3rn1r71tf7wF7uD3anuCexJ6yPXV7+u1ZtefEPeftuWbPnXse3/P7Pe+9zb19xjviOye9c/M7v33nbfT363cr
3217d8i71/+B+MON7416b+J73e9teO+U9y7+4JMP6Y9O8GybCMjkdy+oWaC2fwVY8mOsVrwDJvyX9ylecHEP+92LwQVUOcDRFAlP
68DhjCbBHWAYOBcIMALGwAToggMBtgFNod8j0e+hAPR8U7xXuB5F33V0/beF702F6yz6TqLru9F3F30+g37bvfVegD4LdZM5MIKs
ByNgpudraPZ8fcjfK9DvGT9+/6DXf+z3jJ9ZvvT3x+j3B/9BP37K7yU/8huVJy4A/1977x5nc739j7+u2xhMLmPIZWbP1Vz2TEII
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
h4pWMaqBild+laRSVHWVpjqp61UrVVMNUzeqm9Ro20hNtQ/Z2fZh+4idax+1j9nWNs0+bufZJ+wc+6Sdb9aZf9qn7NO2g11g/2YX
2mfEh+J7s98cMAfN9+aQOWyOmKPmR/OTNLKBbGNb2Y5Ki16irygQA0SRGCpGiMfEAvhMn4h/qXvU/epB9ZB6RD0up8h75XQ1X/1N
Paf+rpaql8UP4t9qhVgsXlCrxY9qnQqoS1Qfda26TsWpuupmdatYpt5QG+UiEZQB2U+OlJ/LPaqtyhXHVD3sBHFYWZkiS2RjlqZh
f8rAfpojLsGu1Bij00V0E10xNleJngJRj+iAk7sjeriD7CQ7opevkwPlAIzY/eIBMR1jd4+4T9yL0btN3C4mYAzvEHeKSRi/NzCK
6zGKmzCq6zBy+zGWOzA+t8rb5HiMzUz5kJyF0XlVrpGrMU6lcqVcgdE5hPE5zGX+Kk9gfE7KU/J3GVJCKSUxGqPUaDXG1rSxtq69
2MZbv21gG9pEm2STbW0bZ1PtelsD4/+yfEUux5gmYmQTMLLJmH9pqhFGuiFGORVjO1yNUDeIpqKJud9MN4vN383jZp6Zb54yT5gn
zdNmAfaAReZ5s8T8w7yAOdFZdVVdzAPmQTPb/M08o/arg+pf6qj6Vf2mfldlWutoHafr6nq6oU7WqbqRztKX6Za6nc7VebqL7qF7
60L9gJ6jn9RP6YV6sX5RL9Nr9Dr9ht6sP9Cf6c/1F/orvUfv1fv0fn1YH9FH9U/6mD6uT+hTRhqN/baqqWnqmASTaC41LUwb0950
MB1NJ9PT9DUFptgMMcPMDeYmM8qMNmPNreZ2c4+5T6wVP6tMO9neZafYu+1Uew/2uIfMw2auWWieVUfUv9WP6pg6oRBJ6Mq6iq6l
6+iLdX3dQMfrRJ2i0/Q3+lv9g/63/lH/pv8wyhhT1/hNkmlsck0/c60pNIOwYw5VWeY2M8FMNFPMvWaamWFKzEzziHlMHVDfq8Pq
Z3VcnVIhbXQ1XVv7dboO6Ob6ct1e5+tuupfuq6/TM/Qs/Yier5/Wz+i/65f0a/qf+k39vv5Qb9c79E69W3+nD+if9S/6V/27PmN8
ppqpZeqZeNPEtDRXmDzT2fQy15jrTJEZbkaoSmaMucWMN5PMVDPHPKp+Ur/oqjpWJ+gk3V8X6zv1PfqkPm0uNv3N9eYOc7faoj5R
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
5JfAt8t3gG+QnwGPkZuBR8v36Hfi5PvM56gTOc1z2oT3qoYL3Y2s4a74BvH8NwHxcfE58fTNP5EzL72xk7rYTW34opvaMOil7mq4
2s3bcL2TurHhZid1i5d3u2e5JCLvXi/vQbfchkec1GNe3pNeuWVu3njj1Tnak1V39eLTz29RhCzdk7Vy8yZsS1iesCcBI5pwOGFd
wokEjGFGWqBfYEBgMLgmma0y22V2ZL3mnl6uq5fWxNVLa+nqxbdz9eI7Onpd47sHVCAKXL/43oF6AT/rFXh6g1x78UNde/EjPXtj
Pb0Jnr3Jnr17w/YqrHMPr2393balL0rYEM6b/kK5XvwMVw+coxc/29XLcNoW/5hrL/4p1178s669+CUJHzlta+yV28Yrd51X7ga3
3Phlnr0Vnr21nr03PL13PL0PPL2tnt4Ot9z43Z7ePk/vkKd31KvftvjjXp+eCusliARfQtUE7FoJdRPiE1ISMrkdzb12OGOe0Nkd
8/QN5WOe0NebG0XuGCUMd8coYZxTbg9Pr7+rh/Fw9BJGeXoTE6Y4etMSSsJ6WSeyTof1AjGBWLcdCXO8cud55S7wyl3k6L3gjccq
bzxy3X5J2FTeLwk7PXs/ufb8yrXnjwrr+V/MxqmSHc0cTr7sBuBW+7dkJ2W3Ym5XdjPmKtar5+n5/1QvxtOLdfSmenrTPb1Znr1Z
f2EvzbMX+FO9Jp5eyz/Ty85x9cCF9dp6evmeXldPr6un18vT6+fpDfD0Bnh6Gz29zZ7edk9vu6c32NMb4emN8fTGeHoVt3e8195J
f9bPnr1Zf2FvrmfvyT/VW+jpLf5TvaCnt/7P+sWbf9vd+Zf4WGJB4ozE2cwNTXw2cQlS97oy/0FPdsTTG+lxE7zUY16Ok64s8TF/
mWfZuLLEaE8W7cmqe7I4RzbSk03wZA28cpO8MtI9WY4na5bYKrFdIvacxO6erLenN8iTjUwc65Ux2avLvV5dnnJkh5KqJtVMqnsW
904F3LIKuBUVcIcS11bAfVAB98Z53Dteajm31bNczu2ogNtdAbevAi6ivYlHwx5A4nFPVs6dOp9DEHk+5/O4+KSUsL0Irk320OyR
2QXgcpkbC65z9uTse7NnnMVlJvVw9BozR3rNk/o6qeVcm6Thrj3m2F7SONeex/X3yi3yyh3llVbO9ffKLfLKHeWVVs7198ot8sod
5ZVWzk1MWpC0KmndWdy0pEVJHyVtO4ubmDTF05vi6ZV4ei43x7NSzs3zrJRzL3ip5dwGL3VDhN5yT2+5p7fJ03O5nckqOSo55ixu
T3Jscr3kJsylJQeY2++llnOHPb3Dnt5PXmo5d8LTO+HpnfZSPS7Z7+qBc/SSW2ZiFWc+Bq5t5lZwO8DlZ+7LPJSJOZ3cNWtO1s5M
xGPJvTy9fp7eAE9vsKc3wtMb4+mN9/Sm/rle8iRPb5ujNz15e1ZKFjyo5FnJe7PaZCGmS56bOjGrbxYiuJzcnM45PXL6Qvaip7fa
09vo6iVvzumctSH5GHyfuq5eVmNXD7KgJ1vvyDqntArnzSpK6eiUMd3VQ13Wu3Vx9XJyXT3Ye9Kzt9CzV+DaS17s1Tno1dm1t9G1
l7w5a124zslbvLbt8tp20GvbEbdtyScDbQP5KUlUmpuaVeT1UBmn5giR0sDVS0n3ZM3cHCnt3BwpxtOL9vSqe7K4cntpAdcec2zP
bUdKO7dfUn2pzVPbpKL2qTVTe6T2TaXU2VQu7XApj3ncjtRRqSXM3etxFekN8lLLue5eajm3I6W3a8/jZtN4hO15XEX2hnpWyrmR
Xmo5N9ZLHZsyIWWyU+4Mr1yXm53Vwy3X5VKnuFbKuZSnPHse95/qpTzrpZZzS7zUcm5Zyorw6ZKyNuUNh/sg5R2P2+pw5eNRzu32
rJRz+9zxTTnkje9RL7WcO+7pnXL1UoXXynLOl1rVmy91Hb0pqfFeH7jcnNQUJ8ec1EyHa+zNtc5eGUWe5XJuuNen5dw4L3VcRN9P
88qd5pU7zyvX4QLTA7MCcwNTPe5JcAsDiwMvBoLYI/bnHHb++H51YH1gY2AzuC2B7WFZ6gI3r8Mhb+oiN2/qC26O1OVejlVejnVe
jg1ejk1uaakfeXm3eXl3enn3eHn3e3kPe3l/8vKecPMGpqeedlvJHLcyTbmtTIsK66XFpMU6Obak1XPz/lkPVdQvOf1zinKG54zC
brYga2LWC1nLwa3Kmpa1IWsTuI/oTMnag9L8nt5httyVOexSxKX1ct9qpPVz3wZkHU5Lc/Vo5wrruVF5Wj83Kk9r69oD59rL92T5
rgxWunr2urr2MgKuPfftR9oAL+8AN29m98zewPCM0ganTQJGD6WNSBvj9OT2ALhGiFXSnvT0xrt6EXmnpy0GfhEwK2018HrA3LSN
SO14Vt6Fnl7Q1Utv4+ltTtsLfPAsbgvVIO3YWXXZ5aWWc0c8vZOeXpnLNYp2a9CoeiPEW40QbzVKapQOjFOjUbNGiLUatQN0zDgp
RMYRcN2ZK7uArHejocBkbxBzIwFjPb0Jnt5kT3avJ5vhyWb/qeyxRk8BPwtY0mgZMHbNRmsbYcds9M5Z3Ade3q1e3h2ebLcn2+fJ
Dnmyo57suCc75crShSvLGJwZnVk9E/2VMSazQWYScek+V5Ze1ZPVTXcihwiupvumMkIW73GZbmrG4PSJbhnpRWF7GV3dd0YZ/dx3
Run9vXL7e+U2d1dZeht3laVP8fSmeXq5rr30zuk9AgPS+5IVt1xwTrnpwz29UV654zy9iiyXeDnmuDkq6rUKWzTPs7fAs7fIs/dC
xmKnRcs9vVWe3jpPb4Ont8nT+8gr90mv3IWe3jZPb6dnb49nb7+rh5E57I3MT2470k849pqkn3b0VIazA2fEZMS6o5pRz82b4Xfy
prl7U0YTd2+CXltPL98tI6OX21cZA9w+zRjh6Y139CZlYA/PwH6SPTsbvn0G9pOMqa4sY7onm+XJ5nqyCvol40VPb72nt9nT25Kx
PawHfpfTyr3umnE4WjMHPdkxV5Zp3B7PjHN7PDPHnbuZzdy5W76zZg5yI+HMoW4knDnSjX8juLFuZJM5wY1sMie7EVDmvW4ElDnD
03sqE3tL5hLAMk9vhae3NhP7Syb2l8wPPHu7Pb3jrl5W3SzhRh1ZPjfqyKrqxgFZNd3oJCve02vu6fXw9IY7eqO803Scd+pO8U7d
EvfUzemfNc87nRd5p/M673TeFtbLOpy13z0bs35yzssK3kQH0tyzEZxzNgYC7sgEmgTGBMYHcO4FWnp6LT0974wPjPD0/mt/I7DL
HenAXnekAwfd8Y3gjnh6xzy9k15qOVfmvmPMru6+Y8xOd9+BMsfvGLPbufayO7r2sru7ViK43p7eIE9vgpdazmENZj+VjbmV/Ua2
49VnL8le5nBvZK/wODd1rce98T/gPnB9x+yt2Tscbnf2Poc7VP7nDzkOzT5aLss+7tBT5+vl+CJkVR1aM0JW16HxETLnfMvJzHHO
t/LPL8vfH5T7mODHOakTPRtTPG6aQ0ty5jjcBi9tnsdtwP89Du/5/DkLchY53Ate6oac5Q63ypOti0jd5HAfebJtHrfz/DKEFFfq
i4Hv03OA72Z8mY4GXhAi+UrGVyn6NvXzoSrAJfpvwFP0fODZij4DfipUFbiU8fNlvwE/rC8Hnsm4SNFnw7P1GPpxSq3ZAvElnPeJ
0FzGW4HnqqPAy1mynCXfqDIh5f1lx4CfJyw+ZbyaJTPLoCOXEhavMV7IksfLdgGvJCy+ZbyJJbeF6IbbO0LTwQ9RCcC3ExavqfrA
H6pHIblFXUElEhbvKar/o6oUkuvUcOCbCYtSRZ+Cv63I5iB1JfA4wmKVak1lKfobwkkhC/wkYyOpVpWZrxzaxZJLgFNVM+h/T3Jg
kqfKfwAPV22B7wwpssP8fOLRP63AF6tk4Oll+6hFzC8mXmxj/L56AngNp45UGWwnFngK8/OZn0rjKBfyaH7EuJQlN1F9UHP0v7yb
+Sd5LDYz/oz/ku1lTh0tqf8nl/3K+rtY0pT6k+VPsfxJlt9DcrGZJOJllo+jeSInMx4cSgEexbgg1JElhEdw28cx7qrWMH4YOF79
nf4+U21ljPrIuuoN4J7M91RTgZPVPBpfbuloxn14ZPuom4AbqXuAB4ZaAt/A+Kqyr4GvZdxP9QXuX4YZK7OYX1z2C5f+EONhXM9m
XJM7ubY0gvuoDpirhPfq5cBfqrXAOxjvDKUDH2V8mGfgzlAcSwjv4dXxlYNXUSrjo2o76ywA/jFE6+IM/3XFZyzfo14m+5z6FfNH
mP+X2gZ8qGw/8EHmy5j/OkTz/Au2c4DtHFB3Af/C8n+zfB/LP6F+xizCGhHvlO0EHlHWjUaQ2ituKCsAflPdRqmK9or16hHmR/J6
6cX6ZbymqO1vqbGcl/5G5F3+s8zhnDo8RH+j9aG8n/uZcn1AcrVbdQLeTFjeyPxXqjrwp4TlKOa/51kxmrDaqQYAv8P4Z94ThhEv
bydeHVCDhNQX8xx4hHj5LvHqoHoR/FzCui7P53cIq8PqcdZXLMfsVf+WzyB1HsmRV7Emzer5LP9VjWDL44BP0KjBJs3GUyqcaynw
z2o+ybmUuZz3jCR5EUuKWPKQep5WPUuGO/bp75V/VE+Bj6ZSxPeMv2Z8SP0EueZ5spfxDsZH1FeQV6LSxX7GP/C+sYt4dZOuBjxB
LYLkO8JqRtlp4HG8o/7A/A06CXgKrU01jtad4pWIub2Gd8gvILle056zgHtsJI2yvJ73hy94xN9WNGe2yY+oFSqVMa2yp9Q0xk9w
z8xnvIx7bwrw3+Rs5h9h/jmuM83nz7n0T9RG2sn5fLmRe/hdrvM3POK387rrxPI71XHwAxl/Ht61uD/v4917E++QY3gPH62GAvdR
b1EuTbO6kLCcQetCneSxuJ94zIRNkDxPGH1Oqc8yP0T15/oAS6tepX4gLK6jdYdRKOC9ejDrkCRKYuXKJlznwXIP8Bjm/0lzUnwS
8lPvEUbeEtqpuA6NuP5R8k229hjvbHMZ72I7b3J76ZS8XecAr+NW30g89oe5vKtTGz/kk3Ed5RI3kEQcYMlzGnNb9GPchbCcqGn2
vqxpz5xPWBQw/6l+kPIyfzvjpZp23ccJi77Mv61fAT+E+bs07dV1yupCMoNb+iWP2st87s9lyd3hceQdu1oZ7ZAhxkt53Gfzimso
7wZOlB9SP5dhtoh5NK/ELAU/RMbRTMNsv4f3tHt4T6vKu+hB4BPcG/tZ5yjvb0ck7VcP8zpapw7w7p0N/CtrHpW1eE3V4rEg7+iI
+B34sbKfUVYHRXv7K4z/Tli2VTSOI7mfO0jSfIEk4hXmFzL/vF5I+ixZp/5JX7dW64ETOFc1rtvvLK/GEkstFceVj9Y+SzTVSlbj
07+aygeO4bOsnqQzqDbtEmIrn+D15MO8Y9zC+H4u63HGS3leXca4C/Wbor8K3Vj2Jfch2amvGvCaIkl9tlOXSsQpQJK6rFNFTWY8
h+akGsiYyrpIzWC8BNinihiPZzydMdVwuyL/J4/aJWpq7ORigq7HmH7bbAb3fxrLw17HQ1RPcR/P1bcUnRdb2QNZyutlG3lKYoa8
FzYvK6N6rmH991n/EUm7fSLLd8hPwDeX9/FpRXm3qFmcl88y/pnrNewH3se+00PyVvLi5HjWJwszFH3f4A35PfWepJmzmflYOYp8
Zq7bYO6Zb8mLUAllJyBZVLYB+DbCcohk76vsA+DtMo5WStmrXHPyWLoQFvMVzfmbyTsFP4I9VernQ3xmNQiR57yRPEnxBfu6n7P3
uJ75HbI2dGqF6vA8hH2Vxvplkk7/YzRG6LHVwEE1AfgWuRh4Gte8F3lNWGux3M+3w8Lr3P9l8lrg+1lzj6Dd+HnW78v6D4Xqs0dN
K+WkGkWeLeNqPE+Uuo9XUBWWPMw1pB7wl71PmFaWvFrSqdeMJc14rT0m6Dz186naiNfmw+GZwLvWwzzim7j0LSzfRCtFbaV5qNbz
bBxIGKfb51R/OmXgHRH+lPEB+ut4ObrsRTpb5QGe4S/TmUsSSbdO0Qn7OHtZhH/UdXmPolRJ+mjpbvIzWRLN+p+TBH7dXMZUz+9Z
/iHLvyYe52k8n6SxfCrF8lkWz37+aMgfLDsCfFcII6XGqDp8Rg8BvpVOK3UD+yF3yGXcriG0O/Eptp3LOsjyL3m2HCE70CH/NoPH
cQLX6jvixV7eSaqwPIr5LN5dM1UM7efMT+AzJSDv4R01huupOG+4LLJclfUrs34U68ewvBqtNew/a3gPp1WzgXfp97i9m9jC2xT1
iG20b4tlLH+J5Z9z1FNPvUR7O0ej+3U+SyayB0t/SVzGc6aheIv3f9rbX+TWvcAW5rPl/boG9wzJtzljQadzkE+K5XTuyKo836qy
tQVckyF8Ht3Fue7iXNexvB/Lx7J8LMtHsp2J6luKRtn/+Zi8GvUa+zb9md9NeyM82Dnswc5hObXutrJXKL6Qf2MJnWh9y5ax5DaK
PgRFQzm8V1/Oo1PMkkw5E9Z20WpS2wjLW5nfqZoDfyOvZu+X+INcn4M8Wz4kOTzh5hxbzWVMIzWK5GIPr8R8OiX1cZp1+ke5jf+G
m1p6C7f35lAh8DDVmfpHfkw4dAf5XXo2ySWNwsAQjdfLzL/I/GaVwvE++W8TyjbxHGhPu2soms/Z9jxL9/AqLqL1wjN2I8cRu3gf
+1F9xCuUPLofeF7RDXx0mtPZvYfrtpfqLL7iOu9XtEIzuY2ZziydSSMVohEsVldxtE7xS2OeVx1pRYurdAvgdmoMt5FWa9hraqdp
zq8P0Tdpruc51k6dIs+QzlycsHXZNzjF51c9Pq0IL+HS3+WY9GfwNuI7FzOEEnPlXuDYs75zMdAOElVskS0S1fi7JjH8/Ysa/P2L
WP7+RR3+/kU9/v5FQ/6uSRJ/1yTZTrMzRIotsc+IDP4uxpX8XYz2/F2MXP4uRkf+LkZX/i4GtV2bOLPUdhd9hDBbANsBuwB7AQcB
R1Cvp0CPAU4CKBIbDhn6AXu6sNGA6oA4QANAEqAdIJ2iBMBE8DlC+GqCNgO0Al/X0elI+x9gGvju1H5AAWAQYChgJGAsYAJgMgDn
ObxfgTYKOxvwWLhu9lnAEsAywArAWsAbgA8A7zCVmEfCbgXsAGD3hVcp7D7AIfALQBHlIu4hKuxxwKnw9ZX0e8O+quH6o96Svqvn
iwekAHDikaeH+Er4Mh1oDKC76aJEkhgK2lK0FTGiq4gV/aDZSt3BMdo9woiaoq6IFykiUzQWzUUbIU1t2lVMPM0ZHUdvkHRrXrmt
yFtWPXkeHlJ08p4K0Tf/YmC1nvCLNBEQsvpyOsOrvxPC+qieKeFxVG9B/EXX01q5aCR4nyAPKprnYFXKg7qRhxlj+9tBF/wulBSV
7ABbjDRXQt8ua+XccEifmNDvLWHsBN2aiLHjb6th7ATGTmDsBP0Fy72AGfQ9JF6z9M1EKXryt9UKBZ0IV/OdiH352yMidB3jPYw7
MEYPiItDbUkz9DB/1+0txptFJbQqTjRAf9O9buT39AiNI7uhu2mn5tVer6yE308R78NxARzyef0huT/ID12nqYQOfAMh3UQYeQvh
QKzJwXaIHYr1eIMdYUdhLd5sx2It3mrH24n2DjsJa5HuD7zfTuebA+nWwPA9enO8m/TCt+jN59vz6Oa857BCl9h/2BfsUqzPZfZl
rM+VdpVdY9fa17BGaXQG2utR1jS+i/BR6C4r1xAdMJhYexJrT2LtyXQA1pvEWpN0ayfGSWKcJMZJYpwkxkmGb7UUEuMkMU4S60li
rCTGChGrwNwR8J0F9uFwGtaaxFqTWGsSa01ircG3EBJrTWKtSaw1iXUmsd7ggwqJNSZ3O+UfAmBNyeN8wyd/GQ1evlBYT6qqQ7Ef
KKwpnBBCYQ3BkxQ4n8LQBpAL6AzoAegbriPVjfYh2oNoj8FeEwbiKQ5sIBGViUYcQQ2hiFpcxzgg6R1TY0nRuOC3CYJjP8HRchX2
g9uwf3MNx1otKTIRufy9pWvk68Dt+VtNBZLm5eVO6tvArZlvz5od6OQGJpud+dtOhXwm5aKPpMhTlwIPUDTvukm6z+suPkdLJM2+
nvI7elMmf6J1gv6T3IsyFOLT9CL6Nhj3M+GpjFPZzivMh1PfZowdJHSK6hD6jfxpSD5mTG3sI0vpW3js8dPuKEOnFZ1YJlSd+LIf
wfeX9G6lq0T8Kaz8BvJDGHsZ+lSuZzuEWyM15qx9LFd0Fj2wkotEf/wv4m84L6Hzld/0XcV+Qz6/GbxL0nk5nCJqtO4rsqnJ81tM
MXDoENftKsW/PMdRGX0Hcotcd9Z3IDP5O5DLve9A+vibjhq7QhXsLg2E6di+t18079ans1+M7NMj3y96XdMbeCRrh/dC+lakRc4q
ohraUr2ClKgLpkRfMKWyk3J+zaqiZjWKi0eNFyOGDBk9VoxlPGXoqBtvENOG3zimWJTcOObG8WIOBMViHuNnR908ZJRYwng549WM
32D8zuhhQ28UH40jC9sY7xk/5rbR4mDE9z8t3RiHWkXz74FLB9dhXMU5E+hbxtVFDb6VVzJWOKdqO7SmQ2M51X2qxU/VgA3aexH+
x3AK8ZRC9282kcuiJkZtqZxSuW3lWdGDq1St0qTq5Gorqp+umRI7MnZ33Mi42XEb4/bGnaoTW6d5nWe5vuQnKbEOc8iAqwJ7NVBy
XZx4DcSrYg1S1os3xAaxUbwjNonN4gOcZVvEVrFNbBc7xE6xS+xGbLpX7BP70Q+HxGFxRBwVP4lf5AlVWVVR1dRFqoaqpWqrOupi
VV81VAkqUSWrVNVIZavGqkiNQsx1h7pTHjOfmU/N5+YLC9/ISvO1VWav2We1KzM/0JP9zu63lW20vcjSudKfxzqab4SthV64WNTn
O2pf4/tewze/hm99/ZDvQaW7a8+///V78S+6AVX8KI7JX1WUilaIslR1VVPF8v2n9SLuck3ju1Gvpztc+f7ZqXQ3bUW31no3tR6m
O1pNmQlZYyvZajaGv2XOHiq8qjkyTebI5rKt7Ch7IBoZJIfLMXKCnCKny9lynlwol0h4HfINuUlukTvkHnlQHpUnZJnyoY5xqFea
ylHNVVvVUfVQ/dQgNRw9OkFNUdPVbDVPLVRL1HK1Wr2hNqktaofaow6qo+qEKtM+HaPjdLxO0zm6uW6rO+oeup8epIfrMXqCnqKn
69l6nl6ol+jlerV+Q2/SW/QOvUcf1Ef1CV1mfCYGfm28STM5prlpazqaHqafGWSGmzFmgplippvZZp5ZaJaY5Wa1ecNsMlvQS3vQ
J0fNCVNmfTbGxtl4m2ZzbHPb1na0PeAHDMLJPwZ+0BSc77Nxlj+F3kqA/5UImowdMBW0Ef2BFWgW/Kts0Ev4ngUtLsPe2AKUbndu
DXoFfK8rQdtjv8wD7QBPqhNoF/iK3UCvwh7aE/RqeFZ9QK+B/3gtaCHm1XWgA+FpXQ9KNwUMAR0mhosbQG/EznYT6Gi+e0CLW8Q4
cSvobfDEbge9Q0wSd4LeJaaIu0HvgWd2H+j9Yrp4APRBUSJmgj4kZouHQR8Rc8WjoI+LeeIJ0Pnwk54G/ZtYKJ4BfU4sEs+D/l0s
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
"""
_CARD_FONT_LAT_B85 = """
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
67DaLOX+M4f7vLGpb+7RyxGWqpV7PR7yb4s+LUDncXaYkEKnrz65elX5xDWduM/D+j2svmL16oryVavKPa4Pfe15AZq1Alo3tnC0
+f3CtrorVPODlE/+Q+r6EnSRcv/UBt/UmuXtP6SkHqhNNjlMK/jhYPHHgjZh405n5e7n3W3YBPc2T+76EyqEJj3ZiFZRkp2bFQEM
ozDjY0tLFhUXL3Zfapo90jbwZFGxUu2dRTabi0iQD2S1/N7p5r3zUrOBweTpPulmKkT/KPQPqBdCj0sj4h3ERFPiQXegSfES/Irx
yf+iH1yhJ67QD5ROV5T8K+7DTKICE+GQ3A2K2+1S3GLLhjqlYcUKKolhVFqxov558WXa+plnlM8bRiifP/OMLwclvn6Fz+G1WTx+
gm8jOZBxs3mNAvdWS/nuVu5WiKjQm028Nz/15k/m+dk5mBx+5M3P+rtbeczCs++XX2qefwI7z/OrdbiaXWATm7L/V/inu7f55J/I
Lqj5NfybxmcL+qNoNvrLOlGwSaHecSD1nrGaCatWKaetbIz7L1aarXbSyr5Vq+8Z/L4IHrhX2TNb2bMX+lfmOjYw2J3uV370veWD
7q+NPhoa1nvLn7d6FZbIe3PA42/uTMBj1arm5Y8NHoillpVpSAwMZuXkP5XPTFikjakDICBjsd1HV1m1in1qVU4jBvRRwCbb6t7R
vHjhiFsEktl5Ogzob0gGZtBh/1X5yHns7XSU3Y//o7WREQrNWLVKuAKI3Mt8XjqQToex88ED3fWABLD/+XvapAPX+tg8VpF48SkU
lXtSGSgKp2d2L+5tmC4+Nfu+LVy1+ajQVgM0r4XqcONC6Sfx9eZ2M7Ffw/7ZUka4OKQhX8qt/5jb3jwpVdublLGSv0EYX0kJYt97
7ICPuhbNFicPFFa7RHF6w1MchielCkOcnMjf3NN3oQ3EQ5cPvnx9ZIDwf6fPFMPK2wv9fabgqpGAsP/rfJAEhOFX+NsLDSub+SDh
3A37/6VXD/0jnvULvz3yO149vLJ3v3Xshjm/SZ712/qG20/es47dKwv3rkQ3XKusvP2kvsGzGPs3qflKdOatmT9cS64fUVn528uV
+t53nvXgopv8n9aSN9F1z15548jfEj3rOPRf3W+vvJeqIHX1gM/OxbiaGv1XHqY232p+nagRS6QaOYwkkV5OSwrMGyR9oC0yqKXe
HGgzhfVLhvo+kYVxBU0YA/7ECZA5syHIvDuURa8kkZvluNAjASHt83/IylLyubPurAwMZiK3oNoqInOzICfwAp1YSTW15f1pe+XM
IUXXFPSE3n3tHTnsuUGTy9e52gtn8FCjoKRNLocz1AHgK/YBfMNJFBniNMf0IFZ9REiYqNcLEUa5X3QTvgo6LHeG6oXdxLQyOPJo
xBvBmw3kiEQR2xvKDRN3NO0MaIypjlkf80iMKUbCIEf3oAwY41pisY+K6av7DiHmdw8dwvCiHhzfeh2Rpns9PNVwdDhDrD2oXjQG
6vUmMTS4XwTip6KH2AWFBOw2iCvJZrPhSBBDxBSOFXcZYGvioooO68PIIeUtjW/ANDnsbp30sIdb67wckl1QeivSlpQ6I9v3sKbr
W5tiwvXRrQ0kTtYntTQkpPRr18QoDPt0wsT9uzutMXGJu5PMdCVpe7T1GyayOUKXdCSqha09uufOupp1q85Ul2Wq02pZq011j7VW
6xoDm7C2S8A9dket3pLY1AEroKr7s73ITq3uBeAmVLtay8NjLanITA9zPaQxD285dSlkgDMirUeQ3hQRGaY3GUisrLfFGOIS+6X6
UMYJ42IQGRu/22ZmKwNTNofrbEdColuqJKHj/ub05Nqbsd+HGA8hr73jWxcaHV4aXvGtF2/dqK2tH2DfVts9m44+DTxBhbORi1m4
cRZLbQqylQNvhcik5IkJUDKUU1LyTst3Sob7xdoSy8onp8G/yQ0FvLDhxcVD3xmwzl2tRd5iZbgqByOmyXulm2QkrmvS/Lvgxn/V
3Zxm38tRfdbkqhtVtV2gMG1WN6b+DoJ2TK3j4ITBxb2H9ZhX2Ckzc2Ph8V0PL7pYNnr8g5PKy8cv79Ejq+0bzlf69Zs0881e/aXR
o3asnTDWP2hYRm637rnZYuFr6eaw1qklzuQkW3D6s6u2jhplDk08mhMd07bN4L5pia1Dkvr0Xb5rQHFAi7iV48bQstFP9PMjd0CX
9CyameEswFhsh8Qt5EM5VI0WQgQ1WojZLiR+OO85OZRHSHFdkIIbW0l/5xrUi84gkfyPzPS0gkgV3FX/JR4zQAvCgk401Sg8eu4w
U4/BWFTX8+pL7pzeev8wLapLzaj7ZgfYkcPuk8lpLqNlrEwqk2fSmWymxAMdU80BqjL21Cll4alT0t9PnTpFqHuOeEO5Kd0GSpY6
zQzopaBbFxFWD/NBQTSdML2HPkFPa+6XP8JjZAJBt/pQsshLFuHPG3gomD/nmIr4XsUoXmbhLJkms1zWgxWzKfQBZgghITSOxNH2
pD2VxyCGQqLiOHT1Oem2codQ1wHgcR/pOmlB5jltEaYQwRKoo0TQWwOPi5bjMfr6liYK+kNEcaSu2NASI4R4g/VAQ8Wol9Y8HlbU
g21Ljm1L+PPHtiXHtiW+58/3mwLiotkYLYJPC5rIjSFaCJ8CqsbwcbvyouICk9IWP1CcVJCRZ00IiU9bzB4YltBJyrMFB2S1lSfO
N8W0DAq0t5IrFpiA04HA6TWc06ucZsoERgSBFRH6v5fTrdEjfAQJpUkkCRSDrnQ4GU63k+30dfI6DQaeC8BzAXgucJ5bEgX3hyee
+wF5TvXA9b+JNxozpTtEJgucRpFIrF4nMtyme0Jl7IkmfjaP1OPBScdx0vH4s14xv096pwVFIFBEIWghohi0FQ1kjBZxy73jyNk1
u3atke4ot/fu9cPscadRECmp1wkS9WJ2IkvDTAv+YNS81f5vQRTahEBkEwkVTDCtSxDiZURUjUzk3sHxPCveoMa9e3FnBXV9KMmN
eYBrEJniDNYR8XhAvTeC1zktgpfrdJaXlfeJ4MUxae5it8kn730yUb+gXq4P5weVDx0y3jTfWL1u/XbpTm6eo8OChx8CSdwiBSuT
pC9BEnu+Rf6HidBxid44J349VnPx8nQ5zcURexf3ltOnpS8/gd7xB6ipvVzSdfitiIiCTg8l8C9F3BO9FnxKuQutfY3W4qkeWz05
rxRLqTwOTB+nzWxGf/Bmk9lUFLDJiN3T6yZLgImaWayYa44lYaZLaoiu02r88ry8S3VNEcx55PK4cIrx7LgH16agwqC6nT/Irhz0
xBF2tzwonW9YIS6ut6oRhF8VFzes4NGVGr/DSAP4Lb1A7QHQByyPhTHq/cnrZn189reyowV1gwdvOiXccIUqP/zUhsdQICyP+5fP
exNGBjXm3gng7NC+tabBpSMOwfz5PYzbvZ9sllfqeHj6oKYQfDeDZDUInzpqpuQcO9ivMiD+zb/IYQ3Lnxu/9b3PoYzNUMZt7oEk
3RlhZJvoMoO4SZaANUKsUR8QazAGms5hmBRXVh2PwIexfzF6FDqMRm/3iZvZ2I9PuXd89LF0vqZhaU2NyL87vaYUiyN4DOd49Hyt
Orb1dYBrYjavq1kqVHd9Y96xkwcXLdr06kFFqR+/Z/DgbUPe3K98NaVoUvnNH9ku9/jt24/uZA+70pUryvUWLfe1af2O+Cnu/8jB
4rh/DgOZANNTsoItE/U6kUC7JkYey4iHF4Wmgt6oA1DyjFwijcTY1CK8se4sXGaNXDaNmJKnOEAC4gMGBQhjMP4oqE8Wu4URGPzC
d4SJF5T6dLaOTlT+jKisg7reA/jgarfHne3joyUmylFaCGPbisTATZa1icuS5YSoCANgGJ0AmiRNiLWlhBhiI5IxDpOLh7LWAsR5
IiyalE9Mt26E5uV54p33rQ1tQjeZo5sMf1pnEzBXnCvNlefq5sdKOGyrQSua+xkupJ0putWwAFH01lFHaWlH+4ppA/aXjX3vgYOX
e48ckZGi18knPv5Y7LZ14vKSERinYnqPZlEscmmwwneOEFYtDCPpZDIJBD6YyHP47UwMZxFwFon6L5NMIp/RxcwkdBOmCS8Kn4ot
xJ5iubhQfFLcK96S0mFu2FJ+WP5C1123Wvdv/Rj9Iv1O/WUDNeQbXjI+YLwakB+wMuCvAb8GxgXODqwOPBHYEPSnoNrgtsHLgv8a
Ioc8GHLbNNtUY6ozjwberQmts/S1PGSptnxsqQujYa3C3g0PCC8O3xERGDEi4kjEHWu8dYz1vPXfkcMi10d+G5URtTTqQPTE6B3R
V2Pmxa5s0btlu5Yb41hcVNy6uDNxZ+Kj45fGf2GbZPstITrhaGJ04itJUUlLkrYk1SYXJz+cfCD555T8lC0px1KjU3uljkl9MvVQ
qjutIm1u2qNpG1uZWsW2SmtV0GpYq6mtA1rPb7289Z9ab2n9Sut3Wn/U+nzrH1r/lj46fU760vQ16dXph9I/bZPd5tM2l9pca9PY
NrptStvKtq52we3i22W069FuQrtl7ce2n9J+fvvl7Z9uv7N9bfsj7T9p/3XGgYz3Mz7JuJhxLUPJDMssynRl6bJCsxKyOmZ1z9qY
9UrWe1nnsn7KqrfL9lB7S3tre769l32Yvcw+y77Yvsq+1b4zm2UHZ8dlZ2R3ye6fPTJ7Yvas7OXZm7N3Zx/O/mv2Z9nfZf8zuyFH
l9Myx5mzIueTnK9z/plLcs25Cbn23MLcvrkTcp/IfS63Jvft3NO5F3OvOkY7Jjsedax3vOB41fGu45Tjagdbh8oOD3VY02Fzh790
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
"""
_CARD_FONT_LATB_B85 = """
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
zkjK2JhpzozNdGa6M3tnlmZWd8jokN+hV4chHcZ0mNZhcYcNHZ7q8HbHxR3Xdnyo41Md93Y80vEMiMrdnd7p9GGnrzv90qnRVewq
d93hWuHa5qp1HXAdd511XXRddTVkyVnhWXFZ7bPysoqzhmXVZp3M+j7r12ySbc6OzXZmu7P7Zg/LHp89NXtO9rLse7O3ZO/Mrs1+
L/uyO8N9l3ud+3F3rfuw+7T7srve3ZhjyknPKcgpyRmfc3vOwpzVOT/l4tyE3Ozcotzi3Im5M3Lvyv0gLzGvY16XvD55Q/PG5U3J
m533Zr4pPyO/d/64/Jr8Rflr8n/qPL/z3Z03dH6s8zOd93V+p/OHnc92vtj5585/dRG7WLq07ZLWxd2lf5fhXVZ3OdPlSpfrBREF
mQW9CoYUjCm4o2BxwcaCxwueLXij4IOCzwsuF1zrKnQN7RrdNaVrVtfCrlO7PtL1+65XC2MLiwsfLvy2m6XbU90+7PZjt1+L9EVx
RblF3YqGF91atKzokaKni14u+qTol+5h3RO6l3W/p/vr3U97BE9fzzzPSs+Dnuc9X3ou9bivp61nUs9OPbv3HNxzdM+pPRf0fLLn
4Z4Xev7YK7lXh179e1X1mt9rTa+He73Z63Svn3v91VvqHd47s3e/3rf0Xtl7Q+/ner/Su7GPqU/XPr371PS5r89TfY71udY3pK+r
79S+9/R9pu+Rfp363d/vcv+C/qv6v9bfO6BswPPFpHh08Y8ld5ZsKnmu5N2SL0rowMSBMwa+OfCbQWSQc1DJoOmDNg56adCJQf8e
rB/sGnzH4FeHRAyZOeRKadvSotKRpXeU3lf6XOnR0u+GOobePHTJ0FeG6YaNGnbrsEXDNg7bMey1YceHXRh2dVhjmb4ssqxz2Ziy
RWXbynaXvVn28/C04aOHzx/+8PDXhp+9Sbwp+6ZhN9XctOmm2ps+u+m38ujyovKp5Q+V7y//qrxpROIIz4jxIxaNeGLEgRFfjzSN
zBt588gNIw+NbByVMqrfqCmj7h/VNNo0umD02NGLRr8w+twYYUznMcPG3Dbm/jFbx7wy5uKYq2NjxhaP/WFcxrjp4wePHzN+5vhF
4x8Yv238q+PfG//1+CsVqCKsIrGiU0XviqEV1RWzKtZVPFKxu+LNik8qvqr4taKp0laZVNm1cnDl9MpHKy/dnH/z1JuvTug3YceE
QxOuTGwzsc/Emok7J3488eLEa1WJVeOq7qnaU/V+1ddVf0wKneSaVDapctK0SfMn3T3p6KSvJv1ebaiOr/ZUT6q+s/re6iPVdbeI
tyTf0vuW5be8OxlP9kwum3zL5Lsmb5j8+OTaye9M/mxK1pR1U05N7TX12ak/31p968Jbn7j1g9sqbltz2zu3/Tmt67Tx0+6e9sG0
76fbp3eaPnX6/dP/w2QlEsa/XvMfdLHCXPgHitdz4fhtw6ddNP/PGu9u80nDLRBXz74hsD/xJKoWPoC+cSdofRnosLwPrZU2oq16
EfWUG9Bdwh3oMHkG7QG3A7TCdHj/OTGiaWQYmgH+pwI7u20jmgDuX+C2g1sNbiy4J8AtVp8XgptK3OgyuKUMhubEHWg9YLpSzkJG
6Jbekr5B1fIO8OcqTt4Iz7XoLaGBuab1shvCIZ7uGryDcBnwl75SfDkd3h1G90uzAdZiCAOY+s9QNzkDOaUPm65IJ9FYRgvDGfy1
kP/HIjeCjMZL1WiktB+9IB7g/lhpGhpJ7oJ07L4WvSAcYK7pLWmYcq8vR8+xcGmxko7FI79C+sNA52coFt5tlfJRvK4K9ZfSUTzc
R4vPMFgYCVewyHxGv8Z74M9uzic7KgY/msUBvMLAvQeKfay4HPiZgZ7g/Afe8zB4B66Why2FMlmKRosIT5MuASw7WsrKB55lCL8L
0s+G9If0/VGV6iYz3nO+t+L0u9mZfMDbuc1lwRyUQ5RSFqCVNKAekLdDK4cb3D6g8STqwMsiwPGy+Bf4h4BvjO+tOP0ENJKXxbRg
B2VwRi2Ly+Ancf5r5dDCMb6AP5iXRaCDsuBlBj6jleXX0me08/z/xud1FMqc0c/rCOMPw/G/+Kw+83R/5wMvpdqmn3XHgVfD0E7g
cQLQyXkNfjL4meCbeRkwPqi+9DukW8Cem9azesrbCdRV7qLVOIq/kfnkrPIszgI/qWmHcL3pSyVv9EJLX/cVmiIzHrMw1t4Yb1v4
hnJUrT8Ez9AGWTtQ/Y3aM2uXrG38rQ9tlrebFj6vL1Bm/6vP2jtvc6yOsXJW2z1vey181r55m2Zt14iWQltaqbo94C5B2ykHfwe4
Qwj5ShDy3g3+aXATuPwDB211OryfrlccyBLebhHA+4zBBHc/86We6DNwb4G7n/kQJxecW2qHncwJz4HsLEfbAcZ2kAl7Qu5GPc1t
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
"""

@st.cache_resource(show_spinner=False)
def _card_font_bytes():
    try:
        return tuple(_zlib.decompress(_b64.b64decode(x)) for x in
                     (_CARD_FONT_REG_B85, _CARD_FONT_BOLD_B85,
                      _CARD_FONT_LAT_B85, _CARD_FONT_LATB_B85))
    except Exception:
        return b"", b"", b"", b""

def _load_card_font(size: int, bold: bool = False, latin: bool = False):
    reg_b, bold_b, lat_b, latb_b = _card_font_bytes()
    data = (latb_b if bold else lat_b) if latin else (bold_b if bold else reg_b)
    if data:
        try:
            _f = ImageFont.truetype(_io.BytesIO(data), size=size)
            _f._card_bold = bold
            return _f
        except Exception:
            pass
    mpl_ttf = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    for name in (["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"] if bold else ["DejaVuSans.ttf"]):
        fp = mpl_ttf / name
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def _has_raqm():
    try:
        from PIL import features as _pil_features
        return bool(_pil_features.check("raqm"))
    except Exception:
        return False

def _card_text_width(draw, text, font):
    if _has_raqm():
        return draw.textlength(text, font=font)
    return draw.textlength(_shape_text_for_pillow(text), font=font)

def _card_runs(text):
    runs = []
    for ch in text:
        kind = "ar" if "؀" <= ch <= "ۿ" or "ﭐ" <= ch <= "﻿" else "lat"
        if runs and runs[-1][0] == kind:
            runs[-1][1] += ch
        elif ch == " " and runs:
            runs[-1][1] += ch
        else:
            runs.append([kind, ch])
    return [(k, t) for k, t in runs if t]

def _draw_card_line(draw, x_left, x_right, y, text, font, fill, is_rtl):
    text = _strip_emojis_for_card(str(text))
    if not text:
        return
    size = getattr(font, "size", 36)
    bold = font is not None and getattr(font, "_card_bold", False)
    parts = []
    for kind, run in _card_runs(text):
        f = _load_card_font(size, bold=bold, latin=(kind == "lat"))
        if kind == "ar" and _has_raqm():
            w = draw.textlength(run, font=f, direction="rtl", language="ar")
        elif kind == "ar":
            w = draw.textlength(_shape_text_for_pillow(run), font=f)
        else:
            w = draw.textlength(run, font=f)
        parts.append((kind, run, f, w))
    total = sum(w for *_x, w in parts)
    if is_rtl:
        x = x_right
        for kind, run, f, w in parts:
            x -= w
            if kind == "ar" and _has_raqm():
                draw.text((x + w, y), run, fill=fill, font=f, anchor="ra",
                          direction="rtl", language="ar")
            elif kind == "ar":
                draw.text((x, y), _shape_text_for_pillow(run), fill=fill, font=f)
            else:
                draw.text((x, y), run, fill=fill, font=f)
    else:
        x = x_left
        for kind, run, f, w in parts:
            if kind == "ar" and _has_raqm():
                draw.text((x + w, y), run, fill=fill, font=f, anchor="ra",
                          direction="rtl", language="ar")
            elif kind == "ar":
                draw.text((x, y), _shape_text_for_pillow(run), fill=fill, font=f)
            else:
                draw.text((x, y), run, fill=fill, font=f)
            x += w

def _wrap_card_text(draw, text, font, max_width, max_lines):
    text = _strip_emojis_for_card(str(text or "")).replace("\n", " ")
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if _card_text_width(draw, trial, font) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if lines and len(words) > len(" ".join(lines).split()):
        lines[-1] = lines[-1].rstrip(" .") + "…"
    return lines

@st.cache_data(ttl=3600, show_spinner=False)
def build_exportable_plant_card(
    best_sp_raw: str,
    best_prob,
    lang: str,
    model_key: str,
    chemicals: tuple,
    plant_img_bytes: bytes = None,
    ref_img_url: str = ""
):
    is_rtl = (lang == "ar")
    best_sp = display_sci_name(best_sp_raw)
    info = get_fiche_info(best_sp_raw)

    ar_name = clean_val(info.get("common_name_ar"), "")
    fr_name = clean_val(info.get("common_name_fr"), "")
    en_name = (clean_val(info.get("common_name_en"), "")
               or clean_val(info.get("Common Name"), "")
               or clean_val(info.get("common_name"), ""))
    if lang == "ar" and ar_name:
        common_txt = ar_name
    elif lang == "fr" and fr_name:
        common_txt = fr_name
    else:
        common_raw = en_name or fr_name or ar_name or "—"
        common_txt = translate_botanical_text(common_raw, lang) if common_raw != "—" else "—"

    v_s = clean_val(info.get("moroccan_vernacular_name"), "")
    v_c = clean_val(info.get("covid_vernacular"), "")
    vern_txt = " | ".join(dict.fromkeys([v for v in (v_s, v_c) if v])) or "—"
    fam_txt = clean_val(info.get("Family") or info.get("family"), "—")
    med_r = clean_val(info.get("Medicinal Rating"), "—")
    edib_r = clean_val(info.get("Edibility Rating"), "—")

    default_range = "—"
    raw_range = clean_val(info.get("native_range"), "") or clean_val(info.get("Native Range"), "") or default_range
    range_txt = _truncate_text(translate_botanical_text(_clean_range_text(raw_range), lang), 1600)

    props_raw = clean_val(info.get("therapeutic_use_morocco"), "") or _clean_props_text(
        info.get("Medicinal Properties") or info.get("medicinal_uses")) or "—"
    props_txt = _dedupe_props_display(_tr_pfaf_properties(_truncate_text(props_raw, 900), lang))

    desc_native = clean_val(info.get(f"description_{lang}"), "") if lang in ("ar", "fr") else ""
    desc_en = clean_val(info.get("description"), "")
    if desc_en.lower() in ("species of plant", "species of flowering plant"):
        desc_en = ""
    desc_txt = _truncate_text(desc_native, 1500) or (translate_botanical_text(_truncate_text(desc_en, 1500), lang) if desc_en else "")

    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")
    is_toxic = sahara_toxic or covid_toxic or (hazards_raw and hazards_raw.lower() != "none known")

    _, active_regions = infer_morocco_regions(info, is_morocco_model=bool(info.get("_in_morocco_750")))
    reg_names = {
        "rif": {"ar": "الريف", "fr": "Rif", "en": "Rif"},
        "atlantic_plains": {"ar": "السهول الأطلسية", "fr": "Plaines Atlantiques", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط", "fr": "Moyen Atlas", "en": "Middle Atlas"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة", "fr": "Souss-Massa", "en": "Souss-Massa"},
        "sahara": {"ar": "الصحراء المغربية", "fr": "Sahara", "en": "Sahara"},
    }
    regions_str = " • ".join(reg_names[r][lang] for r in reg_names if r in active_regions) or "—"

    # ---- canvas: A4 ratio, high resolution ----
    W, H = 1600, 2263
    SAND = "#f7f1e1"; CARD = "#fffdf6"; DEEP = "#064e3b"; PINE = "#0b6e4f"
    EMER = "#10b981"; GOLD = "#c9a227"; INK = "#1c2b24"; MUTED = "#5b6b62"
    card = Image.new("RGB", (W, H), SAND)
    draw = ImageDraw.Draw(card)
    M = 64  # page margin

    f_brand = _load_card_font(64, bold=True)
    f_brand_sub = _load_card_font(34)
    f_sci = _load_card_font(58, bold=True)
    f_label = _load_card_font(32, bold=True)
    f_value = _load_card_font(38)
    f_sec = _load_card_font(40, bold=True)
    f_body = _load_card_font(34)
    f_small = _load_card_font(30)
    f_foot = _load_card_font(28)

    # header band with soft vertical gradient
    for yy in range(0, 300):
        t = yy / 300
        r = int(6 + (11 - 6) * t); g = int(63 + (110 - 63) * t); b = int(46 + (79 - 46) * t)
        draw.line([(0, yy), (W, yy)], fill=(r, g, b))
    draw.rectangle([0, 300, W, 312], fill=GOLD)
    _draw_card_line(draw, M, W - M, 58, "Morocco Flora AI", f_brand, "#ffffff", False)
    _draw_card_line(draw, M, W - M, 58, "العشاب", f_brand, "#fde68a", True)
    sub_model = _strip_emojis_for_card(MODELS[model_key][lang])
    _draw_card_line(draw, M, W - M, 168, sub_model, f_brand_sub, "#a7f3d0", is_rtl)
    date_str = time.strftime("%d/%m/%Y")
    _draw_card_line(draw, M, W - M, 222, date_str, f_brand_sub, "#d1fae5", is_rtl)

    # photo
    thumb = None
    if plant_img_bytes:
        try:
            thumb = Image.open(_io.BytesIO(plant_img_bytes)).convert("RGB")
        except Exception:
            thumb = None
    if thumb is None and ref_img_url:
        try:
            req = urllib.request.Request(ref_img_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                thumb = Image.open(_io.BytesIO(resp.read())).convert("RGB")
        except Exception:
            thumb = None

    y = 348
    draw.rounded_rectangle([M, y, W - M, y + 500], radius=36, fill=CARD, outline="#e3d9bd", width=3)
    photo_w, photo_h = 410, 410
    photo_x = (W - M - 44 - photo_w) if is_rtl else (M + 44)
    photo_y = y + 50
    if thumb is not None:
        fit = ImageOps.fit(thumb, (photo_w, photo_h), method=Image.Resampling.LANCZOS)
        mask = Image.new("L", (photo_w, photo_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, photo_w, photo_h], radius=28, fill=255)
        card.paste(fit, (photo_x, photo_y), mask)
        draw.rounded_rectangle([photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
                               radius=28, outline=GOLD, width=4)
    else:
        draw.rounded_rectangle([photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
                               radius=28, fill="#e8f5ee", outline=EMER, width=3)
        _draw_card_line(draw, photo_x, photo_x + photo_w, photo_y + 200,
                        "Morocco Flora AI", f_sec, PINE, False)

    info_left = M + 44 if is_rtl else M + 44 + photo_w + 48
    info_right = W - M - 44 - photo_w - 48 if is_rtl else W - M - 44
    iy = y + 54
    for line in _wrap_card_text(draw, best_sp, f_sci, info_right - info_left, 2):
        _draw_card_line(draw, info_left, info_right, iy, line, f_sci, DEEP, is_rtl)
        iy += 74
    iy += 14
    rows = [
        (_strip_emojis_for_card(TEXT[lang]["common"]), common_txt),
        (_strip_emojis_for_card(TEXT[lang]["vernacular"]), vern_txt),
        (_strip_emojis_for_card(TEXT[lang]["family"]), fam_txt),
    ]
    for label, value in rows:
        _draw_card_line(draw, info_left, info_right, iy, label, f_label, GOLD, is_rtl)
        iy += 46
        for line in _wrap_card_text(draw, value, f_value, info_right - info_left, 2):
            _draw_card_line(draw, info_left, info_right, iy, line, f_value, INK, is_rtl)
            iy += 50
        iy += 6
    if best_prob is not None:
        conf = f"Top-1 : {_fmt_pct(best_prob*100, lang)}"
        _draw_card_line(draw, info_left, info_right, iy, conf, f_value, PINE, is_rtl)

    y += 500 + 26
    # ratings with dots
    draw.rounded_rectangle([M, y, W - M, y + 186], radius=36, fill=CARD, outline="#e3d9bd", width=3)
    def _rating(col_x_left, col_x_right, label, raw):
        _draw_card_line(draw, col_x_left, col_x_right, y + 34, label, f_label, MUTED, is_rtl)
        try:
            val = float(raw)
        except Exception:
            val = None
        dots_y = y + 118
        for i in range(5):
            if is_rtl:
                cx = col_x_right - 30 - i * 74
            else:
                cx = col_x_left + 30 + i * 74
            filled = val is not None and i < round(val)
            draw.ellipse([cx - 26, dots_y - 26, cx + 26, dots_y + 26],
                         fill=EMER if filled else "#e5e0cd",
                         outline=PINE if filled else "#cfc7a8", width=3)
        val_txt = f"{raw} / 5" if raw != "—" else "—"
        vx_left = col_x_left + 400 if not is_rtl else col_x_left
        vx_right = col_x_right if not is_rtl else col_x_right - 400
        _draw_card_line(draw, vx_left, vx_right, y + 92, val_txt, f_value, DEEP, is_rtl)
    half = (W - 2 * M) // 2
    _rating(M + 44, M + half - 24, _strip_emojis_for_card(TEXT[lang]["med_rating"]), med_r)
    _rating(M + half + 24, W - M - 44, _strip_emojis_for_card(TEXT[lang]["edib_rating"]), edib_r)
    draw.line([(W // 2, y + 36), (W // 2, y + 174)], fill="#e3d9bd", width=3)

    y += 186 + 26
    # toxicity / safety banner
    if is_toxic:
        draw.rounded_rectangle([M, y, W - M, y + 104], radius=30, fill="#7f1d1d", outline="#f87171", width=3)
        banner = _strip_emojis_for_card(TEXT[lang]["toxic_banner"])
        banner_fill = "#fef2f2"
    elif best_prob is not None and best_prob < 0.50:
        draw.rounded_rectangle([M, y, W - M, y + 104], radius=30, fill="#fff7e6", outline="#d97706", width=3)
        banner = _strip_emojis_for_card(TEXT[lang]["uncertain_safe_banner"])
        banner_fill = "#92400e"
    else:
        draw.rounded_rectangle([M, y, W - M, y + 104], radius=30, fill="#e8f5ee", outline=EMER, width=3)
        banner = _strip_emojis_for_card(TEXT[lang]["safe_banner"])
        banner_fill = DEEP
    banner_lines = _wrap_card_text(draw, banner, f_body, W - 2 * M - 88, 2)
    by = y + (104 - len(banner_lines) * 48) // 2
    for line in banner_lines:
        _draw_card_line(draw, M + 44, W - M - 44, by, line, f_body, banner_fill, is_rtl)
        by += 48

    y += 104 + 26
    def _section(y0, title, body_text, max_lines, title_color=PINE):
        lines = _wrap_card_text(draw, body_text, f_body, W - 2 * M - 88, max_lines) or ["—"]
        height = 92 + len(lines) * 48 + 26
        draw.rounded_rectangle([M, y0, W - M, y0 + height], radius=36,
                               fill=CARD, outline="#e3d9bd", width=3)
        bar_x = W - M - 44 if is_rtl else M + 44
        draw.rounded_rectangle([bar_x - 6, y0 + 34, bar_x + 6, y0 + 84], radius=6, fill=GOLD)
        tx_left = M + 44 if is_rtl else M + 72
        tx_right = W - M - 72 if is_rtl else W - M - 44
        _draw_card_line(draw, tx_left, tx_right, y0 + 30,
                        _strip_emojis_for_card(title), f_sec, title_color, is_rtl)
        ly = y0 + 104
        for line in lines:
            _draw_card_line(draw, M + 44, W - M - 44, ly, line, f_body, INK, is_rtl)
            ly += 48
        return y0 + height + 18

    if desc_txt:
        y = _section(y, {"ar": "الوصف", "fr": "Description", "en": "Description"}[lang], desc_txt, 2)
    y = _section(y, TEXT[lang]["map_title"],
                 f"{_strip_emojis_for_card(TEXT[lang]['map_regions_lbl'])} {regions_str} — {range_txt}", 2)
    y = _section(y, TEXT[lang]["properties"], props_txt, 2)
    chem_str = "  •  ".join(chemicals[:6]) if chemicals else "—"
    y = _section(y, TEXT[lang]["chemicals"], chem_str, 1, title_color="#0369a1")

    # footer
    foot_y = H - 176
    draw.line([(M, foot_y), (W - M, foot_y)], fill=GOLD, width=3)
    disc_lines = _wrap_card_text(draw, TEXT[lang]["footer_disclaimer"], f_foot, W - 2 * M - 40, 2)
    fy = foot_y + 26
    for line in disc_lines:
        _draw_card_line(draw, M + 20, W - M - 20, fy, line, f_foot, MUTED, is_rtl)
        fy += 40
    _draw_card_line(draw, M + 20, W - M - 20, H - 64,
                    "Morocco Flora AI • العشاب", f_small, PINE, is_rtl)

    png_buf = _io.BytesIO()
    card.save(png_buf, format="PNG")
    pdf_buf = _io.BytesIO()
    card.save(pdf_buf, format="PDF", resolution=200.0)
    return png_buf.getvalue(), pdf_buf.getvalue()


def save_correction_to_github(wrong: str, correct: str, img_bytes: bytes):
    token = st.secrets.get("GITHUB_TOKEN", "")
    repo = st.secrets.get("GITHUB_REPO", "")
    if not token or not repo:
        return
    img = Image.open(_io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
    buf = _io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    fname = f"training_corrections/{int(time.time())}.jpg"
    model_tag = "Morocco 750" if selected_model_key == "morocco_750" else "Global 4001"
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/contents/{fname}",
        data=json.dumps({
            "message": f"correction ({model_tag}): {wrong} -> {correct}",
            "content": b64
        }).encode(),
        method="PUT",
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json"
        }
    )
    try:
        with urllib.request.urlopen(req) as r:
            img_url = json.loads(r.read())["content"]["html_url"]
    except Exception:
        img_url = None

    body = (
        f"**Model ({model_tag}) Prediction:** {wrong}\n\n"
        f"**User Correct Label:** {correct}\n\n"
        + (f"[📷 Plant Image]({img_url})\n\n" if img_url else "")
    )
    req2 = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/issues",
        data=json.dumps({
            "title": f"{model_tag} Correction: {wrong} -> {correct}",
            "body": body,
            "labels": ["correction"]
        }).encode(),
        method="POST",
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json"
        }
    )
    with urllib.request.urlopen(req2) as r:
        return json.loads(r.read())["html_url"]


_ETHNO_VALUE_TR = {
    "leaves": {"ar": "الأوراق", "fr": "feuilles", "en": "leaves"},
    "leaf": {"ar": "الأوراق", "fr": "feuilles", "en": "leaves"},
    "fumigation": {"ar": "التبخير", "fr": "fumigation", "en": "fumigation"},
    "medicinal": {"ar": "طبي", "fr": "médicinal", "en": "medicinal"},
    "edibility": {"ar": "قابلية الأكل", "fr": "comestibilité", "en": "edibility"},
    "least concern": {"ar": "أقل قلقاً", "fr": "préoccupation mineure", "en": "least concern"},
    "vulnerable": {"ar": "معرض للخطر", "fr": "vulnérable", "en": "vulnerable"},
    "endangered": {"ar": "مهدد بالانقراض", "fr": "en danger", "en": "endangered"},
    "near threatened": {"ar": "قريب من التهديد", "fr": "quasi menacé", "en": "near threatened"},
    "data deficient": {"ar": "بيانات غير كافية", "fr": "données insuffisantes", "en": "data deficient"},
    "decoction": {"ar": "المغلي", "fr": "décoction", "en": "decoction"},
    "infusion": {"ar": "النقيع", "fr": "infusion", "en": "infusion"},
    "powder": {"ar": "المسحوق", "fr": "poudre", "en": "powder"},
    "roots": {"ar": "الجذور", "fr": "racines", "en": "roots"},
    "root": {"ar": "الجذور", "fr": "racines", "en": "roots"},
    "flowers": {"ar": "الأزهار", "fr": "fleurs", "en": "flowers"},
    "fruits": {"ar": "الثمار", "fr": "fruits", "en": "fruits"},
    "seeds": {"ar": "البذور", "fr": "graines", "en": "seeds"},
    "bark": {"ar": "اللحاء", "fr": "écorce", "en": "bark"},
    "whole plant": {"ar": "النبتة كاملة", "fr": "plante entière", "en": "whole plant"},
    "aerial parts": {"ar": "الأجزاء الهوائية", "fr": "parties aériennes", "en": "aerial parts"},
    "aerial part": {"ar": "الأجزاء الهوائية", "fr": "parties aériennes", "en": "aerial part"},
    "dried bark": {"ar": "اللحاء المجفف", "fr": "écorce séchée", "en": "dried bark"},
    "rhizome": {"ar": "الجذمور", "fr": "rhizome", "en": "rhizome"},
    "garlic": {"ar": "الثوم", "fr": "ail", "en": "garlic"},
    "raw": {"ar": "نيئ", "fr": "cru", "en": "raw"},
    "fruit": {"ar": "الثمار", "fr": "fruits", "en": "fruits"},
    "flower": {"ar": "الأزهار", "fr": "fleurs", "en": "flowers"},
    "seed": {"ar": "البذور", "fr": "graines", "en": "seeds"},
    "stem": {"ar": "الساق", "fr": "tige", "en": "stem"},
    "stems": {"ar": "السيقان", "fr": "tiges", "en": "stems"},
    "bulb": {"ar": "البصلة", "fr": "bulbe", "en": "bulb"},
    "resin": {"ar": "الراتنج", "fr": "résine", "en": "resin"},
    "oil": {"ar": "الزيت", "fr": "huile", "en": "oil"},
    "juice": {"ar": "العصير", "fr": "jus", "en": "juice"},
    "cooked": {"ar": "مطبوخ", "fr": "cuit", "en": "cooked"},
    "fresh": {"ar": "طازج", "fr": "frais", "en": "fresh"},
    "dried": {"ar": "مجفف", "fr": "séché", "en": "dried"},
    "cataplasm": {"ar": "كمادة", "fr": "cataplasme", "en": "cataplasm"},
    "poultice": {"ar": "كمادة", "fr": "cataplasme", "en": "poultice"},
    "maceration": {"ar": "النقع", "fr": "macération", "en": "maceration"},
    "inhalation": {"ar": "الاستنشاق", "fr": "inhalation", "en": "inhalation"},
    "gargle": {"ar": "الغرغرة", "fr": "gargarisme", "en": "gargle"},
    "external use": {"ar": "استعمال خارجي", "fr": "usage externe", "en": "external use"},
    "internal use": {"ar": "استعمال داخلي", "fr": "usage interne", "en": "internal use"},
}
_ETHNO_LABELS = {
    "ar": ("الجزء المستعمل", "طريقة الاستعمال", "التحضير", "الاستعمال العلاجي", "عدد الاستشهادات"),
    "fr": ("Partie utilisée", "Mode d'utilisation", "Préparation", "Usage thérapeutique", "Nombre de citations"),
    "en": ("Part used", "Mode of use", "Preparation", "Therapeutic use", "Number of citations"),
}
_TOXIC_MSGS = {
    "ar": ("• دراسة الصحراء المغربية: مصنفة كنبتة سامة في الاستعمال التقليدي المحلي.",
           "• الدراسة الوطنية المغربية: ورد تحذير من سميتها."),
    "fr": ("• Étude du Sahara marocain : classée toxique dans l'usage traditionnel local.",
           "• Étude nationale marocaine : un avertissement de toxicité a été rapporté."),
    "en": ("• Moroccan Sahara study: classified as toxic in local traditional use.",
           "• Moroccan national study: a toxicity warning was reported."),
}

def _tr_ethno_value(val):
    """Translate common ethnobotany/conservation values; keep unknowns as-is."""
    txt = clean_val(val, "")
    if not txt:
        return txt
    parts = re.split(r"([,;/|])", txt)
    out = []
    for part in parts:
        key = part.strip().lower()
        if key in _ETHNO_VALUE_TR:
            lead = " " if part[:1].isspace() else ""
            trail = " " if part[-1:].isspace() else ""
            out.append(lead + _ETHNO_VALUE_TR[key].get(LANG, part.strip()) + trail)
        else:
            out.append(part)
    return "".join(out).strip()


_PFAF_PROP_TR = {
    "antidiarrhoeal": {"ar": "مضاد للإسهال", "fr": "antidiarrhéique"},
    "antidiarrheal": {"ar": "مضاد للإسهال", "fr": "antidiarrhéique"},
    "dysentery": {"ar": "الزحار", "fr": "dysenterie"},
    "astringent": {"ar": "قابض", "fr": "astringent"},
    "antibacterial": {"ar": "مضاد للبكتيريا", "fr": "antibactérien"},
    "cancer": {"ar": "السرطان", "fr": "cancer"},
    "anodyne": {"ar": "مسكن للألم", "fr": "anodyn"},
    "febrifuge": {"ar": "خافض للحرارة", "fr": "fébrifuge"},
    "demulcent": {"ar": "ملطف", "fr": "émollient"},
    "nutritive": {"ar": "مغذٍّ", "fr": "nutritif"},
    "diuretic": {"ar": "مدر للبول", "fr": "diurétique"},
    "ophthalmic": {"ar": "للعين", "fr": "ophtalmique"},
    "antidote": {"ar": "ترياق", "fr": "antidote"},
    "vitamin c": {"ar": "فيتامين ج", "fr": "vitamine C"},
    "antiinflammatory": {"ar": "مضاد للالتهاب", "fr": "anti-inflammatoire"},
    "anti-inflammatory": {"ar": "مضاد للالتهاب", "fr": "anti-inflammatoire"},
    "antiseptic": {"ar": "مطهر", "fr": "antiseptique"},
    "antitumor": {"ar": "مضاد للأورام", "fr": "antitumoral"},
    "aromatic": {"ar": "عطري", "fr": "aromatique"},
    "cytostatic": {"ar": "مثبط لنمو الخلايا", "fr": "cytostatique"},
    "digestive": {"ar": "هاضم", "fr": "digestif"},
    "disinfectant": {"ar": "معقم", "fr": "désinfectant"},
    "eczema": {"ar": "الإكزيما", "fr": "eczéma"},
    "expectorant": {"ar": "طارد للبلغم", "fr": "expectorant"},
    "kidney": {"ar": "الكلى", "fr": "reins"},
    "laxative": {"ar": "ملين", "fr": "laxatif"},
    "skin": {"ar": "الجلد", "fr": "peau"},
    "stimulant": {"ar": "منشط", "fr": "stimulant"},
    "urinary": {"ar": "المسالك البولية", "fr": "urinaire"},
    "vermifuge": {"ar": "طارد للديدان", "fr": "vermifuge"},
    "stomachic": {"ar": "مقوٍّ للمعدة", "fr": "stomachique"},
    "anthelmintic": {"ar": "مضاد للديدان", "fr": "anthelminthique"},
    "antibilious": {"ar": "مضاد للصفراء", "fr": "antibilieux"},
    "bitter": {"ar": "مر", "fr": "amer"},
    "cholagogue": {"ar": "مدر للصفراء", "fr": "cholagogue"},
    "emmenagogue": {"ar": "مدر للطمث", "fr": "emménagogue"},
    "refrigerant": {"ar": "مبرد", "fr": "réfrigérant"},
    "tonic": {"ar": "مقوٍّ", "fr": "tonique"},
    "antispasmodic": {"ar": "مضاد للتشنج", "fr": "antispasmodique"},
    "carminative": {"ar": "طارد للغازات", "fr": "carminatif"},
    "hypnotic": {"ar": "منوم", "fr": "hypnotique"},
    "nervine": {"ar": "مهدئ للأعصاب", "fr": "nervin"},
    "sedative": {"ar": "مهدئ", "fr": "sédatif"},
    "cardiotonic": {"ar": "مقوٍّ للقلب", "fr": "cardiotonique"},
    "hypotensive": {"ar": "خافض لضغط الدم", "fr": "hypotenseur"},
    "alterative": {"ar": "منقٍّ", "fr": "altératif"},
    "anaesthetic": {"ar": "مخدر", "fr": "anesthésique"},
    "anesthetic": {"ar": "مخدر", "fr": "anesthésique"},
    "antiarthritic": {"ar": "مضاد لالتهاب المفاصل", "fr": "antiarthritique"},
    "deobstruent": {"ar": "مزيل للانسداد", "fr": "désobstruant"},
    "diaphoretic": {"ar": "معرق", "fr": "diaphorétique"},
    "antirheumatic": {"ar": "مضاد للروماتيزم", "fr": "antirhumatismal"},
    "antiscorbutic": {"ar": "مضاد للإسقربوط", "fr": "antiscorbutique"},
    "appetizer": {"ar": "فاتح للشهية", "fr": "apéritif"},
    "aphrodisiac": {"ar": "منشط جنسي", "fr": "aphrodisiaque"},
    "tb": {"ar": "السل", "fr": "tuberculose"},
    "antihaemorrhoidal": {"ar": "مضاد للبواسير", "fr": "antihémorroïdaire"},
    "antihemorrhoidal": {"ar": "مضاد للبواسير", "fr": "antihémorroïdaire"},
    "irritant": {"ar": "مهيج", "fr": "irritant"},
    "rubefacient": {"ar": "محمر للجلد", "fr": "rubéfiant"},
    "sialagogue": {"ar": "مدر للعاب", "fr": "sialagogue"},
    "antitussive": {"ar": "مضاد للسعال", "fr": "antitussif"},
    "antifungal": {"ar": "مضاد للفطريات", "fr": "antifongique"},
    "antiviral": {"ar": "مضاد للفيروسات", "fr": "antiviral"},
    "hypoglycaemic": {"ar": "خافض لسكر الدم", "fr": "hypoglycémiant"},
    "hypoglycemic": {"ar": "خافض لسكر الدم", "fr": "hypoglycémiant"},
    "vasodilator": {"ar": "موسع للأوعية", "fr": "vasodilatateur"},
    "analgesic": {"ar": "مسكن", "fr": "analgésique"},
    "antiasthmatic": {"ar": "مضاد للربو", "fr": "antiasthmatique"},
    "cathartic": {"ar": "مسهل قوي", "fr": "cathartique"},
    "emetic": {"ar": "مقيئ", "fr": "émétique"},
    "emollient": {"ar": "ملين للجلد", "fr": "émollient"},
    "hepatic": {"ar": "للكبد", "fr": "hépatique"},
    "styptic": {"ar": "قاطع للنزيف", "fr": "styptique"},
    "salve": {"ar": "مرهم", "fr": "pommade"},
    "vulnerary": {"ar": "ملئم للجروح", "fr": "vulnéraire"},
    "mouthwash": {"ar": "غسول للفم", "fr": "bain de bouche"},
    "antipyretic": {"ar": "خافض للحرارة", "fr": "antipyrétique"},
    "antacid": {"ar": "مضاد للحموضة", "fr": "antiacide"},
    "antioxidant": {"ar": "مضاد للأكسدة", "fr": "antioxydant"},
    "purgative": {"ar": "مسهل", "fr": "purgatif"},
    "poultice": {"ar": "كمادة", "fr": "cataplasme"},
    "parasiticide": {"ar": "مبيد للطفيليات", "fr": "parasiticide"},
    "resolvent": {"ar": "محلل", "fr": "résolutif"},
    "miscellany": {"ar": "استعمالات متنوعة", "fr": "usages divers"},
    "stings": {"ar": "اللسعات", "fr": "piqûres"},
    "vd": {"ar": "الأمراض التناسلية", "fr": "maladies vénériennes"},
    "anticonvulsant": {"ar": "مضاد للتشنجات", "fr": "anticonvulsivant"},
    "galactogogue": {"ar": "مدر للحليب", "fr": "galactogogue"},
    "haemostatic": {"ar": "مرقئ", "fr": "hémostatique"},
    "hemostatic": {"ar": "مرقئ", "fr": "hémostatique"},
    "pectoral": {"ar": "للصدر", "fr": "pectoral"},
    "antimalarial": {"ar": "مضاد للملاريا", "fr": "antipaludique"},
    "malaria": {"ar": "الملاريا", "fr": "paludisme"},
    "diabetes": {"ar": "السكري", "fr": "diabète"},
    "hypertension": {"ar": "ارتفاع ضغط الدم", "fr": "hypertension"},
    "constipation": {"ar": "الإمساك", "fr": "constipation"},
    "diarrhoea": {"ar": "الإسهال", "fr": "diarrhée"},
    "diarrhea": {"ar": "الإسهال", "fr": "diarrhée"},
    "cough": {"ar": "السعال", "fr": "toux"},
    "fever": {"ar": "الحمى", "fr": "fièvre"},
    "wounds": {"ar": "الجروح", "fr": "plaies"},
    "burns": {"ar": "الحروق", "fr": "brûlures"},
    "ulcer": {"ar": "القرحة", "fr": "ulcère"},
    "asthma": {"ar": "الربو", "fr": "asthme"},
    "bronchitis": {"ar": "التهاب الشعب الهوائية", "fr": "bronchite"},
    "rheumatism": {"ar": "الروماتيزم", "fr": "rhumatisme"},
    "arthritis": {"ar": "التهاب المفاصل", "fr": "arthrite"},
    "insomnia": {"ar": "الأرق", "fr": "insomnie"},
    "headache": {"ar": "الصداع", "fr": "maux de tête"},
    "toothache": {"ar": "ألم الأسنان", "fr": "mal de dents"},
    "sore throat": {"ar": "التهاب الحلق", "fr": "mal de gorge"},
    "aromatherapy": {"ar": "العلاج بالروائح", "fr": "aromathérapie"},
    "cardiac": {"ar": "للقلب", "fr": "cardiaque"},
    "antiseptic": {"ar": "مطهر", "fr": "antiseptique"},
    "appetizer": {"ar": "فاتح للشهية", "fr": "apéritif"},
    "cholagogue": {"ar": "مدر للصفراء", "fr": "cholagogue"},
    "diaphoretic": {"ar": "معرق", "fr": "diaphorétique"},
    "emmenagogue": {"ar": "مدر للطمث", "fr": "emménagogue"},
    "nervine": {"ar": "مهدئ للأعصاب", "fr": "nervin"},
    "ophthalmic": {"ar": "للعين", "fr": "ophtalmique"},
    "stimulant": {"ar": "منشط", "fr": "stimulant"},
    "stomachic": {"ar": "مقوٍّ للمعدة", "fr": "stomachique"},
    "tonic": {"ar": "مقوٍّ", "fr": "tonique"},
    "carminative": {"ar": "طارد للغازات", "fr": "carminatif"},
    "antispasmodic": {"ar": "مضاد للتشنج", "fr": "antispasmodique"},
}

def _tr_pfaf_properties(text, lang):
    """Translate PFAF medicinal-property tokens via mapping first (Google
    Translate failures left them English in the Arabic fiche); unknown
    tokens go through translate_botanical_text, known ones never depend
    on the network."""
    raw = str(text or "").strip()
    if not raw or raw == "—" or lang == "en":
        return raw
    tokens = [t.strip(" .-") for t in re.split(r"[,;،•·|]+", raw) if t.strip(" .-")]
    if not tokens:
        return raw
    out, unknown_idx = [], []
    for i, tok in enumerate(tokens):
        m = _PFAF_PROP_TR.get(tok.lower()) or _ETHNO_VALUE_TR.get(tok.lower())
        if m and m.get(lang):
            out.append(m[lang])
        else:
            out.append(tok)
            unknown_idx.append(i)
    if unknown_idx:
        joined = "; ".join(tokens[i] for i in unknown_idx)
        translated = translate_botanical_text(joined, lang)
        if translated and translated != joined:
            parts = [t.strip() for t in re.split(r"[;؛]+", translated) if t.strip()]
            if len(parts) == len(unknown_idx):
                for i, part in zip(unknown_idx, parts):
                    out[i] = part
    sep = "، " if lang == "ar" else ", "
    return sep.join(out)

def _fmt_count(val):
    txt = clean_val(val, "")
    try:
        return str(int(float(txt)))
    except (TypeError, ValueError):
        return txt

def render_full_botanical_profile(
    best_sp_raw: str,
    best_prob: float,
    page_dir: str,
    chemicals: list,
    plant_img_bytes: bytes = None,
    ref_img_url: str = "",
    key_prefix: str = "photo",
    identification_uncertain: bool = False
):
    best_sp = display_sci_name(best_sp_raw)
    info = get_fiche_info(best_sp_raw)

    sahara_doc = is_truthy(info.get("documented_in_morocco_sahara", False)) or (
        is_truthy(info.get("found_in_morocco", False)) and clean_val(info.get("therapeutic_use_morocco"), "") != ""
    )
    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_doc = is_truthy(info.get("documented_in_morocco_national_covid", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")

    toxic_msgs = []
    if sahara_toxic:
        toxic_msgs.append(_TOXIC_MSGS.get(LANG, _TOXIC_MSGS["en"])[0])
    if covid_toxic:
        toxic_msgs.append(_TOXIC_MSGS.get(LANG, _TOXIC_MSGS["en"])[1])
    if hazards_raw and hazards_raw.lower() != "none known":
        hazards_tr = _truncate_text(translate_botanical_text(hazards_raw, LANG), 1400)
        toxic_msgs.append(f"• PFAF: {hazards_tr}")

    if toxic_msgs:
        joined_tox = "<br>".join(html.escape(m) for m in toxic_msgs)
        st.markdown(
            f'<div class="toxic-alert-box" dir="{page_dir}">'
            f'<div style="font-weight:800;font-size:1.02rem;margin-bottom:6px;">{tr("toxic_banner")}</div>'
            f'<div style="font-size:0.93rem;line-height:1.65;">{joined_tox}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif identification_uncertain:
        # No green reassurance while identity is uncertain: absence of a
        # toxicity alert for a possibly-wrong species must not read as safe.
        st.markdown(f'<div class="ood-alert-box" dir="{page_dir}">{tr("uncertain_safe_banner")}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="safe-alert-box" dir="{page_dir}">{tr("safe_banner")}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🌿</span>{html.escape(tr("plant_id"))}</div>',
        unsafe_allow_html=True,
    )

    # Show the Moroccan vernacular name whenever the data has one;
    # the study flags only add their source label (2026-12-14 fix:
    # previously most sourced Darija names were hidden on this page).
    vernacular_parts = []
    v_s = clean_val(info.get("moroccan_vernacular_name"), "")
    if v_s:
        vernacular_parts.append(f"{v_s} ({tr('src_sahara')})" if sahara_doc else v_s)
    v_c = clean_val(info.get("covid_vernacular"), "")
    if v_c and v_c not in v_s:
        vernacular_parts.append(f"{v_c} ({tr('src_national')})" if covid_doc else v_c)
    vernacular_str = " | ".join(vernacular_parts) if vernacular_parts else (
        clean_val(info.get("common_name_ar"), "")
        or clean_val(info.get("common_name_fr"), "")
        or clean_val(info.get("common_name_en"), "")
        or "—")

    ar_name = clean_val(info.get("common_name_ar"), "")
    fr_name = clean_val(info.get("common_name_fr"), "")
    en_name = (
        clean_val(info.get("common_name_en"), "")
        or clean_val(info.get("Common Name"), "")
        or clean_val(info.get("common_name"), "")
    )
    if LANG == "ar" and ar_name:
        common_tr = ar_name
    elif LANG == "fr" and fr_name:
        common_tr = fr_name
    elif LANG == "en" and en_name:
        common_tr = en_name
    else:
        # Fallback chain keeps a local name visible in fr/en instead of
        # disappearing when that language's name is absent.
        common_tr = fr_name or en_name or ar_name or "—"
    fam_val = clean_val(info.get("Family") or info.get("family"))

    id_c1, id_c2 = st.columns(2, gap="medium")
    with id_c1:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("scientific")}</div>'
            f'<div class="plant-info-value"><i dir="ltr">{html.escape(best_sp)}</i></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("vernacular")}</div>'
            f'<div class="plant-info-value">{html.escape(vernacular_str)}</div></div>',
            unsafe_allow_html=True,
        )
    with id_c2:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("common")}</div>'
            f'<div class="plant-info-value">{html.escape(common_tr)}</div></div>',
            unsafe_allow_html=True,
        )
        if best_prob is not None:
            _conf_pct = max(0.0, min(100.0, best_prob * 100.0))
            _conf_color = "#10b981" if _conf_pct >= 70 else ("#e7c98a" if _conf_pct >= 40 else "#f59e0b")
            st.markdown(
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-title">{tr("confidence")}</div>'
                f'<div class="plant-info-value"><span dir="ltr" style="color:{_conf_color};font-weight:800;font-size:1.25rem;">{_fmt_pct(_conf_pct, LANG)}</span></div>'
                f'<div class="confidence-track"><div class="confidence-fill" style="width:{_conf_pct:.1f}%;background:linear-gradient(90deg,#0b6e4f,{_conf_color});"></div></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-title">{tr("family")}</div>'
                f'<div class="plant-info-value" dir="ltr">{html.escape(fam_val)}</div></div>',
                unsafe_allow_html=True,
            )

    render_morocco_distribution_map(info, LANG, page_dir)

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark"></span>{html.escape(tr("morocco_sec"))}</div>',
        unsafe_allow_html=True,
    )
    if sahara_doc or covid_doc:
        m_cols = st.columns(2 if (sahara_doc and covid_doc) else 1, gap="medium")
        col_i = 0
        if sahara_doc:
            _lbl = _ETHNO_LABELS.get(LANG, _ETHNO_LABELS["en"])
            s_txt = (
                f"{_lbl[0]} : {_tr_ethno_value(info.get('part_used_morocco'))}\n"
                f"{_lbl[2]} : {_tr_ethno_value(info.get('preparation_morocco'))}\n"
                f"{_lbl[3]} : {_tr_ethno_value(info.get('therapeutic_use_morocco'))}"
            )
            with m_cols[col_i]:
                st.markdown(
                    f'<div dir="{page_dir}" class="plant-info-card">'
                    f'<div class="plant-info-title">{tr("sahara_lbl")}</div>'
                    f'<div class="plant-info-value">{html.escape(s_txt)}</div></div>',
                    unsafe_allow_html=True,
                )
            col_i += 1
        if covid_doc:
            _lbl = _ETHNO_LABELS.get(LANG, _ETHNO_LABELS["en"])
            c_txt = (
                f"{_lbl[0]} : {_tr_ethno_value(info.get('covid_part'))}\n"
                f"{_lbl[1]} : {_tr_ethno_value(info.get('covid_use_mode'))}\n"
                f"{_lbl[4]} : {_fmt_count(info.get('covid_ntc'))}"
            )
            with m_cols[col_i]:
                st.markdown(
                    f'<div dir="{page_dir}" class="plant-info-card">'
                    f'<div class="plant-info-title">{tr("covid_lbl")}</div>'
                    f'<div class="plant-info-value">{html.escape(c_txt)}</div></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-value">{html.escape(tr("not_morocco"))}</div></div>',
            unsafe_allow_html=True,
        )

    med_r = clean_val(info.get("Medicinal Rating"))
    edib_r = clean_val(info.get("Edibility Rating"))
    default_range = "—"
    raw_range = clean_val(info.get("native_range"), "") or clean_val(info.get("Native Range"), "") or default_range
    range_val = _truncate_text(translate_botanical_text(_clean_range_text(raw_range), LANG), 1600)
    props_val = _dedupe_props_display(_tr_pfaf_properties(_clean_props_text(info.get("Medicinal Properties") or info.get("medicinal_uses")) or "—", LANG))
    # Hide the whole PFAF block when every field is empty (Acacia
    # saligna showed a card full of '—'); family stays in identity.
    _pfaf_empty = (med_r == "—" and edib_r == "—" and range_val in ("", "—")
                   and props_val in ("", "—"))
    if not _pfaf_empty:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-section-heading">'
            f'<span class="section-mark">📋</span>{html.escape(tr("plant_info"))}</div>',
            unsafe_allow_html=True,
        )
    p_c1, p_c2 = st.columns(2, gap="medium") if not _pfaf_empty else (None, None)
    if not _pfaf_empty:
     with p_c1:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("family")}</div>'
            f'<div class="plant-info-value" dir="ltr">{html.escape(fam_val)}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("range")}</div>'
            f'<div class="plant-info-value">{html.escape(range_val)}</div></div>',
            unsafe_allow_html=True,
        )
    if not _pfaf_empty:
     with p_c2:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("med_rating")} &bull; {tr("edib_rating")}</div>'
            f'<div class="plant-info-value" dir="ltr">{html.escape(_tr_ethno_value("Medicinal"))} : {html.escape(med_r)} / 5  |  {html.escape(_tr_ethno_value("Edibility"))} : {html.escape(edib_r)} / 5</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("properties")}</div>'
            f'<div class="plant-info-value">{html.escape(_truncate_text(props_val, 3400))}</div></div>',
            unsafe_allow_html=True,
        )

    # Enriched species_info columns (description / conservation / Wikipedia).
    # Prefer a description already written in the UI language; otherwise fall
    # back to the English one and translate it like the other profile texts.
    _desc_labels = {
        "ar": ("📖 الوصف", "🦁 حالة الحفظ (IUCN)", "المصدر: ويكيبيديا"),
        "fr": ("📖 Description", "🦁 Statut de conservation (UICN)", "Source : Wikipédia"),
        "en": ("📖 Description", "🦁 Conservation status (IUCN)", "Source: Wikipedia"),
    }
    _desc_title, _cons_title, _wiki_label = _desc_labels.get(LANG, _desc_labels["en"])
    _desc_native = clean_val(info.get(f"description_{LANG}"), "") if LANG in ("ar", "fr") else ""
    _desc_en = clean_val(info.get("description"), "")
    # Placeholder descriptions carry no information; never show them as a
    # real description card (201 of the Moroccan 750 rows still have one).
    if _desc_en.lower() in ("species of plant", "species of flowering plant"):
        _desc_en = ""
    if _desc_native:
        desc_val = _desc_native
    elif _desc_en:
        desc_val = translate_botanical_text(_truncate_text(_desc_en, 2800), LANG)
    else:
        desc_val = clean_val(info.get("description_ar"), "") or clean_val(
            info.get("description_fr"), ""
        )
    cons_val = _tr_ethno_value(info.get("conservation_status"))
    wiki_url = (
        clean_val(info.get(f"wikipedia_url_{LANG}"), "") if LANG in ("ar", "fr") else ""
    ) or clean_val(info.get("wikipedia_url"), "")
    if wiki_url.startswith("http://") and "wikipedia.org" in wiki_url:
        wiki_url = "https://" + wiki_url[len("http://"):]
    if desc_val or cons_val or wiki_url:
        _extra_cards = ""
        if desc_val:
            _extra_cards += (
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-title">{html.escape(_desc_title)}</div>'
                f'<div class="plant-info-value">{html.escape(_truncate_text(desc_val, 3200))}</div></div>'
            )
        if cons_val:
            _extra_cards += (
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-title">{html.escape(_cons_title)}</div>'
                f'<div class="plant-info-value" dir="ltr">{html.escape(cons_val)}</div></div>'
            )
        if wiki_url.startswith("https://"):
            _extra_cards += (
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-value">'
                f'<a href="{html.escape(wiki_url, quote=True)}" target="_blank" '
                f'rel="noopener noreferrer" style="color:#4ade80;font-weight:700;">'
                f'{html.escape(_wiki_label)} ↗</a></div></div>'
            )
        st.markdown(_extra_cards, unsafe_allow_html=True)

    if chemicals:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-section-heading">'
            f'<span class="section-mark">🧪</span>{html.escape(tr("chemicals"))}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div dir="{page_dir}" class="chemical-panel">'
            f'<div style="color:#94a3b8;font-size:.86rem;margin-bottom:8px;">{html.escape(tr("chem_note"))}</div>'
            + " ".join(f'<span dir="ltr" class="chemical-pill">{html.escape(str(n))}</span>' for n in chemicals)
            + '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">📤</span>{html.escape(tr("export_sec"))}</div>',
        unsafe_allow_html=True,
    )
    png_bytes, pdf_bytes = build_exportable_plant_card(
        best_sp_raw=best_sp_raw,
        best_prob=best_prob,
        lang=LANG,
        model_key=selected_model_key,
        chemicals=tuple(chemicals or []),
        plant_img_bytes=plant_img_bytes,
        ref_img_url=ref_img_url or get_reference_photo_url(best_sp_raw),
    )
    safe_slug = best_sp.replace(" ", "_")
    ex1, ex2 = st.columns(2, gap="medium")
    with ex1:
        st.download_button(
            label=tr("export_png"),
            data=png_bytes,
            file_name=f"{safe_slug}_card.png",
            mime="image/png",
            key=f"dl_png_{key_prefix}_{safe_slug}_{LANG}",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            label=tr("export_pdf"),
            data=pdf_bytes,
            file_name=f"{safe_slug}_card.pdf",
            mime="application/pdf",
            key=f"dl_pdf_{key_prefix}_{safe_slug}_{LANG}",
            use_container_width=True,
        )

    render_plant_chatbot_section(
        species_raw=best_sp_raw,
        lang=LANG,
        page_dir=page_dir,
        species_df=ASSISTANT_SPECIES_DF if ASSISTANT_SPECIES_DF is not None else species_df,
        species_lookup={**ASSISTANT_LOOKUP, **species_lookup, best_sp: info, best_sp_raw: info},
        aliases_map=ARABIC_MOROCCAN_ALIASES,
        key_prefix=key_prefix,
    )

page_dir = "rtl" if LANG == "ar" else "ltr"
active_sub = tr("sub_morocco_750") if selected_model_key == "morocco_750" else tr("sub_global_4001")

_stat_labels = {
    "ar": ("نوعاً مغربياً", "نوعاً عالمياً", "دقة Top-1 على صور محتجزة", "تقييم استرشادي (مرجعية / خارجية)"),
    "fr": ("espèces marocaines", "espèces mondiales", "Top-1 sur images retenues", "évaluation indicative (référence / externe)"),
    "en": ("Moroccan species", "global species", "held-out Top-1 accuracy", "indicative eval. (reference / external)"),
}.get(LANG, ("Moroccan species", "global species", "held-out Top-1 accuracy", "indicative eval. (reference / external)"))
_accuracy_chip = (
    f'<span class="stat-chip">🎯 <b dir="ltr">{_fmt_pct(92.43, LANG, 2)}</b> {_stat_labels[2]}</span>'
    if selected_model_key == "morocco_750"
    else f'<span class="stat-chip">🎯 <b dir="ltr">{_fmt_pct(63.0, LANG)} / {_fmt_pct(40.0, LANG)}</b> {_stat_labels[3]}</span>'
)
st.markdown(f"""
<div class="hero-box" dir="{page_dir}">
  <h1 style="margin:0 0 6px 0;font-size:2.1rem;font-weight:800;color:white;text-shadow:0 2px 10px rgba(0,0,0,0.25);">🌿 {tr('hero')}</h1>
  <p style="margin:0;font-size:1.05rem;font-weight:600;color:#a7f3d0;">{active_sub}</p>
  <div class="stat-chips">
    <span class="stat-chip"><b dir="ltr">750</b> {_stat_labels[0]}</span>
    <span class="stat-chip">🌍 <b dir="ltr">{_fmt_int(4001, LANG)}</b> {_stat_labels[1]}</span>
    {_accuracy_chip}
  </div>
</div>
""", unsafe_allow_html=True)

# Persistent mode truth, same pattern as the model selector: the radio
# widget was re-created when its translated format_func labels changed
# (fr->en reset to photo / sometimes nothing selected), so the widget
# state cannot be trusted. "selected_mode_key" is the source of truth,
# updated only by a real user click; "active_mode" is kept in sync.
if st.session_state.get("selected_mode_key") not in ("photo", "search"):
    _legacy_mode = st.session_state.get("active_mode")
    st.session_state["selected_mode_key"] = _legacy_mode if _legacy_mode in ("photo", "search") else "photo"
st.session_state["active_mode"] = st.session_state["selected_mode_key"]
_active_mode = st.session_state["selected_mode_key"]

def _select_mode(mode_key):
    st.session_state["selected_mode_key"] = mode_key
    st.session_state["active_mode"] = mode_key

# Two compact cards (reference design): selected = dark green fill +
# bright green border + green check circle; unselected = dark navy +
# grey border + empty circle; icon box at inline-start (right in RTL),
# check circle at inline-end. Title/subtitle in the button label,
# icon/check via ::after/::before, direction follows the language.
_mode_dir = "rtl" if LANG == "ar" else "ltr"
_is_light_ui = st.session_state.get("ui_theme") == "light"
def _mode_card_css(btn_key, icon, selected):
    if selected:
        bg, border, title_c, sub_c = ("linear-gradient(135deg,#064e3b,#065f46)",
            "#34d399", "#ffffff", "#6ee7b7")
        check_bg, check_c, check_border = "#34d399", "#052e22", "#34d399"
        icon_bg = "rgba(52,211,153,.22)"
    elif _is_light_ui:
        bg, border, title_c, sub_c = "#ffffff", "#94a3b8", "#0f2a3d", "#64748b"
        check_bg, check_c, check_border = "transparent", "transparent", "#94a3b8"
        icon_bg = "rgba(15,42,61,.08)"
    else:
        bg, border, title_c, sub_c = ("linear-gradient(135deg,#0b2233,#0a1a2b)",
            "#3d5a6b", "#f2fbf5", "#9db8c6")
        check_bg, check_c, check_border = "transparent", "transparent", "#7d99a8"
        icon_bg = "rgba(148,197,255,.10)"
    check = "✓" if selected else ""
    _pad = "12px 68px 12px 48px" if _mode_dir == "rtl" else "12px 48px 12px 68px"
    _pad_m = "10px 56px 10px 42px" if _mode_dir == "rtl" else "10px 42px 10px 56px"
    return f"""
  .st-key-{btn_key} button {{
      position: relative !important; width: 100% !important;
      min-height: 76px !important; border-radius: 16px !important;
      background: {bg} !important; border: 2px solid {border} !important;
      padding: {_pad} !important; cursor: pointer !important;
      box-shadow: {"0 0 0 1px rgba(52,211,153,.35), 0 14px 34px rgba(6,63,46,.45)" if selected else "none"} !important;
      transition: all .2s ease !important; }}
  .st-key-{btn_key} button:hover {{ border-color: #34d399 !important;
      transform: translateY(-1px); }}
  .st-key-{btn_key} button p {{
      white-space: pre-line !important; text-align: center !important;
      color: {sub_c} !important; font-size: 12.5px !important;
      font-weight: 600 !important; line-height: 1.35 !important; margin: 0 !important; }}
  .st-key-{btn_key} button p::first-line {{
      color: {title_c} !important; font-size: 17px !important;
      font-weight: 800 !important; }}
  .st-key-{btn_key} button::after {{
      content: "{icon}"; position: absolute; top: 50%;
      inset-inline-start: 14px; transform: translateY(-50%);
      width: 44px; height: 44px; border-radius: 12px;
      background: {icon_bg}; display: flex; align-items: center;
      justify-content: center; font-size: 1.25rem; pointer-events: none; }}
  .st-key-{btn_key} button::before {{
      content: "{check}"; position: absolute; top: 50%;
      inset-inline-end: 16px; transform: translateY(-50%);
      width: 26px; height: 26px; border-radius: 50%;
      background: {check_bg}; color: {check_c};
      border: 2px solid {check_border};
      display: flex; align-items: center; justify-content: center;
      font-size: .9rem; font-weight: 900; pointer-events: none; }}
  @media (max-width: 640px) {{
    .st-key-{btn_key} button {{ min-height: 68px !important;
        padding: {_pad_m} !important; }}
    .st-key-{btn_key} button::after {{ width: 36px; height: 36px;
        font-size: 1.05rem; inset-inline-start: 10px; }}
    .st-key-{btn_key} button::before {{ width: 22px; height: 22px;
        inset-inline-end: 10px; }}
    .st-key-{btn_key} button p::first-line {{ font-size: 15px !important; }}
    .st-key-{btn_key} button p {{ font-size: 11.5px !important; }}
  }}"""
st.markdown(
    "<style>.st-key-mode_cards button { direction: " + _mode_dir + " !important; }"
    + _mode_card_css("mode_photo_btn", "📸", _active_mode == "photo")
    + _mode_card_css("mode_search_btn", "🔎", _active_mode == "search")
    + "</style>",
    unsafe_allow_html=True,
)
with st.container(key="mode_cards"):
    _mode_col_photo, _mode_col_search = st.columns(2, gap="medium")
    with _mode_col_photo:
        st.button(
            tr("mode_photo_title") + "\n" + tr("mode_photo_sub"),
            key="mode_photo_btn", use_container_width=True,
            on_click=_select_mode, args=("photo",),
        )
    with _mode_col_search:
        st.button(
            tr("mode_search_title") + "\n" + tr("mode_search_sub"),
            key="mode_search_btn", use_container_width=True,
            on_click=_select_mode, args=("search",),
        )
_hidden_panel = "search" if _active_mode == "photo" else "photo"
st.markdown(
    f"<style>.st-key-mode_{_hidden_panel}_panel {{ display: none !important; }}</style>",
    unsafe_allow_html=True,
)

with st.container(key="mode_photo_panel"):
    col_results, col_input = st.columns([2.25, 1], gap="large")

    with col_input:
        st.markdown(f'<div dir="{page_dir}"><h4>{tr("input")}</h4></div>', unsafe_allow_html=True)
        tab_up, tab_cam = st.tabs([tr("upload_tab"), tr("camera_tab")])
        with tab_up:
            uploaded_files = st.file_uploader(
                tr("upload"),
                type=["jpg", "jpeg", "png", "webp", "jfif"],
                accept_multiple_files=True,
                label_visibility="collapsed"
            )
            st.markdown(
                f'<div dir="{page_dir}" style="font-size:0.78rem;color:#94a3b8;margin-top:4px;">{html.escape(tr("multi_hint"))}</div>',
                unsafe_allow_html=True,
            )
        with tab_cam:
            camera = st.camera_input(tr("capture"), label_visibility="collapsed")

        img_sources = list(uploaded_files) if uploaded_files else []
        if camera is not None:
            img_sources.append(camera)

        _upload_signature = tuple(
            (getattr(f, "name", "camera"), getattr(f, "size", None))
            for f in img_sources
        )
        if st.session_state.get("upload_signature") != _upload_signature:
            if st.session_state.get("upload_signature") is not None:
                for _k in ("top5", "feedback_sent", "chemicals", "ref_photos",
                           "is_ood", "ood_override", "gradcam_pair",
                           "used_geo_region", "used_fusion_count", "img_bytes"):
                    st.session_state[_k] = None
            st.session_state["upload_signature"] = _upload_signature

        working_images = []
        if len(img_sources) == 1:
            base_image = ImageOps.exif_transpose(Image.open(img_sources[0])).convert("RGB")
            enable_crop = st.checkbox(tr("crop_toggle"), value=False, key="enable_plant_crop")

            if enable_crop:
                if HAS_CROPPER:
                    st.markdown(
                        f'<div dir="{page_dir}" style="font-size:0.82rem;color:#a7f3d0;margin-bottom:6px;">{html.escape(tr("crop_hint"))}</div>',
                        unsafe_allow_html=True,
                    )
                    cropped_res = st_cropper(
                        base_image,
                        realtime_update=True,
                        box_color="#4ade80",
                        aspect_ratio=None,
                        return_type="image",
                    )
                    single_img = cropped_res.convert("RGB") if cropped_res is not None else base_image
                else:
                    zoom_pct = st.slider(tr("crop_zoom_fallback"), min_value=40, max_value=100, value=75, step=5)
                    w, h = base_image.size
                    cw, ch = int(w * zoom_pct / 100.0), int(h * zoom_pct / 100.0)
                    left, top = (w - cw) // 2, (h - ch) // 2
                    single_img = base_image.crop((left, top, left + cw, top + ch))
                    prev_buf = _io.BytesIO()
                    single_img.save(prev_buf, format="JPEG", quality=90)
                    prev_b64 = base64.b64encode(prev_buf.getvalue()).decode("utf-8")
                    st.markdown(f"""
                    <div class="preview-wrapper">
                      <div class="ready-pill">{tr("ready_img")}</div>
                      <img src="data:image/jpeg;base64,{prev_b64}" alt="Cropped Preview" />
                    </div>
                    """, unsafe_allow_html=True)
            else:
                single_img = base_image
                prev_buf = _io.BytesIO()
                single_img.save(prev_buf, format="JPEG", quality=90)
                prev_b64 = base64.b64encode(prev_buf.getvalue()).decode("utf-8")
                st.markdown(f"""
                <div class="preview-wrapper">
                  <div class="ready-pill">{tr("ready_img")}</div>
                  <img src="data:image/jpeg;base64,{prev_b64}" alt="Plant Preview" />
                </div>
                """, unsafe_allow_html=True)
            working_images = [single_img]

        elif len(img_sources) > 1:
            thumbs_html = []
            for src in img_sources[:6]:
                im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
                working_images.append(im)
                t_buf = _io.BytesIO()
                im.resize((220, 220)).save(t_buf, format="JPEG", quality=82)
                t_b64 = base64.b64encode(t_buf.getvalue()).decode("utf-8")
                thumbs_html.append(f'<img src="data:image/jpeg;base64,{t_b64}" alt="Plant Organ" />')
            fusion_lbl = tr("fusion_ready").format(n=len(working_images))
            st.markdown(
                f'<div class="preview-wrapper" style="background:rgba(15,23,42,0.9);">'
                f'<div style="color:#4ade80;font-size:0.84rem;font-weight:800;margin-bottom:4px;">{html.escape(fusion_lbl)}</div>'
                f'<div class="multi-grid">{"".join(thumbs_html)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        GEO_OPTIONS = {
            "all": tr("geo_all"),
            "rif": tr("geo_rif"),
            "atlantic_plains": tr("geo_atlantic"),
            "middle_atlas": tr("geo_middle_atlas"),
            "high_atlas": tr("geo_high_atlas"),
            "souss": tr("geo_souss"),
            "sahara": tr("geo_sahara"),
        }
        st.markdown(
            f'<div dir="{page_dir}" style="font-size:0.83rem;font-weight:700;color:#a7f3d0;margin:8px 0 4px 0;">{html.escape(tr("geo_label"))}</div>',
            unsafe_allow_html=True,
        )
        # Persistent key is source of truth (same widget-recreation issue
        # as the model selector when format_func labels are translated):
        # options are stable codes, labels localize via GEO_OPTIONS/tr().
        if st.session_state.get("selected_geo_region_key") not in GEO_OPTIONS:
            st.session_state["selected_geo_region_key"] = "all"
        st.session_state["geo_prior_region_select"] = st.session_state["selected_geo_region_key"]
        st.selectbox(
            tr("geo_label"),
            list(GEO_OPTIONS.keys()),
            index=list(GEO_OPTIONS.keys()).index(st.session_state["selected_geo_region_key"]),
            format_func=lambda k: GEO_OPTIONS[k],
            key="geo_prior_region_select",
            on_change=_on_geo_region_change,
            label_visibility="collapsed",
        )
        selected_geo_region = st.session_state["selected_geo_region_key"]

        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        _no_img_hint = {"ar": "ارفع صورة أولاً لتفعيل التحليل", "fr": "Ajoutez d'abord une image pour activer l'analyse", "en": "Add an image first to enable analysis"}.get(LANG, "")
        if not working_images and _no_img_hint:
            st.caption(_no_img_hint)
        if st.button(tr("analyse"), key="analyse_btn", width="stretch", disabled=not working_images):
            if not working_images:
                st.warning(tr("upload_first"))
            else:
                with st.spinner(tr("running")):
                    top5, top1_idx, is_ood, max_prob, norm_entropy, best_img_idx = predict_top5_active_model(
                        working_images, region_code=selected_geo_region
                    )
                    best_visual_img = working_images[best_img_idx]
                    buf = _io.BytesIO()
                    best_visual_img.save(buf, format="JPEG", quality=90)
                    st.session_state.img_bytes = buf.getvalue()

                    st.session_state.top5 = top5
                    st.session_state.is_ood = is_ood
                    st.session_state.ood_override = False
                    st.session_state.feedback_sent = False
                    st.session_state.used_geo_region = selected_geo_region
                    st.session_state.used_fusion_count = len(working_images)
                    st.session_state.gradcam_pair = generate_gradcam_overlay(best_visual_img, top1_idx)

                with st.spinner(tr("fetching")):
                    st.session_state.chemicals = get_plant_chemicals_fast(top5[0][0])
                    st.session_state.ref_photos = [
                        (sp_name, prob, get_reference_photo_url(sp_name))
                        for sp_name, prob in top5[:3]
                    ]

    with col_results:
        if st.session_state.top5 is not None:
            top5 = st.session_state.top5
            best_sp_raw, best_prob = top5[0]
            best_sp_clean = display_sci_name(best_sp_raw)

            if st.session_state.is_ood and not st.session_state.ood_override:
                st.markdown(
                    f'<div class="ood-alert-box" dir="{page_dir}">'
                    f'<div style="font-size:1.12rem;font-weight:800;margin-bottom:8px;">{tr("ood_title")}</div>'
                    f'<div style="font-size:0.95rem;line-height:1.65;">{tr("ood_body")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button(tr("ood_override"), key="ood_override_btn", width="stretch"):
                    st.session_state.ood_override = True
                    st.rerun()
            else:
                boost_badges = []
                if (st.session_state.used_fusion_count or 1) > 1:
                    boost_badges.append(
                        f'<span class="active-boost-pill">{html.escape(tr("fusion_badge").format(n=st.session_state.used_fusion_count))}</span>'
                    )
                if st.session_state.used_geo_region and st.session_state.used_geo_region != "all":
                    geo_name_lbl = GEO_OPTIONS.get(st.session_state.used_geo_region, "")
                    boost_badges.append(
                        f'<span class="active-boost-pill">{html.escape(tr("geo_badge").format(reg=geo_name_lbl))}</span>'
                    )

                bars_parts = []
                _bar_colors = ["#10b981", "#2dd4bf", "#7dd3a8", "#e7c98a", "#c9a86a"]
                for idx, (sp_raw, prob) in enumerate(top5):
                    width_pct = max(prob * 100.0, 2.5)
                    sp_lbl = display_sci_name(sp_raw)
                    _bc = _bar_colors[idx] if idx < len(_bar_colors) else "#94a3b8"
                    bars_parts.append(
                        f'<div class="bar-wrap">'
                        f'<div class="bar-header"><span class="bar-name"><span class="bar-rank">{idx + 1}</span><span dir="ltr"><i>{html.escape(sp_lbl)}</i></span></span><span dir="ltr" style="color:{_bc};font-weight:800;">{_fmt_pct(prob*100, LANG)}</span></div>'
                        f'<div class="bar-track"><div style="height:10px;border-radius:999px;width:{width_pct:.1f}%;background:linear-gradient(90deg,#0b6e4f,{_bc});"></div></div>'
                        f'</div>'
                    )

                badges_row = f'<div>{"".join(boost_badges)}</div>' if boost_badges else ""
                st.markdown(
                    f'<div class="model-card-primary" dir="{page_dir}">'
                    f'<div style="font-size:1.15rem;font-weight:800;color:#f8fafc;margin-bottom:8px;">{tr("top5_title")}</div>'
                    f'{badges_row}'
                    f'{"".join(bars_parts)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                _second_prob = top5[1][1] if len(top5) > 1 else 0.0
                _id_uncertain = best_prob < 0.50 or (best_prob - _second_prob) < 0.10
                if _id_uncertain:
                    st.markdown(
                        f'<div class="ood-alert-box" dir="{page_dir}">'
                        f'<div style="font-size:1.12rem;font-weight:800;margin-bottom:8px;">{tr("uncertain_title")}</div>'
                        f'<div style="font-size:0.95rem;line-height:1.65;">{tr("uncertain_body")}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                orig_b64, heat_b64 = st.session_state.gradcam_pair or (None, None)
                if orig_b64 and heat_b64:
                    st.markdown(
                        f'<div dir="{page_dir}" class="plant-section-heading">'
                        f'<span class="section-mark">🔍</span>{html.escape(tr("gradcam_title"))}</div>',
                        unsafe_allow_html=True,
                    )
                    gc1, gc2 = st.columns(2, gap="medium")
                    with gc1:
                        st.markdown(
                            f'<div class="ref-card">'
                            f'<img src="data:image/jpeg;base64,{orig_b64}" alt="Original"/>'
                            f'<div class="ref-caption">{html.escape(tr("gradcam_orig"))}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with gc2:
                        st.markdown(
                            f'<div class="ref-card">'
                            f'<img src="data:image/jpeg;base64,{heat_b64}" alt="Grad-CAM"/>'
                            f'<div class="ref-caption">{html.escape(tr("gradcam_heat"))}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<div dir="{page_dir}" style="font-size:0.86rem;color:#94a3b8;margin-bottom:12px;">'
                        f'{html.escape(tr("gradcam_desc"))}</div>',
                        unsafe_allow_html=True,
                    )

                if not (orig_b64 and heat_b64):
                    _gc_note = {
                        "ar": "Grad-CAM غير متاحة لهذا النموذج حالياً.",
                        "fr": "Grad-CAM : non disponible pour ce modèle actuellement.",
                        "en": "Grad-CAM is not available for this model currently.",
                    }.get(LANG, "Grad-CAM is not available for this model currently.")
                    st.caption(_gc_note)

                ref_photos = st.session_state.ref_photos or []
                valid_refs = [r for r in ref_photos if r[2]]
                if valid_refs:
                    st.markdown(
                        f'<div dir="{page_dir}" class="plant-section-heading">'
                        f'<span class="section-mark">🖼️</span>{html.escape(tr("ref_gallery"))}</div>',
                        unsafe_allow_html=True,
                    )
                    ref_cols = st.columns(len(valid_refs), gap="medium")
                    for idx, (sp_raw, prob, ref_url) in enumerate(valid_refs):
                        sp_lbl = display_sci_name(sp_raw)
                        with ref_cols[idx]:
                            st.markdown(
                                f'<div class="ref-card">'
                                f'<img src="{html.escape(ref_url)}" alt="{html.escape(sp_lbl)}"/>'
                                f'<div class="ref-caption" dir="ltr"><i>{html.escape(sp_lbl)}</i> ({_fmt_pct(prob*100, LANG)})</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                top_ref_url = ref_photos[0][2] if ref_photos else ""
                if best_prob < 0.30:
                    _fiche_lbl = {
                        "ar": "عرض بطاقة النبتة المقترحة — تعرّف غير مؤكد",
                        "fr": "Consulter la fiche de l'espèce proposée — identification non confirmée",
                        "en": "View the proposed species sheet — unconfirmed identification",
                    }.get(LANG, "View the proposed species sheet — unconfirmed identification")
                    with st.expander(_fiche_lbl, expanded=False):
                        with st.container(key="fiche_photo_" + hashlib.md5(f"{best_sp_raw}|{LANG}".encode()).hexdigest()[:12]):
                            render_full_botanical_profile(
                                best_sp_raw,
                                best_prob,
                                page_dir,
                                st.session_state.chemicals or [],
                                plant_img_bytes=st.session_state.img_bytes,
                                ref_img_url=top_ref_url,
                                key_prefix="photo",
                                identification_uncertain=_id_uncertain,
                            )
                else:
                    with st.container(key="fiche_photo_" + hashlib.md5(f"{best_sp_raw}|{LANG}".encode()).hexdigest()[:12]):
                        with st.spinner(tr("loading_fiche")):
                            render_full_botanical_profile(
                                best_sp_raw,
                                best_prob,
                                page_dir,
                                st.session_state.chemicals or [],
                                plant_img_bytes=st.session_state.img_bytes,
                                ref_img_url=top_ref_url,
                                key_prefix="photo",
                                identification_uncertain=_id_uncertain,
                            )

                st.markdown(
                    f'<div class="feedback-box" dir="{page_dir}">'
                    f'<div style="font-size:1.05rem;font-weight:700;color:#4ade80;margin-bottom:4px;">{tr("evaluate")}</div>'
                    f'<div style="font-size:0.92rem;color:#cbd5e1;">{tr("evaluate_help")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

                if not st.session_state.feedback_sent:
                    fc1, fc2 = st.columns(2, gap="medium")
                    with fc1:
                        if st.button(tr("yes"), width="stretch"):
                            st.session_state.feedback_sent = "correct"
                            st.rerun()
                    with fc2:
                        if st.button(tr("no"), width="stretch", key="wrong_btn_trigger"):
                            st.session_state.feedback_sent = "wrong"
                            st.rerun()
                elif st.session_state.feedback_sent == "correct":
                    st.success(tr("thanks"))
                elif st.session_state.feedback_sent == "wrong":
                    st.markdown(f'<div dir="{page_dir}"><b>{tr("select_true")}</b></div>', unsafe_allow_html=True)
                    other_candidates = [""] + [display_sci_name(sp) for sp, _ in top5[1:]]
                    chosen_cand = st.selectbox("Candidates", other_candidates, label_visibility="collapsed")
                    typed_sp = st.text_input(tr("custom_sp"))
                    final_true = typed_sp.strip() if typed_sp.strip() else chosen_cand
                    if final_true and st.button(tr("submit"), width="stretch"):
                        with st.spinner(tr("saving")):
                            try:
                                save_correction_to_github(best_sp_clean, final_true, st.session_state.img_bytes)
                                st.session_state.feedback_sent = "done"
                                st.rerun()
                            except Exception as e:
                                st.error(tr("save_error") + str(e))
                elif st.session_state.feedback_sent == "done":
                    st.success(tr("saved"))
        else:
            st.markdown(
                f'<div dir="{page_dir}" style="display:flex;flex-direction:column;align-items:center;justify-content:center;'
                f'height:380px;background:rgba(15,23,42,0.55);border:1px dashed rgba(148,163,184,0.25);'
                f'border-radius:22px;color:#94a3b8;text-align:center;padding:20px;">'
                f'<div style="font-size:2.8rem;margin-bottom:12px;">🌱</div>'
                f'<div style="font-size:1.15rem;font-weight:700;color:#e2e8f0;">{tr("ready")}</div>'
                f'<div style="font-size:0.95rem;margin-top:6px;">{tr("ready_help")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

with st.container(key="mode_search_panel"):
    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🔎</span>{html.escape(tr("search_header" if selected_model_key == "morocco_750" else "search_header_global"))}</div>',
        unsafe_allow_html=True,
    )

    all_scope_label = tr("filter_all_morocco_750") if selected_model_key == "morocco_750" else tr("filter_all_global_4001")

    sc1, sc2 = st.columns([2.4, 1.0], gap="medium")
    with sc1:
        search_query = st.text_input(
            {"ar": "البحث", "fr": "Recherche", "en": "Search"}.get(LANG, "Search"),
            placeholder=tr("search_placeholder"),
            key="reverse_search_query",
            label_visibility="collapsed"
        )
    with sc2:
        # Stable values + translated format_func: storing the translated
        # label itself left the previous language's scope after a switch.
        _scope_labels = {"all": all_scope_label, "morocco": tr("filter_morocco")}
        if st.session_state.get("selected_scope_key") not in _scope_labels:
            _old_scope = st.session_state.get("reverse_search_scope")
            st.session_state["selected_scope_key"] = _old_scope if _old_scope in _scope_labels else "all"
        def _on_scope_change():
            _v = st.session_state.get("reverse_search_scope")
            if _v in ("all", "morocco"):
                st.session_state["selected_scope_key"] = _v
        st.session_state["reverse_search_scope"] = st.session_state["selected_scope_key"]
        st.selectbox(
            {"ar": "النطاق", "fr": "Portée", "en": "Scope"}.get(LANG, "Scope"),
            list(_scope_labels.keys()),
            index=list(_scope_labels.keys()).index(st.session_state["selected_scope_key"]),
            format_func=lambda k, _l=_scope_labels: _l[k],
            key="reverse_search_scope",
            on_change=_on_scope_change,
            label_visibility="collapsed"
        )
        scope_opt = st.session_state["selected_scope_key"]

    filtered_df = species_df.copy()
    if scope_opt == "morocco":
        m_mask = pd.Series(False, index=filtered_df.index)
        if "documented_in_morocco_sahara" in filtered_df.columns:
            m_mask = m_mask | filtered_df["documented_in_morocco_sahara"].apply(is_truthy)
        if "documented_in_morocco_national_covid" in filtered_df.columns:
            m_mask = m_mask | filtered_df["documented_in_morocco_national_covid"].apply(is_truthy)
        if "found_in_morocco" in filtered_df.columns:
            m_mask = m_mask | filtered_df["found_in_morocco"].apply(is_truthy)
        filtered_df = filtered_df[m_mask]

    q_clean = _normalize_search_text(search_query)
    if q_clean:
        filtered_df = filtered_df[filtered_df["_search_blob"].str.contains(q_clean, regex=False, na=False)]
        if len(filtered_df) > 1:
            filtered_df = filtered_df.assign(
                _rank=[_search_rank(row, q_clean) for _, row in filtered_df.iterrows()]
            ).sort_values("_rank", kind="stable")
            # Exact vernacular/name match exists (أزير -> Salvia
            # rosmarinus): drop weak blob-only matches (Quercus
            # rotundifolia) that only mention the word in description.
            if (filtered_df["_rank"] == 0).any():
                filtered_df = filtered_df[filtered_df["_rank"] <= 2]
            filtered_df = filtered_df.drop(columns=["_rank"])

    if not q_clean:
        # No default species fiche on tab open (previously the first row
        # of the table, e.g. a Zanthoxylum, was shown as if selected).
        st.info(tr("search_prompt"))
    elif len(filtered_df) == 0:
        st.info(tr("search_empty"))
    else:
        st.markdown(
            f'<div dir="{page_dir}" style="font-size:0.9rem;color:#6ee7b7;font-weight:700;margin:8px 0;">'
            f'{html.escape(tr("search_matches"))}&nbsp;<span dir="ltr">{len(filtered_df)}</span></div>',
            unsafe_allow_html=True,
        )

        display_options = []
        label_to_sp = {}
        for _, row in filtered_df.head(150).iterrows():
            sp_name = str(row["scientific_name"])
            v1 = clean_val(row.get("moroccan_vernacular_name"), "")
            v2 = clean_val(row.get("covid_vernacular"), "")
            vern = " / ".join(dict.fromkeys([v for v in (v1, v2) if v]))
            ar_common = clean_val(row.get("common_name_ar"), "") if LANG == "ar" else ""
            if vern and ar_common and ar_common not in vern:
                lbl = f"{sp_name}  —  {vern} ({ar_common})"
            elif vern:
                lbl = f"{sp_name}  —  {vern}"
            elif ar_common:
                lbl = f"{sp_name}  —  {ar_common}"
            else:
                lbl = sp_name
            display_options.append(lbl)
            label_to_sp[lbl] = sp_name

        st.markdown(f'<div dir="{page_dir}" style="font-size:0.92rem;color:#cbd5e1;margin-bottom:4px;">{html.escape(tr("search_select"))}</div>', unsafe_allow_html=True)
        # Key the selector by the current search context: a new query /
        # scope / model / language creates a fresh widget defaulting to
        # the first match, instead of reusing the previous species'
        # selection state (transient fiche mixing after search Enter).
        _sel_key = "reverse_search_selected_sp_" + str(
            abs(hash((q_clean, scope_opt, selected_model_key, LANG))) % 10**8
        )
        chosen_label = st.selectbox(
            tr("search_select"),
            display_options,
            index=0,
            key=_sel_key,
            label_visibility="collapsed"
        )
        if chosen_label not in label_to_sp:
            chosen_label = display_options[0]
        selected_sp = label_to_sp[chosen_label]
        ref_url_single = get_reference_photo_url(selected_sp)
        _ref_lbl = {"ar": "صورة مرجعية iNaturalist / Wikipedia", "fr": "Référence iNaturalist / Wikipedia", "en": "iNaturalist / Wikipedia Reference"}.get(LANG, "iNaturalist / Wikipedia Reference")
        if ref_url_single:
            _, img_mid, _ = st.columns([1, 1.4, 1])
            with img_mid:
                st.markdown(
                    f'<div class="ref-card">'
                    f'<img src="{html.escape(ref_url_single)}" style="height:230px;" alt="{html.escape(selected_sp)}"/>'
                    f'<div class="ref-caption"><i>{html.escape(selected_sp)}</i> ({_ref_lbl})</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        chems_single = get_plant_chemicals_fast(selected_sp)
        # Keyed container per species+language: on a new search the old
        # fiche container is removed as a whole, so stale sections of
        # the previous species never show under the new title while
        # translations load (transient mixing seen in live audit).
        _fiche_key = "fiche_search_" + hashlib.md5(
            f"{selected_sp}|{LANG}|{selected_model_key}".encode()).hexdigest()[:12]
        with st.container(key=_fiche_key):
            with st.spinner(tr("loading_fiche")):
                render_full_botanical_profile(
                    selected_sp,
                    None,
                    page_dir,
                    chems_single,
                    plant_img_bytes=None,
                    ref_img_url=ref_url_single,
                    key_prefix="search",
                )

render_floating_assistant(
    lang=LANG,
    page_dir=page_dir,
    species_df=ASSISTANT_SPECIES_DF if ASSISTANT_SPECIES_DF is not None else species_df,
    species_lookup={**ASSISTANT_LOOKUP, **species_lookup},
    aliases_map=ARABIC_MOROCCAN_ALIASES,
    theme=st.session_state.get("ui_theme", "dark"),
)

st.markdown(
    f'<div dir="{page_dir}" style="text-align:center;font-size:.86rem;color:#94a3b8;margin-top:36px;'
    f'border-top:1px solid rgba(255,255,255,0.08);padding-top:18px;padding-bottom:96px;">'
    f'<div style="margin-bottom:10px;">{tr("footer_disclaimer")}</div>'
    f'<div style="display:inline-flex;align-items:center;gap:8px;background:rgba(15,23,42,0.85);'
    f'border:1px solid rgba(52,211,153,0.35);border-radius:999px;padding:4px 14px;font-size:0.78rem;'
    f'font-weight:700;color:#6ee7b7;letter-spacing:0.4px;" dir="ltr">'
    f'<span>🌿 Morocco Flora AI</span>'
    f'<span style="color:#475569;">•</span>'
    f'<span style="background:rgba(16,185,129,0.2);color:#a7f3d0;padding:1px 8px;border-radius:999px;">v2.1</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)
