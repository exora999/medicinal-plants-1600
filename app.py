import json
import urllib.request
import urllib.parse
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
    "🇲🇦 العربية": "ar",
    "🇫🇷 Français": "fr",
    "🇬🇧 English": "en"
}

MODELS = {
    "morocco_750": {
        "ar": "🇲🇦 النباتات المغربية (750)",
        "fr": "🇲🇦 Flore du Maroc (750)",
        "en": "🇲🇦 Moroccan Flora (750)"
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
        "mode_assistant": "🤖 AI Botanical Assistant",
        "asst_hero_title": "🤖 Morocco Flora AI — Smart Botanical Assistant",
        "asst_hero_sub": "Ask about any plant in the world, Moroccan medicinal herbs, toxicity warnings, or general botanical science — powered by our 750/4,001 database + live web search.",
        "asst_badge_db": "🧬 750 & 4,001 Flora Database Connected",
        "asst_badge_web": "🌐 Live Web Search Enabled",
        "asst_badge_lang": "🗣️ Darija • العربية • Français • English",
        "asst_welcome_title": "👋 Welcome! How can I help you today?",
        "asst_welcome_body": "You can greet me, ask about any Moroccan or global plant (even species outside our dataset), compare herbs, or check safety and chemical compounds.",
        "asst_sugg_1": "👋 Hello! What can you help me with here?",
        "asst_sugg_2": "🌿 What are the benefits and Moroccan regions of Rosemary (Azir)?",
        "asst_sugg_3": "🌍 Tell me everything about Moringa oleifera and its uses",
        "asst_sugg_4": "⚠️ Which toxic plants in Morocco should people be careful about?",
        "asst_placeholder": "Message Morocco Flora AI (ask about any plant, symptom, or say hello)...",
        "asst_send": "Send ➔",
        "asst_clear": "🔄 New Conversation",
        "asst_thinking": "🌿 Searching botanical database & live web knowledge...",
        "asst_sources": "🌐 Web Sources",
        "search_header": "🔎 Smart Botanical & Moroccan Vernacular Search",
        "search_placeholder": "Type Moroccan Darija name (e.g., أزير, فليو, الشيبة, أركان), scientific name, or medicinal use (e.g., cough, antiseptic)...",
        "filter_all_morocco_750": "🇲🇦 All 750 Moroccan Flora Species",
        "filter_all_global_4001": "🌍 All 4,001 Global Flora Species",
        "filter_morocco": "🏥 Documented in Moroccan Medicinal Studies",
        "search_matches": "Matching Species Found:",
        "search_select": "Select a species to view its full botanical card, reference photos & Morocco map:",
        "search_empty": "No matching species found. Try another keyword (e.g., Thymus, Mentha, أزير, الزعتر, fever).",
        "map_title": "🗺️ Geographical Distribution in Morocco",
        "map_regions_lbl": "Detected Ecological Regions:",
        "map_not_native": "Global species (Not documented in local Moroccan flora studies)",
        "input": "📸 Input Plant Image(s)",
        "upload_tab": "📁 Upload Photo(s)",
        "camera_tab": "📷 Take Photo",
        "upload": "Upload one or multiple photos of the same plant (leaf, flower, stem)",
        "multi_hint": "💡 Tip: You can select multiple photos of the same plant (leaf + flower) for Multi-Organ Fusion.",
        "fusion_ready": "✅ {n} Photos Ready (Multi-Organ Fusion)",
        "fusion_badge": "🧬 Multi-Organ Fusion ({n} photos)",
        "geo_label": "📍 Observation Region (Optional Geo-Prior)",
        "geo_all": "🌍 Auto / All Regions (No Geo-Bias)",
        "geo_rif": "⛰️ Rif & Northern Morocco",
        "geo_atlantic": "🌊 Atlantic Plains & Plateaus",
        "geo_middle_atlas": "🌲 Middle Atlas & Oriental",
        "geo_high_atlas": "🏔️ High Atlas Mountains",
        "geo_souss": "🌵 Souss-Massa & Anti-Atlas",
        "geo_sahara": "🏜️ Moroccan Sahara & Southern Provinces",
        "geo_badge": "📍 Geo-Prior Active: {reg}",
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
        "top5_title": "🎯 Top 5 Predicted Species",
        "gradcam_title": "🔍 AI Visual Attention (Grad-CAM Explainability)",
        "gradcam_orig": "Analysed Input",
        "gradcam_heat": "Model Focus Heatmap (Leaves / Flowers)",
        "gradcam_desc": "Warm regions (red/yellow) highlight the exact botanical structures that drove the neural network's prediction.",
        "ref_gallery": "🖼️ Visual Reference Comparison (iNaturalist / Wikipedia)",
        "plant_id": "Plant Identification",
        "scientific": "Scientific Name",
        "common": "Common Name",
        "vernacular": "🇲🇦 Moroccan Vernacular",
        "confidence": "Top-1 Confidence",
        "plant_info": "Botanical & Medicinal Profile (PFAF)",
        "family": "🌱 Family",
        "med_rating": "⭐ Medicinal Rating (0–5)",
        "edib_rating": "🍽️ Edibility Rating (0–5)",
        "range": "🗺️ Native Range",
        "properties": "💊 Medicinal Properties",
        "morocco_sec": "🇲🇦 Moroccan Ethnobotanical Context",
        "sahara_lbl": "🏜️ Moroccan Sahara Study",
        "covid_lbl": "🏥 Moroccan National Study (COVID-19)",
        "not_morocco": "Not listed in the integrated Moroccan medicinal field studies.",
        "toxic_banner": "🚨 SAFETY & TOXICITY ALERT",
        "safe_banner": "✅ No toxicity alerts recorded in integrated Moroccan or PFAF records.",
        "chemicals": "Chemical Compounds (PubChem)",
        "chem_note": "Chemical compound names are kept in their standard scientific form.",
        "chat_title": "🤖 Botanical AI Assistant (Ask about this plant)",
        "chat_welcome": "Ask me anything about **{sp}** — traditional Moroccan uses, safety warnings, regions in Morocco, or active chemical compounds.",
        "chat_placeholder": "Ask a question about this plant (in English, Français, العربية, or Darija)...",
        "chat_send": "Send ➔",
        "chat_clear": "🗑️ Clear Chat",
        "chat_q1": "🌿 Traditional & medicinal uses?",
        "chat_q2": "⚠️ Is this plant toxic or unsafe?",
        "chat_q3": "🗺️ Where does it grow in Morocco?",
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
        "saved": "Correction saved! Thank you for helping improve the dataset 🎉",
        "save_error": "Error saving feedback: ",
        "ready": "Ready to Analyse",
        "ready_help": "Upload or capture one or more plant photos and click <b>Analyse Plant</b>",
        "footer_disclaimer": "⚠️ This model can make mistakes. Please verify its answers and double-check important botanical or medical information."
    },
    "fr": {
        "hero": "Morocco Flora AI",
        "sub_morocco_750": "Modèle Flore du Maroc (750 Espèces)",
        "sub_global_4001": "Modèle Flore Mondiale (4 001 Espèces)",
        "mode_photo": "📸 Identifier par Photo (IA)",
        "mode_search": "🔎 Rechercher par Nom ou Usage",
        "mode_assistant": "🤖 Assistant Botanique IA",
        "asst_hero_title": "🤖 Morocco Flora AI — Assistant Botanique Intelligent",
        "asst_hero_sub": "Posez vos questions sur n'importe quelle plante du monde, les herbes médicinales marocaines ou la toxicité — propulsé par notre base de données + recherche web en direct.",
        "asst_badge_db": "🧬 Base de 750 & 4 001 Espèces Connectée",
        "asst_badge_web": "🌐 Recherche Web en Direct Activée",
        "asst_badge_lang": "🗣️ Darija • العربية • Français • English",
        "asst_welcome_title": "👋 Bonjour ! Comment puis-je vous aider ?",
        "asst_welcome_body": "Saluez-moi, interrogez-moi sur n'importe quelle plante marocaine ou mondiale (même hors base), comparez des espèces ou vérifiez leur sécurité.",
        "asst_sugg_1": "👋 Bonjour ! Que peux-tu faire pour moi ici ?",
        "asst_sugg_2": "🌿 Quels sont les bienfaits et régions au Maroc du Romarin (Azir) ?",
        "asst_sugg_3": "🌍 Parle-moi en détail du Moringa oleifera et de ses usages",
        "asst_sugg_4": "⚠️ Quelles sont les plantes toxiques au Maroc à éviter ?",
        "asst_placeholder": "Écrivez à Morocco Flora AI (posez une question sur une plante ou dites bonjour)...",
        "asst_send": "Envoyer ➔",
        "asst_clear": "🔄 Nouvelle discussion",
        "asst_thinking": "🌿 Recherche dans la base botanique et sur Internet...",
        "asst_sources": "🌐 Sources Web",
        "search_header": "🔎 Recherche Botanique & Vernaculaire Marocaine",
        "search_placeholder": "Tapez un nom marocain (ex. أزير, فليو, الشيبة, أركان), nom scientifique, ou usage médical (ex. cough, antiseptic)...",
        "filter_all_morocco_750": "🇲🇦 Toutes les 750 Espèces Marocaines",
        "filter_all_global_4001": "🌍 Toutes les 4 001 Espèces Mondiales",
        "filter_morocco": "🏥 Documentées dans les études médicinales marocaines",
        "search_matches": "Espèces correspondantes :",
        "search_select": "Sélectionnez une espèce pour afficher sa fiche complète, ses photos et sa carte au Maroc :",
        "search_empty": "Aucune espèce trouvée. Essayez un autre mot-clé (ex. Thymus, Mentha, أزير, الزعتر).",
        "map_title": "🗺️ Répartition Géographique au Maroc",
        "map_regions_lbl": "Régions écologiques détectées :",
        "map_not_native": "Espèce mondiale (Non répertoriée dans la flore locale marocaine)",
        "input": "📸 Image(s) de la plante",
        "upload_tab": "📁 Importer photo(s)",
        "camera_tab": "📷 Prendre une photo",
        "upload": "Importer une ou plusieurs photos de la même plante (feuille, fleur, tige)",
        "multi_hint": "💡 Astuce : Sélectionnez plusieurs photos de la même plante (feuille + fleur) pour la fusion multi-organes.",
        "fusion_ready": "✅ {n} photos prêtes (Fusion Multi-Organes)",
        "fusion_badge": "🧬 Fusion Multi-Organes ({n} photos)",
        "geo_label": "📍 Région d'observation (Geo-Prior optionnel)",
        "geo_all": "🌍 Automatique / Toutes régions",
        "geo_rif": "⛰️ Rif & Nord du Maroc",
        "geo_atlantic": "🌊 Plaines Atlantiques & Plateaux",
        "geo_middle_atlas": "🌲 Moyen Atlas & Oriental",
        "geo_high_atlas": "🏔️ Haut Atlas",
        "geo_souss": "🌵 Souss-Massa & Anti-Atlas",
        "geo_sahara": "🏜️ Sahara Marocain & Provinces du Sud",
        "geo_badge": "📍 Geo-Prior actif : {reg}",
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
        "top5_title": "🎯 Top 5 des espèces prédites",
        "gradcam_title": "🔍 Attention visuelle de l’IA (Grad-CAM)",
        "gradcam_orig": "Image analysée",
        "gradcam_heat": "Zones de décision (Feuilles / Fleurs)",
        "gradcam_desc": "Les zones chaudes (rouge/jaune) montrent les structures botaniques utilisées par le réseau de neurones.",
        "ref_gallery": "🖼️ Comparaison visuelle (iNaturalist / Wikipédia)",
        "plant_id": "Identification de la plante",
        "scientific": "Nom scientifique",
        "common": "Nom commun",
        "vernacular": "🇲🇦 Nom vernaculaire marocain",
        "confidence": "Confiance Top-1",
        "plant_info": "Profil botanique et médicinal (PFAF)",
        "family": "🌱 Famille",
        "med_rating": "⭐ Note médicinale (0–5)",
        "edib_rating": "🍽️ Note comestible (0–5)",
        "range": "🗺️ Répartition naturelle",
        "properties": "💊 Propriétés médicinales",
        "morocco_sec": "🇲🇦 Contexte ethnobotanique marocain",
        "sahara_lbl": "🏜️ Étude du Sahara marocain",
        "covid_lbl": "🏥 Étude nationale marocaine (COVID-19)",
        "not_morocco": "Absente des deux études médicinales marocaines intégrées.",
        "toxic_banner": "🚨 ALERTE DE SÉCURITÉ ET DE TOXICITÉ",
        "safe_banner": "✅ Aucune alerte de toxicité enregistrée dans les bases marocaines ou PFAF.",
        "chemicals": "Composés chimiques (PubChem)",
        "chem_note": "Les noms des composés chimiques sont conservés sous leur forme scientifique normalisée.",
        "chat_title": "🤖 Assistant Botanique IA (Discuter de cette plante)",
        "chat_welcome": "Posez vos questions sur **{sp}** — usages traditionnels au Maroc, précautions de toxicité, répartition ou composés chimiques.",
        "chat_placeholder": "Posez une question sur cette plante (Français, العربية, Darija, English)...",
        "chat_send": "Envoyer ➔",
        "chat_clear": "🗑️ Effacer",
        "chat_q1": "🌿 Usages traditionnels et médicinaux ?",
        "chat_q2": "⚠️ Cette plante présente-t-elle une toxicité ?",
        "chat_q3": "🗺️ Où pousse-t-elle au Maroc ?",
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
        "saved": "Correction enregistrée ! Merci pour votre contribution 🎉",
        "save_error": "Erreur lors de l’enregistrement : ",
        "ready": "Prêt à analyser",
        "ready_help": "Importez une ou plusieurs photos de plante puis cliquez sur <b>Analyser la plante</b>",
        "footer_disclaimer": "⚠️ Ce modèle peut commettre des erreurs. Veuillez vérifier ses réponses avant de vous y fier."
    },
    "ar": {
        "hero": "نظام التعرّف على النباتات",
        "sub_morocco_750": "نموذج النباتات المغربية (750 نوعاً)",
        "sub_global_4001": "نموذج النباتات العالمية (4,001 نوع)",
        "mode_photo": "📸 التعرّف بالصورة (ذكاء اصطناعي)",
        "mode_search": "🔎 البحث بالاسم المغربي أو العالمي",
        "mode_assistant": "🤖 المساعد النباتي الذكي",
        "asst_hero_title": "🤖 المساعد النباتي الذكي — Morocco Flora AI",
        "asst_hero_sub": "تحدّث معي واسأل عن أي نبتة في المغرب أو العالم، فوائدها الطبية، محاذير سميتها، أو أي موضوع نباتي — مدعوم بقاعدة البيانات والبحث الحي في الإنترنت.",
        "asst_badge_db": "🧬 متصل بقاعدة 750 و 4,001 نبتة",
        "asst_badge_web": "🌐 بحث حي ومباشر في الإنترنت",
        "asst_badge_lang": "🗣️ الدارجة • العربية • Français • English",
        "asst_welcome_title": "👋 مرحباً بك! كيف يمكنني مساعدتك اليوم؟",
        "asst_welcome_body": "يمكنك إلقاء التحية أو سؤالي عن أي نبتة مغربية أو عالمية (حتى لو لم تكن في قاعدة البيانات)، وسأبحث لك وأقدّم إجابة شاملة وموثقة.",
        "asst_sugg_1": "👋 السلام عليكم! شنو تقدر دير معايا فهاد التطبيق؟",
        "asst_sugg_2": "🌿 شنو هي فوائد أزير (إكليل الجبل) ومناطق تواجده في المغرب؟",
        "asst_sugg_3": "🌍 عرّفني بنبتة المورينغا (Moringa oleifera) واستعمالاتها الصحية",
        "asst_sugg_4": "⚠️ شنو هي أشهر النباتات السامة في المغرب اللي خاص نحذرو منها؟",
        "asst_placeholder": "اكتب رسالتك أو سؤالك عن أي نبتة (بالدارجة، العربية، الفرنسية، أو الإنجليزية)...",
        "asst_send": "إرسال ➔",
        "asst_clear": "🔄 محادثة جديدة",
        "asst_thinking": "🌿 جارٍ البحث في قاعدة البيانات النباتية والإنترنت...",
        "asst_sources": "🌐 مصادر البحث من الإنترنت",
        "search_header": "🔎 البحث الذكي بالاسم المغربي أو الاستعمال العلاجي",
        "search_placeholder": "اكتب الاسم بالدارجة (مثل: أزير، فليو، الشيبة، الزعتر، أركان) أو الاسم العلمي أو المرض (مثل: cough, stomach)...",
        "filter_all_morocco_750": "🇲🇦 جميع الأنواع المغربية (750 نوعاً)",
        "filter_all_global_4001": "🌍 جميع الأنواع العالمية (4,001 نوع)",
        "filter_morocco": "🏥 الموثقة في الدراسات الطبية المغربية",
        "search_matches": "الأنواع المطابقة:",
        "search_select": "اختر النبتة لعرض بطاقتها العلمية وصورها وخريطة انتشارها في المغرب:",
        "search_empty": "لم يتم العثور على نتائج مطابقة. جرّب كلمة أخرى (مثل: أزير، الزعتر، Thymus، Mentha، antiseptic).",
        "map_title": "🗺️ خريطة الانتشار الجغرافي للنبتة في المغرب",
        "map_regions_lbl": "المناطق البيئية المرصودة:",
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
        "top5_title": "🎯 أكثر 5 أنواع متوقعة",
        "gradcam_title": "🔍 تفسير قرار الذكاء الاصطناعي (خريطة تركيز Grad-CAM)",
        "gradcam_orig": "الصورة المحلَّلة",
        "gradcam_heat": "مناطق تركيز النموذج (الأوراق / الأزهار)",
        "gradcam_desc": "المناطق الدافئة (الأحمر والأصفر) تُظهر أجزاء النبتة التي اعتمد عليها النموذج لاتخاذ قراره.",
        "ref_gallery": "🖼️ صور مرجعية للمقارنة البصرية (iNaturalist / Wikipedia)",
        "plant_id": "بطاقة هوية النبتة",
        "scientific": "الاسم العلمي",
        "common": "الاسم الشائع",
        "vernacular": "🇲🇦 الاسم بالدارجة المغربية",
        "confidence": "نسبة ثقة التعرف",
        "plant_info": "الملف النباتي والطبي (PFAF)",
        "family": "🌱 العائلة النباتية",
        "med_rating": "⭐ التقييم الطبي (0–5)",
        "edib_rating": "🍽️ التقييم الغذائي (0–5)",
        "range": "🗺️ الموطن الأصلي",
        "properties": "💊 الخصائص والاستعمالات الطبية",
        "morocco_sec": "🇲🇦 السياق الإثنوبوتاني المغربي",
        "sahara_lbl": "🏜️ دراسة أقاليم الصحراء المغربية",
        "covid_lbl": "🏥 الدراسة الوطنية المغربية (كوفيد-19)",
        "not_morocco": "غير مدرجة في الدراستين الطبيتين المغربيتين المدمجتين.",
        "toxic_banner": "🚨 تنبيه السلامة والسمية",
        "safe_banner": "✅ لا توجد تنبيهات سمية مسجلة في السجلات المغربية أو PFAF.",
        "chemicals": "المركبات الكيميائية الفعّالة (PubChem)",
        "chem_note": "تُترك أسماء المركبات الكيميائية بصيغتها العلمية القياسية حفاظاً على دقتها.",
        "chat_title": "🤖 المساعد النباتي الذكي (اسأل عن هذه النبتة)",
        "chat_welcome": "مرحباً! يمكنك سؤالي بالدارجة المغربية أو العربية أو الفرنسية عن نبتة **{sp}** — استعمالاتها التقليدية، محاذير السمية، مناطق تواجدها في المغرب، أو مركباتها الكيميائية.",
        "chat_placeholder": "اكتب سؤالك حول هذه النبتة (بالدارجة، العربية، الفرنسية، أو الإنجليزية)...",
        "chat_send": "إرسال ➔",
        "chat_clear": "🗑️ مسح المحادثة",
        "chat_q1": "🌿 ما هي استعمالاتها التقليدية والطبية؟",
        "chat_q2": "⚠️ هل هذه النبتة سامة أو لها أضرار؟",
        "chat_q3": "🗺️ أين تنمو في المغرب وما مركباتها؟",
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
        "saved": "تم حفظ التصحيح بنجاح! شكراً لمساهمتك في تحسين قاعدة البيانات 🎉",
        "save_error": "خطأ أثناء حفظ الملاحظة: ",
        "ready": "جاهز للتحليل",
        "ready_help": "ارفع صورة أو عدة صور للنبتة من الجهة الجانبية ثم اضغط على <b>تحليل النبتة</b>",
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
  .asst-studio-banner {
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(6, 78, 59, 0.68) 55%, rgba(14, 116, 144, 0.52) 100%);
      border: 1.5px solid rgba(52, 211, 153, 0.42);
      border-radius: 22px;
      padding: 22px 26px;
      margin: 8px 0 18px 0;
      box-shadow: 0 16px 38px rgba(0, 0, 0, 0.38);
  }
  .asst-pill-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
  }
  .asst-status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: rgba(15, 23, 42, 0.82);
      border: 1px solid rgba(74, 222, 128, 0.38);
      color: #a7f3d0;
      border-radius: 999px;
      padding: 5px 13px;
      font-size: 0.80rem;
      font-weight: 700;
  }
  .asst-empty-card {
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.72));
      border: 1px dashed rgba(52, 211, 153, 0.38);
      border-radius: 20px;
      padding: 24px 26px;
      margin: 10px 0 16px 0;
      text-align: center;
  }
  .asst-msg-user-wrap {
      display: flex;
      justify-content: flex-end;
      margin: 12px 0;
  }
  .asst-msg-user {
      max-width: 82%;
      background: linear-gradient(135deg, #065f46, #0f766e);
      border: 1px solid rgba(74, 222, 128, 0.48);
      border-radius: 20px 20px 4px 20px;
      padding: 13px 18px;
      color: #ffffff;
      font-size: 0.97rem;
      line-height: 1.68;
      box-shadow: 0 8px 22px rgba(6, 78, 59, 0.35);
      white-space: pre-wrap;
  }
  [dir="rtl"] .asst-msg-user {
      border-radius: 20px 20px 20px 4px;
  }
  .asst-bot-header {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid rgba(52, 211, 153, 0.35);
      color: #6ee7b7;
      border-radius: 999px;
      padding: 4px 13px;
      font-size: 0.80rem;
      font-weight: 800;
      margin-bottom: 6px;
  }
  div[data-testid="stChatMessage"] {
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.84)) !important;
      border: 1px solid rgba(56, 189, 248, 0.28) !important;
      border-radius: 20px !important;
      padding: 16px 20px !important;
      margin: 10px 0 !important;
      box-shadow: 0 12px 28px rgba(0, 0, 0, 0.32) !important;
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
  .chat-bubble-user {
      background: linear-gradient(135deg, rgba(6, 95, 70, 0.72), rgba(15, 118, 110, 0.55));
      border: 1px solid rgba(52, 211, 153, 0.4);
      border-radius: 16px;
      padding: 11px 16px;
      margin: 8px 0;
      color: #f8fafc;
      font-size: 0.94rem;
      line-height: 1.65;
  }
  .chat-bubble-bot {
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 16px;
      padding: 13px 17px;
      margin: 8px 0;
      color: #e2e8f0;
      font-size: 0.94rem;
      line-height: 1.72;
      white-space: pre-wrap;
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

  .stTabs [data-baseweb="tab-list"] {
      gap: 10px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
      padding-bottom: 6px;
  }
  .stTabs [data-baseweb="tab"] {
      background-color: rgba(30, 41, 59, 0.6);
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 12px;
      padding: 9px 22px;
      color: #cbd5e1;
      font-weight: 700;
      transition: all 0.2s ease !important;
  }
  .stTabs [data-baseweb="tab"]:hover {
      border-color: rgba(74, 222, 128, 0.5) !important;
      color: #ffffff !important;
      transform: translateY(-2px);
  }
  .stTabs [aria-selected="true"] {
      background: linear-gradient(135deg, rgba(22, 163, 74, 0.42), rgba(15, 23, 42, 0.88)) !important;
      border-color: #4ade80 !important;
      color: #ffffff !important;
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
</style>
""", unsafe_allow_html=True)

for k in (
    "top5", "feedback_sent", "img_bytes", "chemicals", "ref_photos",
    "is_ood", "ood_override", "gradcam_pair", "prev_model_key",
    "used_geo_region", "used_fusion_count", "plant_chat_histories",
    "general_chat_history"
):
    if k not in st.session_state:
        if k == "plant_chat_histories":
            st.session_state[k] = {}
        elif k == "general_chat_history":
            st.session_state[k] = []
        else:
            st.session_state[k] = None

top_left, top_mid, top_right = st.columns([2.2, 1.35, 0.95])
with top_left:
    st.markdown(
        '<div class="top-lang-badge">🌿 Morocco Flora AI</div>',
        unsafe_allow_html=True
    )
with top_right:
    language_label = st.selectbox(
        "Language",
        list(LANGUAGES.keys()),
        index=0,
        key="site_language",
        label_visibility="collapsed"
    )

LANG = LANGUAGES[language_label]

with top_mid:
    model_keys = list(MODELS.keys())
    selected_model_key = st.selectbox(
        "Model",
        model_keys,
        index=0,
        format_func=lambda k: MODELS[k][LANG],
        key="active_model_selector",
        label_visibility="collapsed"
    )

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
    return s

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

@st.cache_data(ttl=86400, show_spinner=False)
def translate_botanical_text(value, target):
    if value is None:
        return value
    original = str(value).strip()
    if not original or original in ("—", "nan", "None") or target == "en":
        return original
    try:
        chunks = _split_text_chunks(original, max_len=1300)
        return "\n".join(_google_translate_chunk(c, target) for c in chunks)
    except Exception:
        return original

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
        "native_range", "Native Range", "description"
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
    except Exception:
        grad_model = None
        head_layer = None
    return grad_model, head_layer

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

    grad_model, head_layer = build_gradcam_extractor(model_eff)
    return model_eff, model_cnx, all_species, df, lookup, ref_urls, grad_model, head_layer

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

    grad_model, head_layer = build_gradcam_extractor(model_eff)
    return model_eff, all_species, df, lookup, ref_urls, grad_model, head_layer

if selected_model_key == "morocco_750":
    model_effnet, model_convnext, all_species, species_df, species_lookup, ref_urls_map, gradcam_backbone, gradcam_head = load_morocco_assets()
else:
    model_effnet, all_species, species_df, species_lookup, ref_urls_map, gradcam_backbone, gradcam_head = load_global_assets()
    model_convnext = None

def clean_val(val, default="—"):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "null") else default

def infer_morocco_regions(info: dict, is_morocco_model: bool):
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

    is_present = len(regions) > 0
    return is_present, regions

def apply_geo_prior_reweighting(probs: np.ndarray, region_code: str) -> np.ndarray:
    if not region_code or region_code == "all":
        return probs
    is_ma_model = (selected_model_key == "morocco_750")
    weights = np.ones_like(probs, dtype=np.float32)
    for idx, sp_raw in enumerate(all_species):
        sp_clean = display_sci_name(sp_raw)
        info = species_lookup.get(sp_clean) or species_lookup.get(sp_raw, {})
        _, sp_regions = infer_morocco_regions(info, is_morocco_model=is_ma_model)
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
    is_present, active_regions = infer_morocco_regions(info, is_morocco_model=(selected_model_key == "morocco_750"))

    region_labels = {
        "rif": {"ar": "الريف والشمال", "fr": "Rif & Nord", "en": "Rif & North"},
        "atlantic_plains": {"ar": "السهول الأطلسية والهضاب", "fr": "Plaines Atlantiques", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط والشرق", "fr": "Moyen Atlas & Oriental", "en": "Middle Atlas & East"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة والأطلس الصغير", "fr": "Souss-Massa & Anti-Atlas", "en": "Souss-Massa & Anti-Atlas"},
        "sahara": {"ar": "الأقاليم الجنوبية والصحراء", "fr": "Sahara Marocain", "en": "Moroccan Sahara"},
    }

    def r_style(code):
        if code in active_regions:
            return 'fill="#10b981" fill-opacity="0.72" stroke="#6ee7b7" stroke-width="2"'
        return 'fill="#1e293b" fill-opacity="0.75" stroke="#475569" stroke-width="1.2"'

    svg_map = f"""
    <svg viewBox="0 0 360 360" style="width:100%;max-width:310px;height:auto;display:block;margin:0 auto;filter:drop-shadow(0 8px 18px rgba(0,0,0,0.45));">
      <rect x="0" y="0" width="360" height="360" rx="18" fill="#061224" />
      <path d="M 215,24 L 268,32 L 282,58 L 235,68 L 204,55 Z" {r_style("rif")} />
      <path d="M 204,55 L 235,68 L 222,122 L 168,136 L 178,92 Z" {r_style("atlantic_plains")} />
      <path d="M 235,68 L 282,58 L 315,105 L 275,142 L 222,122 Z" {r_style("middle_atlas")} />
      <path d="M 168,136 L 222,122 L 275,142 L 245,176 L 154,168 Z" {r_style("high_atlas")} />
      <path d="M 154,168 L 245,176 L 218,215 L 132,208 L 142,182 Z" {r_style("souss")} />
      <path d="M 132,208 L 218,215 L 178,262 L 118,332 L 58,332 L 94,256 Z" {r_style("sahara")} />
      <text x="242" y="49" fill="#f8fafc" font-size="9" font-weight="700" text-anchor="middle">Rif</text>
      <text x="272" y="104" fill="#f8fafc" font-size="9" font-weight="700" text-anchor="middle">Moyen Atlas</text>
      <text x="215" y="152" fill="#f8fafc" font-size="9.5" font-weight="800" text-anchor="middle">Haut Atlas</text>
      <text x="178" y="194" fill="#f8fafc" font-size="9" font-weight="700" text-anchor="middle">Souss-Massa</text>
      <text x="135" y="274" fill="#f8fafc" font-size="10" font-weight="800" text-anchor="middle">Sahara</text>
    </svg>
    """

    pills_html = []
    for code, names in region_labels.items():
        cls = "region-pill-active" if code in active_regions else "region-pill-inactive"
        prefix = "✅ " if code in active_regions else "• "
        pills_html.append(f'<span class="{cls}">{prefix}{html.escape(names[lang])}</span>')

    status_note = tr("map_regions_lbl") if is_present else tr("map_not_native")

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🗺️</span>{html.escape(tr("map_title"))}</div>',
        unsafe_allow_html=True,
    )
    mc1, mc2 = st.columns([1.05, 1.45], gap="medium")
    with mc1:
        st.markdown(f'<div class="morocco-map-card">{svg_map}</div>', unsafe_allow_html=True)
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
                logits = tf.matmul(features, gradcam_head.kernel) + gradcam_head.bias
                class_score = logits[:, top_class_idx]
            grads = tape.gradient(class_score, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1).numpy()
            heatmap = np.maximum(heatmap, 0)
            if np.max(heatmap) > 0:
                heatmap /= np.max(heatmap)
        else:
            arr = np.array(resized, dtype=np.float32) / 255.0
            green_focus = np.clip(arr[:, :, 1] - 0.5 * (arr[:, :, 0] + arr[:, :, 2]), 0, 1)
            heatmap = green_focus / (np.max(green_focus) + 1e-8)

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
        blended = 0.662 * probs_cnx + 0.338 * probs_eff
        log_p = np.log(np.clip(blended, 1e-12, 1.0)) / 0.477
        exp_p = np.exp(log_p - np.max(log_p))
        return exp_p / np.sum(exp_p)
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
        is_ood = (raw_max_prob < 0.30) or (norm_entropy > 0.45 and raw_max_prob < 0.45)
    else:
        is_ood = (raw_max_prob < 0.10) or (norm_entropy > 0.85 and raw_max_prob < 0.18)

    final_probs = apply_geo_prior_reweighting(raw_probs, region_code)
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
    info = species_lookup.get(clean_sp) or species_lookup.get(species_raw, {})
    cached_str = clean_val(info.get("pubchem_compounds"), "")
    if cached_str:
        return [c.strip() for c in cached_str.split("|") if c.strip()][:5]
    return get_chemical_compounds(clean_sp)

def _format_species_record_for_llm(info: dict, chemicals: list = None) -> str:
    sci = clean_val(info.get("scientific_name"), "Unknown")
    v_s = clean_val(info.get("moroccan_vernacular_name"), "")
    v_c = clean_val(info.get("covid_vernacular"), "")
    vern_txt = " | ".join(dict.fromkeys([v for v in (v_s, v_c) if v])) or "None recorded"
    ar_n = clean_val(info.get("common_name_ar"), "")
    fr_n = clean_val(info.get("common_name_fr"), "")
    en_n = clean_val(info.get("common_name_en") or info.get("Common Name"), "")
    fam_txt = clean_val(info.get("Family") or info.get("family"), "Unknown")
    med_r = clean_val(info.get("Medicinal Rating"), "N/A")
    edib_r = clean_val(info.get("Edibility Rating"), "N/A")
    range_txt = clean_val(info.get("native_range") or info.get("Native Range"), "Unknown")
    desc_txt = clean_val(info.get("description"), "")
    mor_use = clean_val(info.get("therapeutic_use_morocco"), "")
    mor_part = clean_val(info.get("part_used_morocco"), "")
    mor_prep = clean_val(info.get("preparation_morocco"), "")
    cov_part = clean_val(info.get("covid_part"), "")
    cov_mode = clean_val(info.get("covid_use_mode"), "")
    pfaf_props = clean_val(info.get("Medicinal Properties") or info.get("medicinal_uses"), "")

    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")
    is_toxic = sahara_toxic or covid_toxic or (hazards_raw and hazards_raw.lower() != "none known")

    _, active_regions = infer_morocco_regions(info, is_morocco_model=(selected_model_key == "morocco_750"))
    regions_str = ", ".join(sorted(active_regions)) if active_regions else "Not documented locally"

    if chemicals is None:
        cached_c = clean_val(info.get("pubchem_compounds"), "")
        chemicals = [c.strip() for c in cached_c.split("|") if c.strip()][:5] if cached_c else []
    chems_str = ", ".join(chemicals) if chemicals else "None listed"

    return (
        f"[Database Record: {sci}]\n"
        f"- Common Names: AR={ar_n or '—'} | FR={fr_n or '—'} | EN={en_n or '—'}\n"
        f"- Moroccan Vernacular (Darija): {vern_txt}\n"
        f"- Botanical Family: {fam_txt}\n"
        f"- Ecological Regions in Morocco: {regions_str}\n"
        f"- Native Range: {range_txt}\n"
        f"- Description: {desc_txt[:350]}\n"
        f"- Ratings -> Medicinal: {med_r}/5 | Edibility: {edib_r}/5\n"
        f"- Moroccan Sahara Study -> Part: {mor_part} | Preparation: {mor_prep} | Use: {mor_use}\n"
        f"- Moroccan National Study -> Part: {cov_part} | Mode: {cov_mode}\n"
        f"- PFAF Medicinal Properties: {pfaf_props[:500]}\n"
        f"- Active Chemical Compounds: {chems_str}\n"
        f"- Toxicity Alert Active: {is_toxic} | Known Hazards: {hazards_raw}"
    )

def _find_matching_species_in_query(query: str, max_hits: int = 3) -> list:
    norm_q = _normalize_search_text(query)
    if len(norm_q) < 2:
        return []

    stopwords = {
        "السلام", "عليكم", "مرحبا", "اهلا", "صباح", "مساء", "الخير", "كيف", "حالك",
        "شنو", "ماهي", "ما", "هي", "هو", "فوائد", "نبته", "عشبه", "نبات", "اعشاب",
        "بغيت", "نعرف", "معلومات", "على", "عن", "في", "المغرب", "هل", "توجد", "سامه",
        "what", "are", "the", "benefits", "plant", "herb", "about", "tell", "hello",
        "bonjour", "salut", "quelles", "sont", "plante", "herbe", "maroc", "avec"
    }
    raw_tokens = re.findall(r"[\w\-]{3,}", norm_q)
    tokens = [t for t in raw_tokens if t not in stopwords]

    scored = []
    for _, row in species_df.iterrows():
        sci_norm = _normalize_search_text(row.get("scientific_name", ""))
        vern_norm = _normalize_search_text(
            f"{row.get('moroccan_vernacular_name', '')} {row.get('covid_vernacular', '')} {row.get('common_name_ar', '')}"
        )
        blob = str(row.get("_search_blob", ""))
        score = 0
        if sci_norm and len(sci_norm) >= 5 and sci_norm in norm_q:
            score += 12
        for tok in tokens:
            if tok in sci_norm:
                score += 5
            elif tok in vern_norm:
                score += 6
            elif tok in blob:
                score += 2
        if score >= 5:
            scored.append((score, row.to_dict()))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:max_hits]]

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_live_web_botanical_context(query: str) -> tuple:
    snippets = []
    sources = []
    q_clean = query.strip()[:120]
    if not q_clean:
        return "", []

    for wiki_lang in ("en", "ar"):
        try:
            params = urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": q_clean,
                "srlimit": 2,
                "format": "json",
            })
            url = f"https://{wiki_lang}.wikipedia.org/w/api.php?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "MoroccoFloraAI/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for hit in data.get("query", {}).get("search", [])[:2]:
                title = hit.get("title", "")
                snip = re.sub(r"<[^>]+>", "", hit.get("snippet", "")).strip()
                if title and snip:
                    snippets.append(f"Wikipedia ({wiki_lang.upper()}) - {title}: {snip}")
                    page_url = f"https://{wiki_lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                    sources.append((f"Wikipedia: {title}", page_url))
        except Exception:
            pass

    try:
        q_enc = urllib.parse.quote(q_clean)
        inat_url = f"https://api.inaturalist.org/v1/taxa?q={q_enc}&per_page=2"
        req = urllib.request.Request(inat_url, headers={"User-Agent": "MoroccoFloraAI/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for tax in data.get("results", [])[:2]:
            t_name = tax.get("name", "")
            c_name = tax.get("preferred_common_name", "")
            wiki_sum = tax.get("wikipedia_summary", "")
            if t_name:
                snippets.append(f"iNaturalist Taxon: {t_name} ({c_name}) - {wiki_sum[:260]}")
                if tax.get("wikipedia_url"):
                    sources.append((f"iNaturalist / Wiki: {t_name}", tax["wikipedia_url"]))
    except Exception:
        pass

    return "\n".join(snippets), sources

def _call_llm_with_web_grounding(sys_prompt: str, chat_history: list, user_question: str, use_web_search: bool = True) -> tuple:
    gemini_key = ""
    groq_key = ""
    try:
        gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        groq_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass

    contents = []
    for turn in chat_history[-8:]:
        role = "user" if turn["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": turn["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_question}]})

    if gemini_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={urllib.parse.quote(gemini_key)}"
        attempt_configs = [True, False] if use_web_search else [False]
        for enable_google_tool in attempt_configs:
            try:
                payload = {
                    "systemInstruction": {"parts": [{"text": sys_prompt}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1400},
                }
                if enable_google_tool:
                    payload["tools"] = [{"google_search": {}}]
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=24) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates", [])
                if candidates:
                    cand = candidates[0]
                    parts = cand.get("content", {}).get("parts", [])
                    reply = "".join(p.get("text", "") for p in parts).strip()
                    web_sources = []
                    grounding = cand.get("groundingMetadata", {})
                    for chunk in grounding.get("groundingChunks", []):
                        web_info = chunk.get("web", {})
                        uri = web_info.get("uri", "")
                        title = web_info.get("title", "") or uri
                        if uri:
                            web_sources.append((title, uri))
                    if reply:
                        return reply, web_sources
            except Exception:
                continue

    if groq_key:
        try:
            messages = [{"role": "system", "content": sys_prompt}]
            for turn in chat_history[-8:]:
                messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append({"role": "user", "content": user_question})

            payload = {
                "model": "llama-3.3-70b-versatile",
                "messages": messages,
                "temperature": 0.6,
                "max_tokens": 1400,
            }
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=22) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if choices:
                reply = choices[0].get("message", {}).get("content", "").strip()
                if reply:
                    return reply, []
        except Exception:
            pass

    return "", []

def _build_plant_context_prompt(best_sp: str, info: dict, chemicals: list, lang: str) -> str:
    record_block = _format_species_record_for_llm(info, chemicals)
    return (
        f"You are the Morocco Flora AI Smart Botanical Assistant — an intelligent, warm, conversational botanical expert like Gemini and ChatGPT.\n"
        f"Always reply in the exact language or dialect the user uses (Moroccan Darija, Modern Standard Arabic, French, or English; default UI language: {lang}).\n"
        f"If the user greets you (e.g. 'السلام عليكم', 'مرحبا', 'Bonjour', 'Hello'), respond warmly first before helping them.\n"
        f"Ground your answer primarily in this verified plant record, and use your broader scientific knowledge or web search when helpful:\n\n"
        f"{record_block}\n\n"
        f"STRICT SAFETY GUARDRAILS:\n"
        f"1. Never prescribe medical dosages, diagnose diseases, or encourage internal consumption of any toxic or hazardous plant.\n"
        f"2. If Toxicity Alert Active is True or Known Hazards exist, prominently warn the user about toxicity risks.\n"
        f"3. Remind the user to consult a qualified healthcare professional or botanist before medicinal use."
    )

def _offline_botanical_fallback(best_sp: str, info: dict, chemicals: list, question: str, lang: str) -> str:
    q = question.lower()
    if any(g in q for g in ("سلام", "مرحبا", "اهلا", "bonjour", "salut", "hello", "hi")):
        if lang == "ar":
            return f"وعليكم السلام ورحمة الله وبركاته! 🌿 مرحباً بك في مساعد **Morocco Flora AI**.\nأنا هنا لمساعدتك بخصوص نبتة **{best_sp}** أو أي نبتة أخرى. تفضّل بسؤالي!"
        elif lang == "fr":
            return f"Bonjour et bienvenue sur **Morocco Flora AI** ! 🌿 Je suis prêt à répondre à vos questions sur **{best_sp}** ou toute autre plante."
        return f"Hello and welcome to **Morocco Flora AI**! 🌿 Ask me anything about **{best_sp}** or any other plant."

    v_s = clean_val(info.get("moroccan_vernacular_name"), "")
    v_c = clean_val(info.get("covid_vernacular"), "")
    vern_txt = " | ".join(dict.fromkeys([v for v in (v_s, v_c) if v])) or "—"
    fam_txt = clean_val(info.get("Family") or info.get("family"), "—")
    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")
    is_toxic = sahara_toxic or covid_toxic or (hazards_raw and hazards_raw.lower() != "none known")

    _, active_regions = infer_morocco_regions(info, is_morocco_model=(selected_model_key == "morocco_750"))
    reg_names = {
        "rif": {"ar": "الريف والشمال", "fr": "Rif & Nord", "en": "Rif & North"},
        "atlantic_plains": {"ar": "السهول الأطلسية", "fr": "Plaines Atlantiques", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط والشرق", "fr": "Moyen Atlas & Oriental", "en": "Middle Atlas & East"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة والأطلس الصغير", "fr": "Souss-Massa & Anti-Atlas", "en": "Souss-Massa & Anti-Atlas"},
        "sahara": {"ar": "الصحراء المغربية", "fr": "Sahara Marocain", "en": "Moroccan Sahara"},
    }
    regions_lbl = "، ".join(reg_names[r][lang] for r in reg_names if r in active_regions) or "—"

    props_raw = clean_val(info.get("therapeutic_use_morocco"), "") or clean_val(info.get("Medicinal Properties") or info.get("medicinal_uses"), "—")
    props_tr = translate_botanical_text(props_raw[:550], lang) if props_raw != "—" else "—"
    hazards_tr = translate_botanical_text(hazards_raw, lang) if hazards_raw else ""
    chems_str = ", ".join(chemicals) if chemicals else "—"

    if lang == "ar":
        tox_line = f"🚨 تنبيه سمية: نعم ({hazards_tr or 'مصنفة سامة في الدراسات المغربية'})." if is_toxic else "✅ لم تُسجّل تنبيهات سمية مباشرة في السجلات المدمجة، مع ضرورة الحذر واستشارة مختص."
        return (
            f"🌿 **{best_sp}** | الاسم المغربي: {vern_txt} | العائلة: {fam_txt}\n\n"
            f"* **💊 الاستعمالات المسجلة:** {props_tr}\n"
            f"* **📍 الانتشار بالمغرب:** {regions_lbl}\n"
            f"* **🧪 المركبات الكيميائية:** {chems_str}\n"
            f"* **🛡️ السلامة:** {tox_line}"
        )
    elif lang == "fr":
        tox_line = f"🚨 Alerte toxicité : Oui ({hazards_tr or 'classée toxique dans les études marocaines'})." if is_toxic else "✅ Aucune alerte de toxicité enregistrée dans les bases intégrées."
        return (
            f"🌿 **{best_sp}** | Nom marocain : {vern_txt} | Famille : {fam_txt}\n\n"
            f"* **💊 Usages documentés :** {props_tr}\n"
            f"* **📍 Régions au Maroc :** {regions_lbl}\n"
            f"* **🧪 Composés chimiques :** {chems_str}\n"
            f"* **🛡️ Sécurité :** {tox_line}"
        )
    else:
        tox_line = f"🚨 Toxicity Alert: Yes ({hazards_tr or 'flagged toxic in Moroccan ethnobotanical studies'})." if is_toxic else "✅ No toxicity alerts recorded in integrated databases."
        return (
            f"🌿 **{best_sp}** | Moroccan Name: {vern_txt} | Family: {fam_txt}\n\n"
            f"* **💊 Documented Uses:** {props_tr}\n"
            f"* **📍 Distribution in Morocco:** {regions_lbl}\n"
            f"* **🧪 Chemical Compounds:** {chems_str}\n"
            f"* **🛡️ Safety:** {tox_line}"
        )

def query_botanical_assistant(best_sp_raw: str, chemicals: list, chat_history: list, user_question: str, lang: str) -> str:
    best_sp = display_sci_name(best_sp_raw)
    info = species_lookup.get(best_sp) or species_lookup.get(best_sp_raw, {})
    sys_prompt = _build_plant_context_prompt(best_sp, info, chemicals, lang)
    reply, _ = _call_llm_with_web_grounding(sys_prompt, chat_history, user_question, use_web_search=True)
    if reply:
        return reply
    return _offline_botanical_fallback(best_sp, info, chemicals, user_question, lang)

def query_general_botanical_assistant(chat_history: list, user_question: str, lang: str) -> tuple:
    matched_records = _find_matching_species_in_query(user_question, max_hits=3)
    db_context_blocks = [_format_species_record_for_llm(rec) for rec in matched_records]
    db_context_str = "\n\n".join(db_context_blocks) if db_context_blocks else "No direct match in the local 750/4,001 CSV database for this query."

    live_web_snippets, fallback_sources = _fetch_live_web_botanical_context(user_question)
    web_context_str = live_web_snippets if live_web_snippets else "No pre-fetched web snippets."

    sys_prompt = (
        f"You are **Morocco Flora AI**, an intelligent, articulate, warm, and comprehensive botanical & ethnobotanical AI assistant (similar in conversational quality, depth, and clarity to Gemini and ChatGPT).\n"
        f"LANGUAGE & TONE:\n"
        f"- Always reply in the exact language or dialect the user writes in (Moroccan Darija, Modern Standard Arabic, French, or English; current UI language: {lang}).\n"
        f"- Interact naturally with humans: if the user greets you (e.g., 'السلام عليكم', 'مرحبا', 'صباح الخير', 'Bonjour', 'Hi') or asks how you are or what you can do, respond warmly and naturally first, and explain how you can help them explore plants.\n"
        f"- Give thorough, well-structured, comprehensive answers using clear headings, bullet points, and bold highlights when explaining a plant's identity, habitat, traditional Moroccan uses, medicinal properties, active compounds, and safety precautions.\n\n"
        f"KNOWLEDGE SOURCES:\n"
        f"1. **Local Verified Moroccan & Global Flora Database (750 Moroccan + 4,001 Global species):**\n{db_context_str}\n\n"
        f"2. **Live Web Reference Context & Google Search:**\n{web_context_str}\n"
        f"- If a plant or question is NOT found in the local database above, actively use your Google Search tool and broad botanical knowledge to research it and deliver a rich, accurate, well-organized answer.\n\n"
        f"SAFETY GUARDRAILS:\n"
        f"- Never prescribe medical dosages or diagnose illnesses.\n"
        f"- Highlight any toxicity risks or contraindications clearly and advise consulting a qualified doctor, pharmacist, or botanist before internal medicinal use."
    )

    reply, grounding_sources = _call_llm_with_web_grounding(sys_prompt, chat_history, user_question, use_web_search=True)
    final_sources = grounding_sources if grounding_sources else fallback_sources

    if reply:
        return reply, final_sources

    q_low = user_question.lower()
    if any(g in q_low for g in ("سلام", "مرحبا", "اهلا", "bonjour", "salut", "hello", "hi")):
        if lang == "ar":
            return (
                "وعليكم السلام ورحمة الله وبركاته! 🌿 أهلاً بك في **المساعد النباتي الذكي (Morocco Flora AI)**.\n\n"
                "يسعدني جداً مساعدتك! يمكنك سؤالي عن:\n"
                "* **أي نبتة مغربية أو عالمية** (بالاسم الدارج مثل *أزير، فليو، الشيبة، أركان* أو بالاسم العلمي).\n"
                "* **الاستعمالات التقليدية والطبية** ومناطق انتشار النباتات في المغرب.\n"
                "* **درجة السمية والسلامة** والمركبات الكيميائية الفعّالة.\n\n"
                "تفضّل بطرح سؤالك وسأبحث لك فوراً!",
                []
            )
        elif lang == "fr":
            return (
                "Bonjour et bienvenue sur l'**Assistant Botanique IA (Morocco Flora AI)** ! 🌿\n\n"
                "Je peux vous aider à explorer n'importe quelle plante marocaine ou mondiale, ses usages médicinaux, sa répartition au Maroc et ses précautions de sécurité. Posez-moi votre question !",
                []
            )
        return (
            "Hello and welcome to **Morocco Flora AI**! 🌿\n\n"
            "I can help you explore any Moroccan or global plant, its medicinal properties, regional distribution in Morocco, active compounds, and safety precautions. What would you like to know?",
            []
        )

    if matched_records:
        best_rec = matched_records[0]
        sp_name = display_sci_name(best_rec.get("scientific_name", ""))
        chems = get_plant_chemicals_fast(sp_name)
        return _offline_botanical_fallback(sp_name, best_rec, chems, user_question, lang), final_sources

    if live_web_snippets:
        translated_web = translate_botanical_text(live_web_snippets, lang)
        return f"🌿 **نتائج البحث المعرفي:**\n\n{translated_web}", final_sources

    if lang == "ar":
        return (
            "لم أتمكن من الاتصال بمحرك الذكاء التوليدي حالياً. يُرجى التأكد من إضافة مفتاح `GEMINI_API_KEY` في إعدادات التطبيق (`Secrets`) لتفعيل البحث الذكي الكامل في الإنترنت، أو كتابة اسم النبتة للبحث عنها في قاعدة البيانات.",
            []
        )
    return (
        "Generative AI engine is currently unreachable. Please verify `GEMINI_API_KEY` in Streamlit `Secrets` to enable full conversational & live web search capabilities.",
        []
    )

def render_botanical_chatbot_section(best_sp_raw: str, chemicals: list, page_dir: str, key_prefix: str):
    best_sp = display_sci_name(best_sp_raw)
    chat_key = f"{key_prefix}_{selected_model_key}_{best_sp}"

    if st.session_state.plant_chat_histories is None:
        st.session_state.plant_chat_histories = {}
    if chat_key not in st.session_state.plant_chat_histories:
        st.session_state.plant_chat_histories[chat_key] = []

    history = st.session_state.plant_chat_histories[chat_key]

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🤖</span>{html.escape(tr("chat_title"))}</div>',
        unsafe_allow_html=True,
    )

    welcome_txt = tr("chat_welcome").format(sp=best_sp)
    st.markdown(
        f'<div dir="{page_dir}" class="chat-bubble-bot">{html.escape(welcome_txt).replace("**", "")}</div>',
        unsafe_allow_html=True,
    )

    qc1, qc2, qc3 = st.columns(3, gap="small")
    quick_prompt = None
    with qc1:
        if st.button(tr("chat_q1"), key=f"q1_{chat_key}", use_container_width=True):
            quick_prompt = tr("chat_q1")
    with qc2:
        if st.button(tr("chat_q2"), key=f"q2_{chat_key}", use_container_width=True):
            quick_prompt = tr("chat_q2")
    with qc3:
        if st.button(tr("chat_q3"), key=f"q3_{chat_key}", use_container_width=True):
            quick_prompt = tr("chat_q3")

    if history:
        for msg in history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div dir="{page_dir}" class="chat-bubble-user">🧑 {html.escape(msg["content"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.chat_message("assistant", avatar="🌿"):
                    st.markdown(f'<div dir="{page_dir}">', unsafe_allow_html=True)
                    st.markdown(msg["content"])
                    st.markdown('</div>', unsafe_allow_html=True)

    with st.form(key=f"chat_form_{chat_key}", clear_on_submit=True):
        in_col, btn_col = st.columns([4.2, 1.0], gap="small")
        with in_col:
            user_text = st.text_input(
                "ChatPrompt",
                placeholder=tr("chat_placeholder"),
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button(tr("chat_send"), use_container_width=True)

    active_question = quick_prompt or (user_text.strip() if submitted and user_text.strip() else None)
    if active_question:
        reply = query_botanical_assistant(best_sp_raw, chemicals, history, active_question, LANG)
        history.append({"role": "user", "content": active_question})
        history.append({"role": "assistant", "content": reply})
        st.session_state.plant_chat_histories[chat_key] = history
        st.rerun()

    if history:
        if st.button(tr("chat_clear"), key=f"clr_{chat_key}"):
            st.session_state.plant_chat_histories[chat_key] = []
            st.rerun()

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

@st.cache_resource(show_spinner=False)
def _ensure_arabic_font_files():
    cache_dir = Path("/tmp/morocco_flora_fonts")
    cache_dir.mkdir(parents=True, exist_ok=True)
    reg_target = cache_dir / "Tajawal-Regular.ttf"
    bold_target = cache_dir / "Tajawal-Bold.ttf"

    urls = {
        reg_target: "https://raw.githubusercontent.com/google/fonts/main/ofl/tajawal/Tajawal-Regular.ttf",
        bold_target: "https://raw.githubusercontent.com/google/fonts/main/ofl/tajawal/Tajawal-Bold.ttf",
    }
    for dest, url in urls.items():
        if not dest.exists() or dest.stat().st_size < 20000:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=6) as resp:
                    data = resp.read()
                if len(data) > 20000:
                    dest.write_bytes(data)
            except Exception:
                pass
    return str(reg_target) if reg_target.exists() else "", str(bold_target) if bold_target.exists() else ""

def _load_card_font(size: int, bold: bool = False):
    taj_reg, taj_bold = _ensure_arabic_font_files()
    mpl_ttf_dir = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"

    candidates = []
    if bold:
        if taj_bold:
            candidates.append(taj_bold)
        if taj_reg:
            candidates.append(taj_reg)
        candidates.extend([
            str(mpl_ttf_dir / "DejaVuSans-Bold.ttf"),
            str(mpl_ttf_dir / "DejaVuSans.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ])
    else:
        if taj_reg:
            candidates.append(taj_reg)
        candidates.extend([
            str(mpl_ttf_dir / "DejaVuSans.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ])

    for fp in candidates:
        if fp and Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def _draw_aligned_text(draw: ImageDraw.ImageDraw, x_left: int, x_right: int, y: int, text: str, font, fill: str, is_rtl: bool, shape: bool = True):
    rendered = _shape_text_for_pillow(text) if shape else _strip_emojis_for_card(text)
    if not rendered:
        return
    if is_rtl:
        w = draw.textlength(rendered, font=font)
        draw.text((max(x_left, x_right - w), y), rendered, fill=fill, font=font)
    else:
        draw.text((x_left, y), rendered, fill=fill, font=font)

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
    info = species_lookup.get(best_sp) or species_lookup.get(best_sp_raw, {})

    ar_name = clean_val(info.get("common_name_ar"), "")
    fr_name = clean_val(info.get("common_name_fr"), "")
    en_name = (
        clean_val(info.get("common_name_en"), "")
        or clean_val(info.get("Common Name"), "")
        or clean_val(info.get("common_name"), "")
    )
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

    default_range = "Morocco & Mediterranean Flora" if model_key == "morocco_750" else "—"
    raw_range = clean_val(info.get("native_range"), "") or clean_val(info.get("Native Range"), "") or default_range
    range_txt = translate_botanical_text(raw_range, lang)

    props_raw = clean_val(info.get("therapeutic_use_morocco"), "") or clean_val(info.get("Medicinal Properties") or info.get("medicinal_uses"), "—")
    props_txt = translate_botanical_text(props_raw[:420], lang)

    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")
    is_toxic = sahara_toxic or covid_toxic or (hazards_raw and hazards_raw.lower() != "none known")

    _, active_regions = infer_morocco_regions(info, is_morocco_model=(model_key == "morocco_750"))
    reg_names = {
        "rif": {"ar": "الريف", "fr": "Rif", "en": "Rif"},
        "atlantic_plains": {"ar": "السهول الأطلسية", "fr": "Plaines Atlantiques", "en": "Atlantic Plains"},
        "middle_atlas": {"ar": "الأطلس المتوسط", "fr": "Moyen Atlas", "en": "Middle Atlas"},
        "high_atlas": {"ar": "الأطلس الكبير", "fr": "Haut Atlas", "en": "High Atlas"},
        "souss": {"ar": "سوس ماسة", "fr": "Souss-Massa", "en": "Souss-Massa"},
        "sahara": {"ar": "الصحراء المغربية", "fr": "Sahara", "en": "Sahara"},
    }
    regions_str = " - ".join(reg_names[r][lang] for r in reg_names if r in active_regions) or "—"

    W, H = 1000, 1280
    card = Image.new("RGB", (W, H), "#071120")
    draw = ImageDraw.Draw(card)

    f_title = _load_card_font(32, bold=True)
    f_sub = _load_card_font(20, bold=False)
    f_sci = _load_card_font(28, bold=True)
    f_sec = _load_card_font(21, bold=True)
    f_body = _load_card_font(19, bold=False)
    f_small = _load_card_font(16, bold=False)

    draw.rounded_rectangle([32, 26, W - 32, 134], radius=22, fill="#064e3b", outline="#34d399", width=2)
    _draw_aligned_text(draw, 58, W - 58, 40, "Morocco Flora AI", f_title, "#ffffff", is_rtl=False, shape=False)
    sub_model = _strip_emojis_for_card(MODELS[model_key][lang])
    _draw_aligned_text(draw, 58, W - 58, 86, sub_model, f_sub, "#a7f3d0", is_rtl=is_rtl, shape=True)

    thumb = None
    if plant_img_bytes:
        try:
            thumb = Image.open(_io.BytesIO(plant_img_bytes)).convert("RGB")
        except Exception:
            thumb = None
    if thumb is None and ref_img_url:
        try:
            req = urllib.request.Request(ref_img_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                thumb = Image.open(_io.BytesIO(resp.read())).convert("RGB")
        except Exception:
            thumb = None

    draw.rounded_rectangle([32, 154, W - 32, 434], radius=20, fill="#0f172a", outline="#334155", width=2)
    img_x = (W - 292) if is_rtl else 52
    if thumb is not None:
        thumb_fit = ImageOps.fit(thumb, (240, 240), method=Image.Resampling.LANCZOS)
        card.paste(thumb_fit, (img_x, 174))
    else:
        draw.rounded_rectangle([img_x, 174, img_x + 240, 414], radius=14, fill="#1e293b", outline="#4ade80", width=1)
        draw.text((img_x + 75, 282), "Flora AI", fill="#6ee7b7", font=f_sec)

    info_left = 56 if is_rtl else 318
    info_right = (W - 318) if is_rtl else (W - 56)

    _draw_aligned_text(draw, info_left, info_right, 174, best_sp, f_sci, "#4ade80", is_rtl=is_rtl, shape=False)
    _draw_aligned_text(
        draw, info_left, info_right, 222,
        f"{_strip_emojis_for_card(TEXT[lang]['common'])}: {common_txt}",
        f_body, "#f8fafc", is_rtl=is_rtl, shape=True
    )
    _draw_aligned_text(
        draw, info_left, info_right, 262,
        f"{_strip_emojis_for_card(TEXT[lang]['vernacular'])}: {vern_txt}",
        f_body, "#fde68a", is_rtl=is_rtl, shape=True
    )
    _draw_aligned_text(
        draw, info_left, info_right, 302,
        f"{_strip_emojis_for_card(TEXT[lang]['family'])}: {fam_txt}",
        f_body, "#cbd5e1", is_rtl=is_rtl, shape=True
    )
    rating_line = f"Medicinal: {med_r}/5   |   Edibility: {edib_r}/5"
    if best_prob is not None:
        rating_line += f"   |   Top-1: {best_prob*100:.1f}%"
    _draw_aligned_text(draw, info_left, info_right, 344, rating_line, f_body, "#6ee7b7", is_rtl=is_rtl, shape=False)

    y = 454
    if is_toxic:
        draw.rounded_rectangle([32, y, W - 32, y + 70], radius=16, fill="#7f1d1d", outline="#f87171", width=2)
        _draw_aligned_text(draw, 56, W - 56, y + 20, _strip_emojis_for_card(TEXT[lang]["toxic_banner"]), f_sec, "#fef2f2", is_rtl=is_rtl, shape=True)
    else:
        draw.rounded_rectangle([32, y, W - 32, y + 70], radius=16, fill="#064e3b", outline="#34d399", width=2)
        _draw_aligned_text(draw, 56, W - 56, y + 21, _strip_emojis_for_card(TEXT[lang]["safe_banner"]), f_body, "#a7f3d0", is_rtl=is_rtl, shape=True)

    y = 544
    draw.rounded_rectangle([32, y, W - 32, y + 162], radius=18, fill="#0f172a", outline="#334155", width=2)
    _draw_aligned_text(draw, 56, W - 56, y + 16, _strip_emojis_for_card(TEXT[lang]["map_title"]), f_sec, "#6ee7b7", is_rtl=is_rtl, shape=True)
    _draw_aligned_text(
        draw, 56, W - 56, y + 54,
        f"{_strip_emojis_for_card(TEXT[lang]['map_regions_lbl'])} {regions_str}",
        f_body, "#f1f5f9", is_rtl=is_rtl, shape=True
    )
    wrapped_range = textwrap.wrap(_strip_emojis_for_card(range_txt), width=66)[:2]
    for idx_r, rline in enumerate(wrapped_range):
        _draw_aligned_text(draw, 56, W - 56, y + 92 + idx_r * 28, rline, f_small, "#cbd5e1", is_rtl=is_rtl, shape=True)

    y = 726
    draw.rounded_rectangle([32, y, W - 32, y + 286], radius=18, fill="#0f172a", outline="#334155", width=2)
    _draw_aligned_text(draw, 56, W - 56, y + 16, _strip_emojis_for_card(TEXT[lang]["properties"]), f_sec, "#6ee7b7", is_rtl=is_rtl, shape=True)
    wrapped_props = textwrap.wrap(_strip_emojis_for_card(props_txt), width=64)[:7]
    for idx_p, pline in enumerate(wrapped_props):
        _draw_aligned_text(draw, 56, W - 56, y + 56 + idx_p * 30, pline, f_body, "#f1f5f9", is_rtl=is_rtl, shape=True)

    y = 1032
    draw.rounded_rectangle([32, y, W - 32, y + 136], radius=18, fill="#0f172a", outline="#334155", width=2)
    _draw_aligned_text(draw, 56, W - 56, y + 16, _strip_emojis_for_card(TEXT[lang]["chemicals"]), f_sec, "#38bdf8", is_rtl=is_rtl, shape=True)
    chem_str = "  |  ".join(chemicals[:4]) if chemicals else "—"
    wrapped_chem = textwrap.wrap(chem_str, width=74)[:2]
    for idx_c, cline in enumerate(wrapped_chem):
        _draw_aligned_text(draw, 56, W - 56, y + 54 + idx_c * 28, cline, f_small, "#bae6fd", is_rtl=False, shape=False)

    _draw_aligned_text(draw, 56, W - 56, 1196, _strip_emojis_for_card(TEXT[lang]["footer_disclaimer"]), f_small, "#94a3b8", is_rtl=is_rtl, shape=True)

    png_buf = _io.BytesIO()
    card.save(png_buf, format="PNG")
    pdf_buf = _io.BytesIO()
    card.save(pdf_buf, format="PDF", resolution=150.0)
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

def render_full_botanical_profile(
    best_sp_raw: str,
    best_prob: float,
    page_dir: str,
    chemicals: list,
    plant_img_bytes: bytes = None,
    ref_img_url: str = "",
    key_prefix: str = "photo"
):
    best_sp = display_sci_name(best_sp_raw)
    info = species_lookup.get(best_sp) or species_lookup.get(best_sp_raw, {})

    sahara_doc = is_truthy(info.get("documented_in_morocco_sahara", False)) or (
        is_truthy(info.get("found_in_morocco", False)) and clean_val(info.get("therapeutic_use_morocco"), "") != ""
    )
    sahara_toxic = is_truthy(info.get("is_toxic_morocco_study", False))
    covid_doc = is_truthy(info.get("documented_in_morocco_national_covid", False))
    covid_toxic = is_truthy(info.get("covid_toxic", False))
    hazards_raw = clean_val(info.get("Known Hazards"), "")

    toxic_msgs = []
    if sahara_toxic:
        toxic_msgs.append("• دراسة الصحراء المغربية: مصنفة كنبتة سامة في الاستعمال التقليدي المحلي.")
    if covid_toxic:
        toxic_msgs.append("• الدراسة الوطنية المغربية: ورد تحذير من سميتها.")
    if hazards_raw and hazards_raw.lower() != "none known":
        hazards_tr = translate_botanical_text(hazards_raw, LANG)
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
    else:
        st.markdown(f'<div class="safe-alert-box" dir="{page_dir}">{tr("safe_banner")}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🌿</span>{html.escape(tr("plant_id"))}</div>',
        unsafe_allow_html=True,
    )

    vernacular_parts = []
    if sahara_doc:
        v_s = clean_val(info.get("moroccan_vernacular_name"), "")
        if v_s:
            vernacular_parts.append(f"{v_s} (الصحراء)")
    if covid_doc:
        v_c = clean_val(info.get("covid_vernacular"), "")
        if v_c:
            vernacular_parts.append(f"{v_c} (وطني)")
    vernacular_str = " | ".join(vernacular_parts) if vernacular_parts else "—"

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
    else:
        common_raw = en_name or fr_name or ar_name or "—"
        common_tr = translate_botanical_text(common_raw, LANG) if common_raw != "—" else "—"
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
            st.markdown(
                f'<div dir="{page_dir}" class="plant-info-card">'
                f'<div class="plant-info-title">{tr("confidence")}</div>'
                f'<div class="plant-info-value"><span dir="ltr" style="color:#4ade80;font-weight:800;">{best_prob*100:.1f}%</span></div></div>',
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
        f'<span class="section-mark">🇲🇦</span>{html.escape(tr("morocco_sec"))}</div>',
        unsafe_allow_html=True,
    )
    if sahara_doc or covid_doc:
        m_cols = st.columns(2 if (sahara_doc and covid_doc) else 1, gap="medium")
        col_i = 0
        if sahara_doc:
            s_txt = (
                f"الجزء المستعمل: {clean_val(info.get('part_used_morocco'))}\n"
                f"التحضير: {clean_val(info.get('preparation_morocco'))}\n"
                f"الاستعمال العلاجي: {clean_val(info.get('therapeutic_use_morocco'))}"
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
            c_txt = (
                f"الجزء المستعمل: {clean_val(info.get('covid_part'))}\n"
                f"طريقة الاستعمال: {clean_val(info.get('covid_use_mode'))}\n"
                f"عدد الاستشهادات: {clean_val(info.get('covid_ntc'))}"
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

    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">📋</span>{html.escape(tr("plant_info"))}</div>',
        unsafe_allow_html=True,
    )
    med_r = clean_val(info.get("Medicinal Rating"))
    edib_r = clean_val(info.get("Edibility Rating"))
    default_range = "Morocco & Mediterranean / North African Flora" if selected_model_key == "morocco_750" else "—"
    raw_range = clean_val(info.get("native_range"), "") or clean_val(info.get("Native Range"), "") or default_range
    range_val = translate_botanical_text(raw_range, LANG)
    props_val = translate_botanical_text(clean_val(info.get("Medicinal Properties") or info.get("medicinal_uses")), LANG)

    p_c1, p_c2 = st.columns(2, gap="medium")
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
    with p_c2:
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("med_rating")} &bull; {tr("edib_rating")}</div>'
            f'<div class="plant-info-value" dir="ltr">Medicinal: {html.escape(med_r)} / 5  |  Edibility: {html.escape(edib_r)} / 5</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div dir="{page_dir}" class="plant-info-card">'
            f'<div class="plant-info-title">{tr("properties")}</div>'
            f'<div class="plant-info-value">{html.escape(props_val[:1800])}</div></div>',
            unsafe_allow_html=True,
        )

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

    render_botanical_chatbot_section(best_sp_raw, chemicals, page_dir, key_prefix)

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
            key=f"dl_png_{key_prefix}_{safe_slug}",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            label=tr("export_pdf"),
            data=pdf_bytes,
            file_name=f"{safe_slug}_card.pdf",
            mime="application/pdf",
            key=f"dl_pdf_{key_prefix}_{safe_slug}",
            use_container_width=True,
        )

page_dir = "rtl" if LANG == "ar" else "ltr"
active_sub = tr("sub_morocco_750") if selected_model_key == "morocco_750" else tr("sub_global_4001")

st.markdown(f"""
<div class="hero-box" dir="{page_dir}">
  <h1 style="margin:0 0 6px 0;font-size:2.1rem;font-weight:800;color:white;text-shadow:0 2px 10px rgba(0,0,0,0.25);">🌿 {tr('hero')}</h1>
  <p style="margin:0;font-size:1.05rem;font-weight:600;color:#a7f3d0;">{active_sub}</p>
</div>
""", unsafe_allow_html=True)

mode_photo_tab, mode_search_tab, mode_assistant_tab = st.tabs([
    tr("mode_photo"),
    tr("mode_search"),
    tr("mode_assistant"),
])

with mode_photo_tab:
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
        selected_geo_region = st.selectbox(
            "GeoPriorRegion",
            list(GEO_OPTIONS.keys()),
            index=0,
            format_func=lambda k: GEO_OPTIONS[k],
            key="geo_prior_region_select",
            label_visibility="collapsed",
        )

        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button(tr("analyse"), key="analyse_btn", width="stretch"):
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
                for idx, (sp_raw, prob) in enumerate(top5):
                    fill_cls = "bar-fill-top" if idx == 0 else "bar-fill-sub"
                    width_pct = max(prob * 100.0, 2.5)
                    sp_lbl = display_sci_name(sp_raw)
                    bars_parts.append(
                        f'<div class="bar-wrap">'
                        f'<div class="bar-header"><span dir="ltr"><i>{html.escape(sp_lbl)}</i></span><span dir="ltr" style="color:#4ade80;">{prob*100:.1f}%</span></div>'
                        f'<div class="bar-track"><div class="{fill_cls}" style="width:{width_pct:.1f}%"></div></div>'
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
                                f'<div class="ref-caption" dir="ltr"><i>{html.escape(sp_lbl)}</i> ({prob*100:.1f}%)</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                top_ref_url = ref_photos[0][2] if ref_photos else ""
                render_full_botanical_profile(
                    best_sp_raw,
                    best_prob,
                    page_dir,
                    st.session_state.chemicals or [],
                    plant_img_bytes=st.session_state.img_bytes,
                    ref_img_url=top_ref_url,
                    key_prefix="photo",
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

with mode_search_tab:
    st.markdown(
        f'<div dir="{page_dir}" class="plant-section-heading">'
        f'<span class="section-mark">🔎</span>{html.escape(tr("search_header"))}</div>',
        unsafe_allow_html=True,
    )

    all_scope_label = tr("filter_all_morocco_750") if selected_model_key == "morocco_750" else tr("filter_all_global_4001")

    sc1, sc2 = st.columns([2.4, 1.0], gap="medium")
    with sc1:
        search_query = st.text_input(
            "Search",
            placeholder=tr("search_placeholder"),
            key="reverse_search_query",
            label_visibility="collapsed"
        )
    with sc2:
        scope_opt = st.selectbox(
            "Scope",
            [all_scope_label, tr("filter_morocco")],
            index=0,
            key="reverse_search_scope",
            label_visibility="collapsed"
        )

    filtered_df = species_df.copy()
    if scope_opt == tr("filter_morocco"):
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

    if len(filtered_df) == 0:
        st.info(tr("search_empty"))
    else:
        st.markdown(
            f'<div dir="{page_dir}" style="font-size:0.9rem;color:#6ee7b7;font-weight:700;margin:8px 0;">'
            f'{html.escape(tr("search_matches"))} <span dir="ltr">{len(filtered_df)}</span></div>',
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
                lbl = f"{sp_name}  —  🇲🇦 {vern} ({ar_common})"
            elif vern:
                lbl = f"{sp_name}  —  🇲🇦 {vern}"
            elif ar_common:
                lbl = f"{sp_name}  —  {ar_common}"
            else:
                lbl = sp_name
            display_options.append(lbl)
            label_to_sp[lbl] = sp_name

        st.markdown(f'<div dir="{page_dir}" style="font-size:0.92rem;color:#cbd5e1;margin-bottom:4px;">{html.escape(tr("search_select"))}</div>', unsafe_allow_html=True)
        chosen_label = st.selectbox(
            "Select Species",
            display_options,
            key="reverse_search_selected_sp",
            label_visibility="collapsed"
        )

        selected_sp = label_to_sp[chosen_label]
        ref_url_single = get_reference_photo_url(selected_sp)
        if ref_url_single:
            _, img_mid, _ = st.columns([1, 1.4, 1])
            with img_mid:
                st.markdown(
                    f'<div class="ref-card">'
                    f'<img src="{html.escape(ref_url_single)}" style="height:230px;" alt="{html.escape(selected_sp)}"/>'
                    f'<div class="ref-caption" dir="ltr"><i>{html.escape(selected_sp)}</i> (iNaturalist / Wikipedia Reference)</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        chems_single = get_plant_chemicals_fast(selected_sp)
        render_full_botanical_profile(
            selected_sp,
            None,
            page_dir,
            chems_single,
            plant_img_bytes=None,
            ref_img_url=ref_url_single,
            key_prefix="search",
        )

with mode_assistant_tab:
    st.markdown(
        f'<div dir="{page_dir}" class="asst-studio-banner">'
        f'<div style="font-size:1.35rem;font-weight:800;color:#ffffff;margin-bottom:6px;">{html.escape(tr("asst_hero_title"))}</div>'
        f'<div style="font-size:0.96rem;color:#cbd5e1;line-height:1.65;">{html.escape(tr("asst_hero_sub"))}</div>'
        f'<div class="asst-pill-row">'
        f'<span class="asst-status-pill">{html.escape(tr("asst_badge_db"))}</span>'
        f'<span class="asst-status-pill">{html.escape(tr("asst_badge_web"))}</span>'
        f'<span class="asst-status-pill">{html.escape(tr("asst_badge_lang"))}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.general_chat_history is None:
        st.session_state.general_chat_history = []
    gen_history = st.session_state.general_chat_history

    selected_starter = None
    if not gen_history:
        st.markdown(
            f'<div dir="{page_dir}" class="asst-empty-card">'
            f'<div style="font-size:1.22rem;font-weight:800;color:#6ee7b7;margin-bottom:6px;">{html.escape(tr("asst_welcome_title"))}</div>'
            f'<div style="font-size:0.94rem;color:#cbd5e1;max-width:740px;margin:0 auto;line-height:1.68;">{html.escape(tr("asst_welcome_body"))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        sg1, sg2 = st.columns(2, gap="medium")
        with sg1:
            if st.button(tr("asst_sugg_1"), key="asst_starter_1", use_container_width=True):
                selected_starter = tr("asst_sugg_1")
            if st.button(tr("asst_sugg_3"), key="asst_starter_3", use_container_width=True):
                selected_starter = tr("asst_sugg_3")
        with sg2:
            if st.button(tr("asst_sugg_2"), key="asst_starter_2", use_container_width=True):
                selected_starter = tr("asst_sugg_2")
            if st.button(tr("asst_sugg_4"), key="asst_starter_4", use_container_width=True):
                selected_starter = tr("asst_sugg_4")
    else:
        for turn in gen_history:
            if turn["role"] == "user":
                st.markdown(
                    f'<div dir="{page_dir}" class="asst-msg-user-wrap">'
                    f'<div class="asst-msg-user">🧑‍💻 {html.escape(turn["content"])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.chat_message("assistant", avatar="🌿"):
                    st.markdown(
                        f'<div dir="{page_dir}" class="asst-bot-header">✨ Morocco Flora AI</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f'<div dir="{page_dir}">', unsafe_allow_html=True)
                    st.markdown(turn["content"])
                    sources = turn.get("sources") or []
                    if sources:
                        unique_links = []
                        seen_urls = set()
                        for s_title, s_url in sources:
                            if s_url and s_url not in seen_urls:
                                seen_urls.add(s_url)
                                unique_links.append(f"[{s_title}]({s_url})")
                            if len(unique_links) >= 4:
                                break
                        if unique_links:
                            st.markdown(f"**{tr('asst_sources')}:** " + "  •  ".join(unique_links))
                    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.form(key="general_assistant_form", clear_on_submit=True):
        inp_col, send_col = st.columns([4.4, 1.0], gap="small")
        with inp_col:
            gen_user_input = st.text_input(
                "GeneralAssistantPrompt",
                placeholder=tr("asst_placeholder"),
                label_visibility="collapsed",
            )
        with send_col:
            gen_submitted = st.form_submit_button(tr("asst_send"), use_container_width=True)

    if gen_history:
        _, clr_col, _ = st.columns([1.6, 1.0, 1.6])
        with clr_col:
            if st.button(tr("asst_clear"), key="clear_general_assistant", use_container_width=True):
                st.session_state.general_chat_history = []
                st.rerun()

    final_gen_prompt = selected_starter or (gen_user_input.strip() if gen_submitted and gen_user_input.strip() else None)
    if final_gen_prompt:
        with st.spinner(tr("asst_thinking")):
            asst_reply, asst_sources = query_general_botanical_assistant(gen_history, final_gen_prompt, LANG)
        gen_history.append({"role": "user", "content": final_gen_prompt})
        gen_history.append({"role": "assistant", "content": asst_reply, "sources": asst_sources})
        st.session_state.general_chat_history = gen_history
        st.rerun()

st.markdown(
    f'<div dir="{page_dir}" style="text-align:center;font-size:.86rem;color:#94a3b8;margin-top:36px;'
    f'border-top:1px solid rgba(255,255,255,0.08);padding-top:16px;">'
    f'{tr("footer_disclaimer")}'
    f'</div>',
    unsafe_allow_html=True,
)
