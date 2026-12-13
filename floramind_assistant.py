import os
import re
import json
import html
import urllib.request
import urllib.error
import urllib.parse
import pandas as pd
import streamlit as st

ASSISTANT_TEXT = {
    "ar": {
        "tab_label": "🤖 المساعد النباتي الذكي (FloraMind)",
        "plant_chat_title": "🤖 اسأل FloraMind AI عن هذه النبتة",
        "plant_chat_sub": "اسأل بالدارجة المغربية، العربية، الفرنسية أو الإنجليزية عن فوائدها، مركباتها، طريقة تحضيرها أو محاذير استعمالها.",
        "general_title": "🌿 FloraMind AI — المساعد الذكي المتخصص في عالم النباتات",
        "general_sub": "اسأل عن أي نبتة مغربية أو عالمية، أعشاب طبية، مركبات فعالة، أو قارن بين النباتات. إجابات علمية مفصلة ومتكاملة.",
        "input_placeholder": "اكتب سؤالك حول النباتات هنا (مثال: ما هي فوائد أزير وطريقة تحضيره؟)...",
        "clear_btn": "🗑️ مسح المحادثة",
        "thinking": "🌿 جارٍ صياغة الإجابة العلمية...",
        "no_api_warn": "⚠️ لم يتم العثور على مفتاح API (`GEMINI_API_KEY` أو `GROQ_API_KEY`) في إعدادات Streamlit Secrets.",
        "api_err": "⚠️ تعذر الاتصال بخادم الذكاء الاصطناعي حالياً.",
        "q1_plant": "💊 ما هي الفوائد الطبية والاستعمالات التقليدية لهذه النبتة؟",
        "q2_plant": "🧪 ما هي أهم مركباتها الكيميائية الفعالة؟",
        "q3_plant": "⚠️ هل لها أضرار جانبية أو موانع استعمال؟",
        "q4_plant": "🫖 ما هي الطريقة الصحيحة لتحضيرها واستعمالها؟",
        "q1_gen": "🌿 ما الفرق بين الشيح والشيبة من حيث الفوائد والسمية؟",
        "q2_gen": "🇲🇦 ما هي أشهر النباتات الطبية المتوطنة في المغرب؟",
        "q3_gen": "🧪 ما هي المركبات الفعالة في الزعتر المغربي (Thymus)؟",
        "out_of_scope": "عذراً، أنا **FloraMind AI**، مساعد ذكي متخصص حصرياً في عالم النباتات، الأعشاب الطبية، الفلورا المغربية، واستعمالاتها العلمية والتقليدية. يسعدني جداً مساعدتك في أي سؤال حول النباتات!"
    },
    "fr": {
        "tab_label": "🤖 Assistant Botanique (FloraMind)",
        "plant_chat_title": "🤖 Interroger FloraMind AI sur cette plante",
        "plant_chat_sub": "Posez vos questions sur ses bienfaits, composés chimiques, modes de préparation ou précautions d'emploi.",
        "general_title": "🌿 FloraMind AI — Assistant Spécialisé en Botanique & Phytothérapie",
        "general_sub": "Posez toute question sur les plantes marocaines ou mondiales, leurs usages médicinaux et leurs principes actifs.",
        "input_placeholder": "Posez votre question sur les plantes ici (ex. Quels sont les bienfaits du romarin ?)...",
        "clear_btn": "🗑️ Effacer la discussion",
        "thinking": "🌿 Rédaction de la réponse botanique...",
        "no_api_warn": "⚠️ Aucune clé API (`GEMINI_API_KEY` ou `GROQ_API_KEY`) détectée dans Streamlit Secrets.",
        "api_err": "⚠️ Impossible de joindre le serveur IA pour le moment.",
        "q1_plant": "💊 Quels sont les bienfaits médicinaux de cette plante ?",
        "q2_plant": "🧪 Quels sont ses principaux composés chimiques actifs ?",
        "q3_plant": "⚠️ Existe-t-il des risques de toxicité ou contre-indications ?",
        "q4_plant": "🫖 Comment préparer et utiliser cette plante correctement ?",
        "q1_gen": "🌿 Quelle est la différence entre l'armoise blanche et l'absinthe ?",
        "q2_gen": "🇲🇦 Quelles sont les plantes médicinales endémiques du Maroc ?",
        "q3_gen": "🧪 Quels sont les composés actifs du thym marocain ?",
        "out_of_scope": "Désolé, je suis **FloraMind AI**, un assistant spécialisé exclusivement dans les plantes, la botanique, la flore marocaine et la phytothérapie. N'hésitez pas à me poser toute question liée au monde végétal !"
    },
    "en": {
        "tab_label": "🤖 Botanical Assistant (FloraMind)",
        "plant_chat_title": "🤖 Ask FloraMind AI About This Plant",
        "plant_chat_sub": "Ask about its medicinal benefits, active phytochemicals, preparation methods, or safety precautions.",
        "general_title": "🌿 FloraMind AI — Specialized Botanical & Phytotherapy Assistant",
        "general_sub": "Ask about any Moroccan or global plant, medicinal herbs, active compounds, or botanical comparisons.",
        "input_placeholder": "Ask your plant-related question here (e.g., What are the benefits of rosemary?)...",
        "clear_btn": "🗑️ Clear Chat",
        "thinking": "🌿 Generating detailed botanical response...",
        "no_api_warn": "⚠️ No API key (`GEMINI_API_KEY` or `GROQ_API_KEY`) found in Streamlit Secrets.",
        "api_err": "⚠️ Could not reach the AI service right now.",
        "q1_plant": "💊 What are the medicinal benefits and traditional uses of this plant?",
        "q2_plant": "🧪 What are its main active chemical compounds?",
        "q3_plant": "⚠️ Are there any toxicity risks or contraindications?",
        "q4_plant": "🫖 What is the proper way to prepare and use this plant?",
        "q1_gen": "🌿 What is the difference between Artemisia herba-alba and Artemisia absinthium?",
        "q2_gen": "🇲🇦 What are the most famous medicinal plants native to Morocco?",
        "q3_gen": "🧪 What are the active compounds in Moroccan thyme?",
        "out_of_scope": "Sorry, I am **FloraMind AI**, an AI assistant specialized exclusively in plants, botany, Moroccan flora, and phytotherapy. I would be happy to help with any plant-related question!"
    }
}

def get_assistant_tab_label(lang: str) -> str:
    return ASSISTANT_TEXT.get(lang, ASSISTANT_TEXT["en"])["tab_label"]

def _t(lang: str, key: str) -> str:
    return ASSISTANT_TEXT.get(lang, ASSISTANT_TEXT["en"]).get(key, ASSISTANT_TEXT["en"].get(key, key))

def _clean_field(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null", "—", "-"):
        return ""
    return s

def _normalize_query(text: str) -> str:
    s = str(text or "").lower().strip()
    s = re.sub(r"[أإآ]", "ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي")
    return s

def _format_plant_record(info: dict) -> str:
