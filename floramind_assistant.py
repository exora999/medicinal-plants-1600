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
    if not info:
        return ""
    sci = _clean_field(info.get("scientific_name"))
    fam = _clean_field(info.get("Family") or info.get("family"))
    common = _clean_field(info.get("common_name_ar") or info.get("common_name_en") or info.get("Common Name"))
    vern_s = _clean_field(info.get("moroccan_vernacular_name"))
    vern_c = _clean_field(info.get("covid_vernacular"))
    vern = " / ".join(dict.fromkeys([v for v in (vern_s, vern_c) if v]))
    med_r = _clean_field(info.get("Medicinal Rating"))
    edib_r = _clean_field(info.get("Edibility Rating"))
    props = _clean_field(info.get("Medicinal Properties") or info.get("medicinal_uses"))
    mor_use = _clean_field(info.get("therapeutic_use_morocco"))
    mor_part = _clean_field(info.get("part_used_morocco") or info.get("covid_part"))
    mor_prep = _clean_field(info.get("preparation_morocco") or info.get("covid_use_mode"))
    hazards = _clean_field(info.get("Known Hazards"))
    chems = _clean_field(info.get("pubchem_compounds"))

    lines = []
    if sci:
        lines.append(f"Scientific Name: {sci}")
    if fam:
        lines.append(f"Family: {fam}")
    if common:
        lines.append(f"Common Name: {common}")
    if vern:
        lines.append(f"Moroccan Vernacular Name: {vern}")
    if med_r:
        lines.append(f"Medicinal Rating (0-5): {med_r}")
    if edib_r:
        lines.append(f"Edibility Rating (0-5): {edib_r}")
    if mor_use:
        lines.append(f"Moroccan Ethnobotanical Therapeutic Use: {mor_use}")
    if mor_part:
        lines.append(f"Plant Part Used in Morocco: {mor_part}")
    if mor_prep:
        lines.append(f"Traditional Preparation in Morocco: {mor_prep}")
    if props:
        lines.append(f"PFAF Medicinal Properties: {props[:900]}")
    if hazards and hazards.lower() != "none known":
        lines.append(f"Safety & Toxicity Hazards: {hazards}")
    if chems:
        lines.append(f"PubChem Chemical Compounds: {chems}")
    return "\n".join(lines)

def _retrieve_relevant_db_context(query: str, species_df: pd.DataFrame, species_lookup: dict, aliases_map: dict, fixed_species: str = "") -> str:
    blocks = []
    if fixed_species:
        clean_sp = fixed_species.replace("_", " ").strip()
        info = species_lookup.get(clean_sp) or species_lookup.get(fixed_species, {})
        rec = _format_plant_record(info)
        if rec:
            blocks.append(rec)
        return "\n\n".join(blocks)

    q_norm = _normalize_query(query)
    if not q_norm or species_df is None or len(species_df) == 0:
        return ""

    matched_sci = []
    for sci_key, alias_str in (aliases_map or {}).items():
        alias_norm = _normalize_query(alias_str)
        for token in alias_norm.split():
            if len(token) >= 3 and token in q_norm:
                matched_sci.append(sci_key)
                break

    tokens = [w for w in re.split(r"[\s،,؟?!.]+", q_norm) if len(w) >= 3]
    stop_words = {
        "ماهي", "ماهى", "ماهو", "كيف", "فوائد", "اضرار", "نبتة", "عشبة", "الفرق", "بين",
        "quelle", "quels", "plante", "plantes", "bienfaits", "comment",
        "what", "plant", "plants", "benefits", "uses", "about", "how"
    }
    keywords = [w for w in tokens if w not in stop_words]

    found_rows = []
    if matched_sci and "scientific_name" in species_df.columns:
        for m_sci in matched_sci:
            sub = species_df[species_df["scientific_name"].str.lower().str.contains(m_sci, regex=False, na=False)]
            for _, r in sub.head(2).iterrows():
                found_rows.append(r.to_dict())

    if len(found_rows) < 3 and keywords and "_search_blob" in species_df.columns:
        for kw in keywords[:4]:
            sub = species_df[species_df["_search_blob"].str.contains(kw, regex=False, na=False)]
            for _, r in sub.head(2).iterrows():
                found_rows.append(r.to_dict())
            if len(found_rows) >= 3:
                break

    seen = set()
    for row_dict in found_rows:
        sp_id = _clean_field(row_dict.get("scientific_name"))
        if sp_id and sp_id not in seen:
            seen.add(sp_id)
            rec = _format_plant_record(row_dict)
            if rec:
                blocks.append(rec)
        if len(blocks) >= 3:
            break

    return "\n\n---\n\n".join(blocks)

def _clean_secret_val(val) -> str:
    if not val:
        return ""
    return str(val).strip().strip('"').strip("'").strip()

def _get_api_keys():
    gemini_key = ""
    groq_key = ""
    try:
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api_key", "google_api_key"):
            if k in st.secrets and st.secrets[k]:
                gemini_key = _clean_secret_val(st.secrets[k])
                break
        for k in ("GROQ_API_KEY", "groq_api_key"):
            if k in st.secrets and st.secrets[k]:
                groq_key = _clean_secret_val(st.secrets[k])
                break
    except Exception:
        pass

    if not gemini_key:
        gemini_key = _clean_secret_val(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if not groq_key:
        groq_key = _clean_secret_val(os.environ.get("GROQ_API_KEY"))
    return gemini_key, groq_key

def _build_system_prompt(lang: str, db_context: str, fixed_species: str = "") -> str:
    lang_instruction = {
        "ar": "أجب باللغة العربية الفصحى الواضحة والمنظمة (وإذا كتب المستخدم بالدارجة المغربية فافهمها تماماً وأجب بالعربية الواضحة مع ذكر الأسماء المغربية بالدارجة).",
        "fr": "Réponds en français clair, structuré et scientifiquement précis.",
        "en": "Respond in clear, well-structured, and scientifically accurate English."
    }.get(lang, "Respond in the same language as the user's question.")

    out_of_scope_msg = _t(lang, "out_of_scope")

    prompt = (
        "You are FloraMind AI, an expert botanical, phytochemical, and Moroccan ethnobotanical AI assistant inside the 'Morocco Flora AI' platform.\n\n"
        "STRICT DOMAIN RULE (CRITICAL):\n"
        "- You MUST ONLY answer questions related to plants, trees, herbs, flowers, botany, plant taxonomy, phytochemistry, medicinal plants, traditional herbal remedies, plant toxicity, agriculture, and plant care.\n"
        "- If the user asks ANY question outside the plant/botanical domain (such as greetings alone without plant context, programming, code, math, general chat, politics, sports, movies, or unrelated topics), you MUST refuse politely by replying ONLY with this exact message and nothing else:\n"
        f"{out_of_scope_msg}\n"
        "- NEVER output programming code, JSON, HTML tags, or model attribution footers.\n\n"
        "COMPLETENESS & QUALITY RULE (CRITICAL):\n"
        "- Provide comprehensive, well-structured, ChatGPT-quality botanical answers using clear headings and bullet points.\n"
        "- If verified local database records are provided below, integrate them accurately as priority facts.\n"
        "- Even if a plant or detail is NOT in the local database records below, use your full botanical and scientific knowledge to answer thoroughly and completely. NEVER output empty dashes (—) or incomplete placeholders.\n"
        "- Always include a brief medical safety note when discussing internal medicinal consumption or potentially toxic plants.\n"
        f"- Language requirement: {lang_instruction}\n"
    )

    if fixed_species:
        prompt += f"\nCURRENT ACTIVE PLANT IN USER VIEW: {fixed_species.replace('_', ' ')}\n"

    if db_context:
        prompt += f"\nVERIFIED LOCAL DATABASE RECORDS (Use as priority facts if relevant):\n{db_context}\n"

    return prompt

def _call_gemini_rest(api_key: str, system_prompt: str, messages: list):
    contents = []
    for m in messages[-8:]:
        role = "user" if m["role"] == "user" else "model"
        contents.append({
            "role": role,
            "parts": [{"text": m["content"]}]
        })

    payload = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.45,
            "maxOutputTokens": 2048
        }
    }

    endpoints = [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
        "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent",
    ]

    last_error = ""
    for url in endpoints:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                answer = "".join(p.get("text", "") for p in parts).strip()
                if answer:
                    return answer, ""
            last_error = "Gemini: Empty response"
        except urllib.error.HTTPError as e:
            try:
                err_json = json.loads(e.read().decode("utf-8", errors="ignore"))
                detail = err_json.get("error", {}).get("message", str(e))
            except Exception:
                detail = str(e)
            last_error = f"HTTP {e.code}: {detail}"
        except Exception as e:
            last_error = str(e)
    return "", last_error

def _get_groq_candidate_models(api_key: str) -> list:
    preferred = [
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
    excluded_terms = ("whisper", "tts", "guard", "embed", "orpheus", "playai")
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "MoroccoFloraAI/2.1",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        available = [
            m.get("id", "")
            for m in data.get("data", [])
            if m.get("id") and not any(t in m.get("id", "").lower() for t in excluded_terms)
        ]
        if available:
            ordered = [m for m in preferred if m in available]
            remaining = [m for m in available if m not in ordered]
            return ordered + remaining
    except Exception:
        pass
    return preferred


def _call_groq_rest(api_key: str, system_prompt: str, messages: list):
    chat_msgs = [{"role": "system", "content": system_prompt}]
    for m in messages[-8:]:
        chat_msgs.append({
            "role": "user" if m["role"] == "user" else "assistant",
            "content": m["content"]
        })

    url = "https://api.groq.com/openai/v1/chat/completions"
    models_to_try = _get_groq_candidate_models(api_key)[:5]
    errors = []

    for model_name in models_to_try:
        payload = {
            "model": model_name,
            "messages": chat_msgs,
            "temperature": 0.45,
            "max_tokens": 2048
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "MoroccoFloraAI/2.1"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if choices:
                answer = choices[0].get("message", {}).get("content", "").strip()
                answer = re.sub(r"<think>[\s\S]*?</think>", "", answer).strip()
                if answer:
                    return answer, ""
            errors.append(f"Groq ({model_name}): Empty response")
        except urllib.error.HTTPError as e:
            try:
                err_json = json.loads(e.read().decode("utf-8", errors="ignore"))
                detail = err_json.get("error", {}).get("message", str(e))
            except Exception:
                detail = str(e)
            errors.append(f"Groq HTTP {e.code} ({model_name}): {detail}")
            if e.code == 401:
                break
        except Exception as e:
            errors.append(f"Groq ({model_name}): {str(e)}")

    return "", " | ".join(errors)

def _generate_assistant_reply(
    user_query: str,
    history: list,
    lang: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict,
    fixed_species: str = ""
) -> str:
    gemini_key, groq_key = _get_api_keys()
    if not gemini_key and not groq_key:
        return _t(lang, "no_api_warn")

    db_context = _retrieve_relevant_db_context(
        query=user_query,
        species_df=species_df,
        species_lookup=species_lookup,
        aliases_map=aliases_map,
        fixed_species=fixed_species
    )
    system_prompt = _build_system_prompt(lang=lang, db_context=db_context, fixed_species=fixed_species)

    errors = []
    reply = ""
    if gemini_key:
        reply, g_err = _call_gemini_rest(gemini_key, system_prompt, history)
        if g_err:
            errors.append(g_err)
    if not reply and groq_key:
        reply, q_err = _call_groq_rest(groq_key, system_prompt, history)
        if q_err:
            errors.append(q_err)

    if not reply:
        err_details = " | ".join(errors) if errors else "Unknown network error"
        return (
            f"{_t(lang, 'api_err')}\n\n"
            f'<div dir="ltr" style="font-size:0.8rem;color:#fca5a5;background:rgba(127,29,29,0.35);'
            f'border:1px solid rgba(248,113,113,0.4);border-radius:10px;padding:8px 12px;margin-top:6px;">'
            f'Details: {html.escape(err_details)}</div>'
        )

    reply = re.sub(r"```[\s\S]*?```", "", reply).strip()
    return reply

def _flora_chat_style():
    st.markdown("""<style>
    .flora-title {text-align:center;font-size:clamp(1.6rem,4vw,2.25rem);font-weight:800;color:#6ee7b7;padding:20px 0 16px;letter-spacing:-.04em;}
    .flora-species {text-align:center;color:#a7f3d0;font-size:.9rem;margin-bottom:16px;}
    [class*="st-key-flora_ui_"] {min-width:0;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"] {background:transparent!important;border:0!important;box-shadow:none!important;padding:12px 8px!important;align-items:flex-start;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction:row-reverse;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {flex:0 1 auto;width:auto;max-width:85%;background:#065f46;border:1px solid #23866e;border-radius:20px 20px 5px 20px;padding:12px 16px;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] {color:#e2e8f0;line-height:1.8;min-width:0;overflow-wrap:anywhere;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] h1,[class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] h2,[class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] h3 {color:#a7f3d0;font-size:1.1rem;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] {border-radius:24px!important;background:#172638!important;border:1px solid #386653!important;padding:5px 8px!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] textarea {color:#f8fafc!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] button {background:#059669!important;color:white!important;border-radius:50%!important;}
    [class*="st-key-flora_ui_"] .stButton button {border-radius:14px!important;border:1px solid #31594e!important;background:#142638!important;color:#d1fae5!important;font-size:.84rem!important;white-space:normal!important;}
    [class*="st-key-flora_ui_"] .stButton button:hover {border-color:#6ee7b7!important;background:#164e3b!important;}
    .flora-empty {text-align:center;color:#94a3b8;padding:36px 12px 24px;font-size:1rem;}
    </style>""", unsafe_allow_html=True)


def _flora_display_message(content, role, page_dir):
    direction = "rtl" if page_dir == "rtl" else "ltr"
    # Render Markdown normally; keep the existing escaped API error panel.
    if role == "assistant" and '<div dir="ltr" style="font-size:0.8rem;' in content:
        st.markdown(content, unsafe_allow_html=True)
    else:
        # Unicode direction marks preserve Markdown parsing without HTML wrappers.
        mark = "\u200f" if direction == "rtl" else "\u200e"
        if role == "user":
            st.text(mark + content)
        else:
            st.markdown(content)


def _render_chat_interface(
    chat_state_key: str,
    widget_prefix: str,
    lang: str,
    page_dir: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict,
    quick_prompts: list,
    fixed_species: str = ""
):
    if chat_state_key not in st.session_state:
        st.session_state[chat_state_key] = []

    with st.container(key=f"flora_ui_{widget_prefix}"):
        if page_dir == "rtl":
            st.markdown(f'<style>.st-key-flora_ui_{widget_prefix} [data-testid="stChatMessageContent"] {{direction:rtl;text-align:right;}} .st-key-flora_ui_{widget_prefix} textarea {{direction:rtl;text-align:right;}}</style>', unsafe_allow_html=True)
        q_cols = st.columns(len(quick_prompts), gap="small")
        triggered_prompt = None
        for idx, qp in enumerate(quick_prompts):
            with q_cols[idx]:
                if st.button(qp, key=f"{widget_prefix}_qp_{idx}", use_container_width=True):
                    triggered_prompt = qp

        chat_container = st.container(height=440, border=True)
        with chat_container:
            if not st.session_state[chat_state_key]:
                welcome = {"ar": "كيف يمكنني مساعدتك في عالم النباتات؟", "fr": "Comment puis-je vous aider avec les plantes ?", "en": "How can I help you with plants?"}.get(lang, "How can I help you with plants?")
                empty_welcome = st.empty()
                empty_welcome.markdown(f'<div class="flora-empty" dir="{page_dir}">🌱<br>{html.escape(welcome)}</div>', unsafe_allow_html=True)
            for msg in st.session_state[chat_state_key]:
                avatar = "🧑" if msg["role"] == "user" else "🌿"
                with st.chat_message(msg["role"], avatar=avatar):
                    _flora_display_message(msg["content"], msg["role"], page_dir)

        user_input = st.chat_input(_t(lang, "input_placeholder"), key=f"{widget_prefix}_input")
        active_question = triggered_prompt or user_input

        if active_question:
            if not st.session_state[chat_state_key]:
                empty_welcome.empty()
            st.session_state[chat_state_key].append({"role": "user", "content": active_question})
            with chat_container:
                with st.chat_message("user", avatar="🧑"):
                    _flora_display_message(active_question, "user", page_dir)

                with st.chat_message("assistant", avatar="🌿"):
                    with st.spinner(_t(lang, "thinking")):
                        answer = _generate_assistant_reply(
                            user_query=active_question,
                            history=st.session_state[chat_state_key],
                            lang=lang,
                            species_df=species_df,
                            species_lookup=species_lookup,
                            aliases_map=aliases_map,
                            fixed_species=fixed_species
                        )
                    _flora_display_message(answer, "assistant", page_dir)

            st.session_state[chat_state_key].append({"role": "assistant", "content": answer})
            if triggered_prompt:
                st.rerun()

        if st.session_state[chat_state_key]:
            if st.button(_t(lang, "clear_btn"), key=f"{widget_prefix}_clear"):
                st.session_state[chat_state_key] = []
                st.rerun()


def render_plant_chatbot_section(
    species_raw: str,
    lang: str,
    page_dir: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict,
    key_prefix: str = "photo"
):
    clean_sp = species_raw.replace("_", " ").strip()
    safe_slug = re.sub(r"[^a-zA-Z0-9_]", "_", clean_sp)
    chat_key = f"floramind_plant_chat_{key_prefix}_{safe_slug}"

    _flora_chat_style()
    st.markdown('<div class="flora-title">🌿 FloraMind AI</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="flora-species"><i dir="ltr">{html.escape(clean_sp)}</i></div>', unsafe_allow_html=True)

    quick_prompts = [
        _t(lang, "q1_plant"),
        _t(lang, "q2_plant"),
        _t(lang, "q3_plant"),
        _t(lang, "q4_plant"),
    ]

    _render_chat_interface(
        chat_state_key=chat_key,
        widget_prefix=f"plant_{key_prefix}_{safe_slug}",
        lang=lang,
        page_dir=page_dir,
        species_df=species_df,
        species_lookup=species_lookup,
        aliases_map=aliases_map,
        quick_prompts=quick_prompts,
        fixed_species=clean_sp
    )

def render_general_assistant_tab(
    lang: str,
    page_dir: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict
):
    _flora_chat_style()
    st.markdown('<div class="flora-title">🌿 FloraMind AI</div>', unsafe_allow_html=True)

    quick_prompts = [
        _t(lang, "q1_gen"),
        _t(lang, "q2_gen"),
        _t(lang, "q3_gen"),
    ]

    _render_chat_interface(
        chat_state_key="floramind_general_chat_history",
        widget_prefix="general_ai",
        lang=lang,
        page_dir=page_dir,
        species_df=species_df,
        species_lookup=species_lookup,
        aliases_map=aliases_map,
        quick_prompts=quick_prompts,
        fixed_species=""
    )
