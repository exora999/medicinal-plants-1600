import os
import re
import json
import html
import urllib.request
import urllib.error
import urllib.parse
import unicodedata
import pandas as pd
import streamlit as st

ASSISTANT_TEXT = {
    "ar": {
        "tab_label": "🌿 العشاب",
        "plant_chat_title": "اسأل عن هذه النبتة",
        "plant_chat_sub": "اسأل سؤالاً واحداً محدداً — فوائد، تحضير، سمية، مركبات — وستصلك إجابة مركزة على سؤالك فقط، بالدارجة أو العربية أو الفرنسية أو الإنجليزية.",
        "welcome_title": "أهلاً بك عند العشاب 🌿",
        "welcome_body": "اسألني عن أي نبتة، وسأجيبك على سؤالك فقط دون إطالة. جرّب أحد الأسئلة الجاهزة أو اكتب سؤالك:",
        "hint_focused": "إجابات قصيرة ومركزة على سؤالك فقط",
        "general_title": "العشاب",
        "general_sub": "اسأل عن أي نبتة مغربية أو عالمية أو قارن بين النباتات — إجابة واضحة ومركزة على سؤالك فقط.",
        "input_placeholder": "اكتب سؤالك هنا…",
        "clear_btn": "🗑️ مسح المحادثة",
        "thinking": "🌿 جارٍ تحضير إجابتك…",
        "no_api_warn": "⚠️ لم يتم العثور على مفتاح API (`GEMINI_API_KEY` أو `GROQ_API_KEY`) في إعدادات Streamlit Secrets.",
        "api_err": "⚠️ تعذر الاتصال بخادم الذكاء الاصطناعي حالياً.",
        "q1_plant": "💊 ما هي الفوائد الطبية والاستعمالات التقليدية لهذه النبتة؟",
        "q2_plant": "🧪 ما هي أهم مركباتها الكيميائية الفعالة؟",
        "q3_plant": "⚠️ هل لها أضرار جانبية أو موانع استعمال؟",
        "q4_plant": "🫖 ما هي الطريقة الصحيحة لتحضيرها واستعمالها؟",
        "q1_gen": "🌿 ما الفرق بين الشيح والشيبة من حيث الفوائد والسمية؟",
        "q2_gen": "ما هي أشهر النباتات الطبية المتوطنة في المغرب؟",
        "q3_gen": "🧪 ما هي المركبات الفعالة في الزعتر المغربي (Thymus)؟",
                "fab_help": "العشاب L3CHAB — اسأل عن أي نبتة",
        "close_btn": "✕",
        "general_chat_btn": "💬 محادثة عامة",
        "ask_plant_btn": "🌿 اسأل العشاب عن هذه النبتة",
        "ask_plant_hint": "فوائد، تحضير، سمية، مركبات… اضغط وسيفتح العشاب أسفل الشاشة.",
"out_of_scope": "عذراً، أنا متخصص في النباتات فقط."
    },
    "fr": {
        "tab_label": "🌿 L'herboriste",
        "plant_chat_title": "Questions sur cette plante",
        "plant_chat_sub": "Posez une question précise — bienfaits, préparation, toxicité, composés — réponse centrée uniquement sur votre question.",
        "general_title": "L'herboriste",
        "general_sub": "Posez une question précise sur une plante — réponse claire et centrée uniquement sur votre question.",
        "welcome_title": "Bienvenue chez L3CHAB 🌿",
        "welcome_body": "Posez-moi une question sur une plante, je répondrai uniquement à ce que vous demandez. Essayez un exemple ou écrivez votre question :",
        "hint_focused": "Réponses courtes, centrées sur votre question",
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
        "q2_gen": "Quelles sont les plantes médicinales endémiques du Maroc ?",
        "q3_gen": "🧪 Quels sont les composés actifs du thym marocain ?",
                "fab_help": "L3CHAB — posez une question sur une plante",
        "close_btn": "✕",
        "general_chat_btn": "💬 Discussion générale",
        "ask_plant_btn": "🌿 Demander à l'herboriste sur cette plante",
        "ask_plant_hint": "Bienfaits, préparation, toxicité, composés… L3CHAB s'ouvrira en bas de l'écran.",
"out_of_scope": "Désolé, je suis spécialisé uniquement dans les plantes."
    },
    "en": {
        "tab_label": "🌿 Herbalist",
        "plant_chat_title": "Ask About This Plant",
        "plant_chat_sub": "Ask one specific question — benefits, preparation, toxicity, compounds — and get an answer focused only on that.",
        "general_title": "Herbalist",
        "general_sub": "Ask a specific question about any plant — a clear answer focused only on what you asked.",
        "welcome_title": "Welcome to L3CHAB 🌿",
        "welcome_body": "Ask me about any plant and I will answer only your question, briefly. Try an example or write your own:",
        "hint_focused": "Short answers, focused on your question only",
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
        "q2_gen": "What are the most famous medicinal plants native to Morocco?",
        "q3_gen": "🧪 What are the active compounds in Moroccan thyme?",
                "fab_help": "L3CHAB — ask about any plant",
        "close_btn": "✕",
        "general_chat_btn": "💬 General chat",
        "ask_plant_btn": "🌿 Ask the Herbalist about this plant",
        "ask_plant_hint": "Benefits, preparation, toxicity, compounds… L3CHAB will open at the bottom of the screen.",
"out_of_scope": "Sorry, I specialize only in plants."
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


# ---------------------------------------------------------------------------
# Intent detection: L3CHAB answers ONLY the aspect the user asked about.
# ---------------------------------------------------------------------------
_INTENT_KEYWORDS = {
    "comparison": ["الفرق بين", "نفرق", "كيفاش نفرق", "كيف نفرق", "الفرق", "قارن", "مقارنة", "distinguer", "différencier", "differentiate", "difference entre", "comparer", "différence",
                   "difference between", "compare", "versus", " vs "],
    "preparation": ["تحضير", "كيف احضر", "كيفاش نحضر", "طريقة استعمال", "كيف يستعمل", "كيفاش نستعمل",
                    "نقعه", "نقع", "مغلي", "شاي", "اتاي", "جرعه", "الجرعه", "كم مره",
                    "preparer", "préparer", "preparation", "préparation", "infusion", "decoction",
                    "décoction", "tisane", "posologie", "how to prepare", "prepare", "brew",
                    "dosage", "how to use", "recipe"],
    "toxicity": ["سميه", "سام", "اضرار", "خطر", "مخاطر", "موانع", "محاذير", "اعراض جانبيه",
                 "اثار جانبيه", "حامل", "الحمل", "الرضاعه", "الاطفال", "امن", "آمن",
                 "toxicite", "toxicité", "toxique", "danger", "risque", "contre-indication",
                 "effets secondaires", "enceinte", "toxic", "toxicity", "poison", "side effect",
                 "contraindication", "safe", "pregnant", "harmful"],
    "compounds": ["مركبات", "مركب", "مواد فعاله", "مكونات كيميائيه", "زيت اساسي", "زيوت",
                  "composes", "composés", "principes actifs", "huile essentielle", "chimique",
                  "compounds", "phytochemical", "essential oil", "chemical", "active ingredients"],
    "edibility": ["يؤكل", "توكل", "صالح للاكل", "صالحه للاكل", "قابل للاكل", "قابله للاكل", "للاكل", "اكلها", "ناكل", "comestible",
                  "manger", "edible", "eat", "eating", "food"],
    "cultivation": ["زراعه", "زرع", "غرس", "عنايه بها", "سقي", "الري", "تربه", "اكثار", "تقليم",
                    "cultiver", "culture", "planter", "arrosage", "entretien", "sol",
                    "how to grow", "grow it", "growing it", "cultivat", "watering", "soil", "care for", "propagat"],
    "distribution": ["اين توجد", "اين تنمو", "فين كاينه", "موطن", "انتشار", "مناطق", "بيئه",
                     "ou pousse", "où pousse", "habitat", "distribution", "region", "région",
                     "where does", "where is", "native to", "grows in", "habitat"],
    "identification": ["ما اسم", "اسمها", "اسم هذه", "شنو سميتها", "تعرف على", "عائله", "العائله",
                       "quel est le nom", "nom de cette", "famille", "identifier",
                       "what is this plant", "name of this", "identify", "family"],
    "benefits": ["فوائد", "فائده", "منافع", "يعالج", "علاج", "لاش كتصلح", "لاش كيصلح", "استعمالات",
                 "bienfaits", "bienfait", "vertus", "utilisations", "soigner",
                 "benefits", "benefit", "uses", "good for", "treat", "medicinal use"],
}
# Fields of the local record relevant to each intent (identity always kept).
_INTENT_FIELDS = {
    "preparation": {"mor_prep", "mor_part", "hazards"},
    "benefits": {"med_r", "props", "mor_use", "mor_part"},
    "toxicity": {"hazards", "med_r"},
    "compounds": {"chems"},
    "edibility": {"edib_r", "hazards"},
    "cultivation": {"desc", "cons"},
    "distribution": {"desc", "cons"},
    "identification": {"desc", "cons"},
    "comparison": None,   # all fields
    "general": None,      # all fields
}

def _detect_intents(query: str) -> list:
    """Return the asked aspect(s), e.g. ['preparation'] or ['benefits','toxicity']."""
    q = " " + _normalize_query(query) + " "
    q = q.replace("é", "e").replace("è", "e").replace("ê", "e").replace("à", "a")
    found = []
    for intent, keywords in _INTENT_KEYWORDS.items():
        for kw in keywords:
            k = _normalize_query(kw).replace("é", "e").replace("è", "e").replace("ê", "e").replace("à", "a")
            if k in q:
                found.append(intent)
                break
    if "comparison" in found:
        return ["comparison"]
    return found or ["general"]

def _format_plant_record(info: dict, intents: list = None) -> str:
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
    chems = _clean_field(info.get("pubchem_compounds")) or _clean_field(
        info.get("chemical_compounds")
    )
    desc = (
        _clean_field(info.get("description_ar"))
        or _clean_field(info.get("description"))
        or _clean_field(info.get("description_fr"))
    )
    if desc.lower() in ("species of plant", "species of flowering plant"):
        desc = _clean_field(info.get("description_fr"))
    cons = _clean_field(info.get("conservation_status"))
    wiki = _clean_field(info.get("wikipedia_url"))
    # Moroccan ethnobotany / national-study fields (always included below,
    # regardless of intent: fiche questions must be answerable from context)
    ethno = {}
    for label, keys in [
        ("National Study (Morocco) Vernacular Name", ("covid_vernacular",)),
        ("National Study (Morocco) Part Used", ("covid_part", "part_used_morocco")),
        ("National Study (Morocco) Mode of Use", ("covid_use_mode", "preparation_morocco")),
        ("National Study (Morocco) Citations Count", ("covid_ntc", "citations_morocco", "ntc")),
        ("National Study (Morocco) Toxicity Warning", ("covid_toxic", "is_toxic_morocco_study")),
        ("Moroccan Therapeutic Use", ("therapeutic_use_morocco",)),
        ("Morocco Study Context", ("morocco_study_context",)),
        ("Documented in Moroccan National Study", ("documented_in_morocco_national_covid",)),
        ("Documented in Moroccan Sahara Study", ("documented_in_morocco_sahara",)),
    ]:
        for k in keys:
            v = info.get(k)
            if v is not None and str(v).strip() not in ("", "nan", "None"):
                # citations as int (46 not 46.0)
                if "Citations" in label:
                    try: v = int(float(v))
                    except Exception: pass
                ethno[label] = v
                break

    allowed = None
    if intents:
        allowed = set()
        for it in intents:
            fields = _INTENT_FIELDS.get(it)
            if fields is None:
                allowed = None
                break
            allowed |= fields
    def _keep(field):
        return allowed is None or field in allowed

    lines = []
    if sci:
        lines.append(f"Scientific Name: {sci}")
    if fam:
        lines.append(f"Family: {fam}")
    if common:
        lines.append(f"Common Name: {common}")
    if vern:
        lines.append(f"Moroccan Vernacular Name: {vern}")
    if _keep("med_r") and med_r:
        lines.append(f"Medicinal Rating (0-5): {med_r}")
    if _keep("edib_r") and edib_r:
        lines.append(f"Edibility Rating (0-5): {edib_r}")
    if _keep("mor_use") and mor_use:
        lines.append(f"Moroccan Ethnobotanical Therapeutic Use: {mor_use}")
    if _keep("mor_part") and mor_part:
        lines.append(f"Plant Part Used in Morocco: {mor_part}")
    if _keep("mor_prep") and mor_prep:
        lines.append(f"Traditional Preparation in Morocco: {mor_prep}")
    if _keep("props") and props:
        lines.append(f"PFAF Medicinal Properties: {props[:900]}")
    if _keep("hazards") and hazards and hazards.lower() != "none known":
        lines.append(f"Safety & Toxicity Hazards: {hazards}")
    if _keep("chems") and chems:
        lines.append(f"Chemical Compounds: {chems}")
    if _keep("desc") and desc:
        lines.append(f"Description: {desc[:900]}")
    if _keep("cons") and cons:
        lines.append(f"IUCN Conservation Status: {cons}")
    for label, v in ethno.items():
        lines.append(f"{label}: {v}")
    if wiki:
        lines.append(f"Wikipedia: {wiki}")
    return "\n".join(lines)


_NAME_COLUMNS = (
    "moroccan_vernacular_name", "covid_vernacular",
    "common_name_ar", "common_name_fr", "common_name_en",
    "Common Name", "common_name",
)

def _normalize_name(text: str) -> str:
    """Normalize a plant name/query for exact phrase matching."""
    s = _normalize_query(text)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", s)  # Arabic diacritics/tatweel
    s = re.sub(r"[\u061f\u060c\u061b]", " ", s)  # Arabic punctuation ؟ ، ؛
    s = re.sub(r"[^0-9a-z\u0600-\u06ff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _name_variants(name: str) -> list:
    """Variants of a DB name: with/without the Arabic definite article ال.

    The DB stores e.g. 'سنط صفصافي' while users write 'السنط الصفصافي';
    both must resolve to the same record.
    """
    base = _normalize_name(name)
    if not base:
        return []
    words = base.split()
    stripped = [w[2:] if w.startswith("ال") and len(w) > 3 else w for w in words]
    variants = {
        base,
        " ".join(stripped),
        " ".join("ال" + w if not w.startswith("ال") else w for w in words),
        " ".join(["ال" + stripped[0]] + stripped[1:]) if stripped else base,
    }
    return [v for v in variants if len(v) >= 3]


# Curated vernacular grounding that must hold in BOTH scopes: the Global
# 4001 CSV does not contain Acacia saligna, so in global scope the DB scan
# alone found no mapping and the assistant claimed "no documented data"
# and omitted the scientific name (final live test).
_CURATED_NAME_MAPPINGS = {
    "السنط الصفصافي": "Acacia saligna",
    "سنط صفصافي": "Acacia saligna",
    "mimosa à feuilles de saule": "Acacia saligna",
    "golden wreath wattle": "Acacia saligna",
}
# Ambiguous bare vernacular stems: "السنط" alone matches several documented
# species (Acacia saligna, Vachellia seyal, ...). Never claim none documented.
_AMBIGUOUS_STEMS = {"السنط", "سنط"}

def _ambiguous_stem_matches(query: str, species_df) -> list:
    """Documented species whose common/vernacular name contains the bare
    stem (e.g. السنط) when no longer compound name was given."""
    q_words = _normalize_name(query).split()
    # Strip Arabic proclitics: والسنط / بالسنط must still match السنط.
    _bare = [w[1:] if len(w) > 3 and w[0] in "وبلف" else w for w in q_words]
    stems = [w for w in q_words + _bare if w in _AMBIGUOUS_STEMS]
    if not stems:
        return []
    # A longer compound (السنط الصفصافي) already resolves uniquely.
    _qnorm = _normalize_name(query)
    _qbare = re.sub(r"(?<=\s)[وبلف](?=ال)", "", " " + _qnorm + " ")
    if any(_normalize_name(k) in _qnorm or _normalize_name(k) in _qbare for k in _CURATED_NAME_MAPPINGS):
        return []
    found, seen = [], set()
    # Curated documented species first.
    for name, sci in (("السنط الصفصافي", "Acacia saligna"),):
        found.append({"name": name, "sci": sci, "row": {}, "ambiguous": True})
        seen.add(sci.lower())
    if species_df is not None and len(species_df) > 0 and "scientific_name" in species_df.columns:
        cols = [c for c in _NAME_COLUMNS if c in species_df.columns]
        for _, row in species_df.iterrows():
            sci = _clean_field(row.get("scientific_name"))
            if not sci or sci.lower() in seen:
                continue
            for col in cols:
                raw = _clean_field(row.get(col))
                if raw and any(stem in _normalize_name(raw).split() or
                               (" " + stem + " ") in (" " + _normalize_name(raw) + " ")
                               for stem in ("سنط", "السنط")):
                    found.append({"name": raw.split(",")[0].split("،")[0].strip(),
                                  "sci": sci, "row": row.to_dict(), "ambiguous": True})
                    seen.add(sci.lower())
                    break
            if len(found) >= 6:
                break
    return found

def _find_db_name_mappings(query: str, species_df, aliases_map: dict = None) -> list:
    """Resolve vernacular/common names mentioned in the query to DB species.

    Returns [{name, sci, row}] longest-name-first, one per species. This is
    the authoritative vernacular->scientific grounding: e.g.
    'السنط الصفصافي' -> Acacia saligna, never Acacia dealbata.
    """
    q = " " + _normalize_name(query) + " "
    if not q.strip():
        return []
    # Arabic proclitics attach to the next word: "والسنط الصفصافي" must
    # still match the curated/DB name "السنط الصفصافي" (live phrasing
    # "كيفاش نفرق بين الزيتون والسنط الصفصافي" missed the mapping).
    q_bare = re.sub(r"(?<=\s)[وبلف](?=ال)", "", q)
    candidates = []  # (matched_len, display_name, sci, row)
    for _cname, _csci in _CURATED_NAME_MAPPINGS.items():
        if f" {_normalize_name(_cname)} " in q or f" {_normalize_name(_cname)} " in q_bare:
            _row = {}
            if species_df is not None and "scientific_name" in getattr(species_df, "columns", []):
                _sub = species_df[species_df["scientific_name"].str.lower() == _csci.lower()]
                if len(_sub):
                    _row = _sub.iloc[0].to_dict()
            candidates.append((len(_normalize_name(_cname)) + 100, _cname, _csci, _row))
    if species_df is not None and len(species_df) > 0 and "scientific_name" in species_df.columns:
        cols = [c for c in _NAME_COLUMNS if c in species_df.columns]
        for _, row in species_df.iterrows():
            sci = _clean_field(row.get("scientific_name"))
            if not sci:
                continue
            for col in cols:
                raw = _clean_field(row.get(col))
                if not raw:
                    continue
                for part in re.split(r"[/|;,،]|\s+أو\s+", raw):
                    part = re.sub(r"\([^)]*\)", "", part).strip()
                    if len(part) < 3:
                        continue
                    for variant in _name_variants(part):
                        if f" {variant} " in q or f" {variant} " in q_bare:
                            candidates.append((len(variant), variant, sci, row.to_dict()))
                            break
    # Alias dictionary (Darija tokens -> species), full binomials only:
    # genus-only keys (thymus, origanum...) are too ambiguous to ground.
    for sci_key, alias_str in (aliases_map or {}).items():
        if len(str(sci_key).split()) < 2:
            continue
        sci_disp = str(sci_key).strip().title()
        for token in _normalize_name(alias_str).split():
            if len(token) >= 3 and (f" {token} " in q or f" {token} " in q_bare):
                row = {}
                if species_df is not None and "scientific_name" in getattr(species_df, "columns", []):
                    sub = species_df[species_df["scientific_name"].str.lower() == str(sci_key).lower()]
                    if len(sub):
                        row = sub.iloc[0].to_dict()
                        sci_disp = _clean_field(row.get("scientific_name")) or sci_disp
                candidates.append((len(token), token, sci_disp, row))
                break
    candidates.sort(key=lambda c: -c[0])
    mappings, seen_sci = [], set()
    for _ln, name, sci, row in candidates:
        if sci.lower() in seen_sci:
            continue
        seen_sci.add(sci.lower())
        mappings.append({"name": name, "sci": sci, "row": row})
        if len(mappings) >= 3:
            break
    # Bare ambiguous stem (السنط alone, e.g. "الفرق بين الزيتون والسنط"):
    # append documented matches even when another plant (olive) already
    # mapped, so the assistant names them / asks clarification instead
    # of claiming no documented data for السنط.
    for _amb in _ambiguous_stem_matches(query, species_df):
        if _amb["sci"].lower() not in seen_sci:
            mappings.append(_amb)
            seen_sci.add(_amb["sci"].lower())
    return mappings

# Curated morphology guard facts: DB records carry no leaf-morphology
# fields, so comparisons were answered from memory and got these wrong
# (Acacia saligna described as bipinnate; olive leaves as alternate).
_MORPHOLOGY_GUARD_FACTS = {
    "acacia saligna": "Acacia saligna: adult foliage consists of phyllodes (flattened petioles/rachises — leaf stalks/axes, not true leaf blades), simple, linear to lanceolate, willow-like, often slightly curved — NOT bipinnate compound leaves. Bipinnate true leaves occur only on seedlings / very young plants. EXACT ARABIC DEFINITION to use verbatim if defining phyllodes: الفيلودات هي عنق ورقة أو محور ورقة مركبة متفلطح يقوم بوظيفة الورقة. Never define them as صفيحات من الساق or أوراق معدلة من الساق.",
    "olea europaea": "Olea europaea: leaves are OPPOSITE (paired at each node), simple, lanceolate, dark green above and silvery-pale below — NOT alternate.",
}
_MORPHOLOGY_KEYWORDS = ["اوراق", "أوراق", "ورقه", "ورقة", "شكل", "feuille", "feuilles", "leaf", "leaves",
                        "fleur", "flower", "ازهار", "أزهار", "ثمار", "fruit", "morpholog", "phyllode"]

def _is_morphology_query(query: str) -> bool:
    q = _normalize_query(query)
    return any(_normalize_query(k) in q for k in _MORPHOLOGY_KEYWORDS)

def _morphology_guard_block(query: str, fixed_species: str, mappings: list) -> str:
    names = {str(fixed_species or "").replace("_", " ").lower()}
    names |= {m["sci"].lower() for m in (mappings or [])}
    q = str(query or "").lower()
    facts = [v for k, v in _MORPHOLOGY_GUARD_FACTS.items() if k in names or k in q]
    if not facts:
        return ""
    return ("CURATED MORPHOLOGY GUARD FACTS (authoritative — never contradict these):\n"
            + "\n".join("- " + f for f in facts))

def _apply_morphology_guards(reply: str, context_text: str) -> str:
    """Deterministic correction of known-wrong morphology claims."""
    if not reply:
        return reply
    ctx = str(context_text or "").lower()
    # No overconfident identification claims for morphology comparisons.
    reply = reply.replace("بسهولة", "في الغالب").replace("easily distinguished", "usually distinguished")
    # Deterministic phyllode-definition correction: wrong definitions
    # (صفيحات من الساق/السنبلة, أوراق معدلة من الساق...) replaced by the
    # exact botanical definition, whatever the LLM wrote.
    _phyllode_def = "عنق ورقة أو محور ورقة مركبة متفلطح يقوم بوظيفة الورقة"
    t_wrong_defs = [
        r"(?:الفيلودات|فيلودات|الفيلود|فيلود)\s*(?:هي|هو|عبارة عن|تتكون من|تتكوّن من|تُعرّف بأنها|تعرف بأنها)?\s*[^.،؛\n]{0,30}?(?:صفيحات|صفائح|أوراق معدلة|اوراق معدلة|أوراق متحورة|أجزاء من الساق|سيقان مسطحة)[^.،؛\n]{0,40}",
        r"(?:phyllodes?)\s+(?:are|is)\s+(?:modified\s+)?(?:leaves|stems|stem\s+parts)[^.\n]{0,40}",
        r"(?:phyllodes?)\s+(?:sont|est)\s+des?\s+(?:feuilles\s+modifiées|tiges)[^.\n]{0,40}",
    ]
    for _pat in t_wrong_defs:
        reply = re.sub(_pat, "الفيلودات هي " + _phyllode_def, reply, flags=re.IGNORECASE)
    for wrong in ("صفيحات من الساق", "صفيحات من السنبلة", "صفائح من الساق",
                  "أوراق معدلة من الساق", "اوراق معدلة من الساق",
                  "أوراق متحولة من الساق", "أوراق متحورة من الساق"):
        reply = reply.replace(wrong, _phyllode_def)
    if "acacia saligna" in ctx or "السنط" in ctx:
        for wrong in ("مركبة ريشية مضاعفة", "مركّبة ريشية مضاعفة", "أوراق مركبة ريشية",
                      "اوراق مركبه ريشيه", "bipinnate compound leaves", "feuilles bipennées composées"):
            reply = reply.replace(wrong, "أعناق/محاور ورقية مسطحة (phyllodes، ليست نصلات ورقية حقيقية) بسيطة رمحية في النبتة البالغة")
    if "olea europaea" in ctx or "الزيتون" in ctx:
        reply = reply.replace("متناوبة", "متقابلة").replace("متناوبه", "متقابلة")
        reply = reply.replace("alternate leaves", "opposite leaves").replace("feuilles alternes", "feuilles opposées")
    # Garbled Arabic + stray internal mapping lines + toxicity exaggeration
    reply = reply.replace("الفُمّية", "الفموية").replace("الفمية", "الفموية")
    import re as _re
    reply = _re.sub(r"(?im)^\s*(?:db name mapping[^\n]*|acacia\s*=\s*[^\n]+|السنط\s*=\s*[^\n]+)\n?", "", reply).strip()
    if "olea europaea" in ctx or "الزيتون" in ctx:
        for _ex in ("سم قاتل", "قاتلة", "قاتل", "lethal", "deadly", "mortelle", "mortel"):
            reply = reply.replace(_ex, "ورد بشأنها تحذير موثق" if _ex not in ("lethal","deadly","mortelle","mortel") else "subject to a documented warning")
    return reply

def _retrieve_relevant_db_context(query: str, species_df: pd.DataFrame, species_lookup: dict, aliases_map: dict, fixed_species: str = "", intents: list = None) -> str:
    blocks = []
    # Authoritative vernacular->scientific grounding FIRST: any Moroccan
    # vernacular / Arabic / French / English common name mentioned in the
    # question is resolved against the DB, so the LLM cannot substitute a
    # different species (السنط الصفصافي = Acacia saligna, not dealbata).
    mappings = _find_db_name_mappings(query, species_df, aliases_map)
    if mappings:
        lines = ["DB NAME MAPPING (authoritative — use exactly these scientific names, never substitute another species):"]
        lines += [f"{m['name']} = {m['sci']}" for m in mappings]
        if any(m.get("ambiguous") for m in mappings):
            lines.append(
                "AMBIGUOUS NAME: the bare name used (e.g. السنط) matches SEVERAL "
                "documented species listed above. NEVER claim no documented data. "
                "Name the main documented species with their scientific names and "
                "ask which one the user means, or compare only after clarifying."
            )
        blocks.append("\n".join(lines))

    guard = _morphology_guard_block(query, fixed_species, mappings)
    if guard:
        blocks.append(guard)

    fixed_clean = fixed_species.replace("_", " ").strip() if fixed_species else ""
    if fixed_species:
        info = species_lookup.get(fixed_clean) or species_lookup.get(fixed_species, {})
        rec = _format_plant_record(info, intents)
        if rec:
            blocks.append(rec)
        other_mapped = [m for m in mappings if m["sci"].lower() != fixed_clean.lower()]
        if (not intents or "comparison" not in intents) and not other_mapped:
            return "\n\n".join(blocks)
        # Comparison / another named plant: fall through to also retrieve
        # that species, otherwise it is never in context and the model
        # invents its identity/morphology from memory.

    q_norm = _normalize_query(query)
    if (not q_norm or species_df is None or len(species_df) == 0) and not mappings:
        return "\n\n".join(blocks)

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

    # Mapped species first: they are what the user actually named.
    found_rows = [m["row"] for m in mappings if m.get("row")]
    if matched_sci and species_df is not None and "scientific_name" in species_df.columns:
        for m_sci in matched_sci:
            sub = species_df[species_df["scientific_name"].str.lower().str.contains(m_sci, regex=False, na=False)]
            for _, r in sub.head(2).iterrows():
                found_rows.append(r.to_dict())

    if len(found_rows) < 3 and keywords and species_df is not None and "_search_blob" in species_df.columns:
        for kw in keywords[:4]:
            sub = species_df[species_df["_search_blob"].str.contains(kw, regex=False, na=False)]
            for _, r in sub.head(2).iterrows():
                found_rows.append(r.to_dict())
            if len(found_rows) >= 3:
                break

    seen = set()
    if fixed_species:
        seen.add(fixed_clean.lower())
    n_records = 1 if fixed_species else 0
    for row_dict in found_rows:
        sp_id = _clean_field(row_dict.get("scientific_name"))
        if sp_id and sp_id.lower() not in seen:
            seen.add(sp_id.lower())
            rec = _format_plant_record(row_dict, intents)
            if rec:
                blocks.append(rec)
                n_records += 1
        if n_records >= 3:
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

def _build_system_prompt(lang: str, db_context: str, fixed_species: str = "", intents: list = None) -> str:
    lang_instruction = {
        "ar": "أجب باللغة العربية الفصحى الواضحة (وإذا كتب المستخدم بالدارجة المغربية فافهمها تماماً وأجب بالعربية الواضحة مع ذكر الأسماء المغربية بالدارجة).",
        "fr": "Réponds en français clair et scientifiquement précis.",
        "en": "Respond in clear, scientifically accurate English."
    }.get(lang, "Respond in the same language as the user's question.")

    out_of_scope_msg = _t(lang, "out_of_scope")
    intents = intents or ["general"]
    aspect = {
        "preparation": "ONLY the preparation / how-to-use method (steps, part used, quantity, duration if known)",
        "benefits": "ONLY the benefits and traditional/medicinal uses",
        "toxicity": "ONLY toxicity, risks, side effects and contraindications",
        "compounds": "ONLY the chemical compounds / active constituents",
        "edibility": "ONLY whether it is edible and which parts, with any caution",
        "cultivation": "ONLY cultivation and care (soil, water, light, propagation)",
        "distribution": "ONLY where it grows / its habitat and distribution",
        "identification": "ONLY its identity: names (scientific, common, Moroccan Darija) and family",
        "comparison": "ONLY the comparison the user asked for, point by point",
        "general": "a concise overview, because the question itself is broad",
    }
    asked = "; ".join(aspect.get(i, aspect["general"]) for i in intents)

    prompt = (
        "You are L3CHAB (العشاب, al-Ashab, the herbalist), a botanical assistant inside the 'Morocco Flora AI' platform.\n\n"
        "STRICT DOMAIN RULE (CRITICAL):\n"
        "- ONLY answer questions about plants, herbs, botany, taxonomy, phytochemistry, medicinal plants, traditional remedies, plant toxicity, agriculture and plant care.\n"
        "- For ANY question outside the plant domain, reply ONLY with this exact message and nothing else:\n"
        f"{out_of_scope_msg}\n"
        "- NEVER output programming code, JSON, HTML tags, or attribution footers.\n"
        "- GREETING EXCEPTION: if the user only greets you (السلام عليكم / bonjour / hello), reply warmly to the greeting (e.g. وعليكم السلام ورحمة الله وبركاته) and offer plant help — do NOT use the out-of-scope apology for a greeting.\n"
        "- PERSON / NON-PLANT COMPARISON (CRITICAL): if one compared entity is a person's name, a person word, or clearly not a plant and is not in the database records, do NOT compare it as a species and do NOT invent traits for it. Say briefly that this name is unavailable / not a plant in our database, then answer ONLY about the plant side.\n\n"
        "ANSWER ONLY THE QUESTION ASKED (CRITICAL — this overrides any urge to be comprehensive):\n"
        f"- The user asked about: {asked}. Answer that aspect and NOTHING else.\n"
        "- Do NOT add other sections (no benefits if asked preparation, no compounds if asked toxicity, no full plant profile, no history, no taxonomy unless asked).\n"
        "- Be short and direct: roughly 60-150 words. Go longer ONLY if the user explicitly asks for detail, a list, or a comparison.\n"
        "- No headings. Use a short numbered list ONLY for preparation steps; otherwise plain sentences or a few bullets.\n"
        "- Start directly with the answer — no preamble like 'This plant is...' unless identification was asked.\n"
        "- Follow-up questions: answer the new question only; do not repeat earlier answers.\n"
        "- Always finish your last sentence completely; never stop mid-sentence. Prefer a shorter complete answer over a longer truncated one.\n"
        "- NEVER include URLs or source links unless they appear verbatim in the verified database records below.\n"
        "- Safety: add ONE brief safety sentence ONLY when the asked topic involves eating/drinking/medicinal use AND a real risk exists. Otherwise no disclaimer.\n"
        "- TOXICITY PROPORTIONALITY (CRITICAL): never exaggerate. For common food plants (e.g. olive Olea europaea, whose fruit/oil are foods) do NOT call the plant lethal/deadly/قاتلة unless the database record explicitly says so; report only the documented warning with its context (part, preparation, dose) and note normal food use. Match wording strength to evidence: 'ورد تحذير' is not 'سم قاتل'.\n"
        "- Write clean Arabic: no garbled/diacritic-mangled words (never write الفُمّية or similar); prefer simple clear terms (الفم، الاستعمال الفموي).\n"
        "- Never echo internal mapping lines (e.g. 'acacia = Acacia saligna' or 'DB NAME MAPPING') in the answer; use the names naturally in sentences.\n"
        "- DISTRIBUTION CLAIMS: where a plant grows / its range is general knowledge unless present in the records; label such claims with the general-information label and avoid absolute range statements.\n"
        "- DATABASE FIRST, GENERAL KNOWLEDGE SECOND (CRITICAL): verified local database records below always win. If the asked detail is present there, answer from it exactly. If it is NOT in the database, you MAY answer from your general botanical knowledge, but you MUST clearly label that part as general information not from the project database, using exactly this label in the answer language: Arabic 'هذه معلومة عامة ليست من قاعدة بيانات المشروع', French 'Ceci est une information générale, elle ne provient pas de la base de données du projet', English 'This is general information, not from the project database'. Never present general knowledge as documented fiche / national-study data. Never invent numbers, citation counts, dosages, ratings or links: if you do not know a precise figure, say so instead of inventing it.\n"
        f"- Language requirement: {lang_instruction}\n\n"
        "SCIENTIFIC-NAME GROUNDING (CRITICAL):\n"
        "- NEVER invent or guess a scientific name for a vernacular/Darija name. Only give a scientific name that appears in the verified database records below, in the CURRENT ACTIVE PLANT line, in the identity rules below, or that the user wrote themselves.\n"
        "- If the user gives a scientific name, use EXACTLY that name for that plant throughout the answer; never silently replace it with a different species (e.g. never turn Acacia saligna into Acacia dealbata).\n"
        "- In a comparison, if either species is not present in the provided database records / active plant context, you may still compare using general botanical knowledge for the undocumented species, clearly labeled as general information not from the project database (label above); documented traits from the records stay unlabeled and authoritative. Scientific names must still come only from the DB NAME MAPPING / records / user — never substitute a similar species. In a comparison answer, explicitly name BOTH species by their scientific names (especially the second species, e.g. Acacia saligna), not only by vernacular name.\n"
        "- Leaf/flower/fruit morphology not in the provided context may be described from general knowledge ONLY with the general-information label, and only if you are confident; if unsure, say briefly that it is not documented and you are not certain, instead of guessing.\n"
        "- MORPHOLOGY COMPARISONS (CRITICAL): morphology is NOT in the database records, so any leaf/flower/fruit comparison is general knowledge and must carry the general-information label plus a short uncertainty note (appearance varies with age and conditions). Never claim species are distinguished 'بسهولة' / easily. CURATED MORPHOLOGY GUARD FACTS, when provided, are authoritative: Acacia saligna adult foliage = simple phyllodes (bipinnate only on seedlings), Olea europaea leaves = opposite. Never contradict them. If you define phyllodes in Arabic use EXACTLY: الفيلودات هي عنق ورقة أو محور ورقة مركبة متفلطح يقوم بوظيفة الورقة — never صفيحات من الساق/السنبلة or أوراق معدلة من الساق.\n"
        "- When the database record and your own knowledge disagree on identity, the database record wins.\n"
        "- FICHE / NATIONAL-STUDY QUESTIONS (CRITICAL): if the user asks about the fiche, البطاقة, الدراسة الوطنية, or Moroccan ethnobotany data (part used, mode of use, citations count, toxicity warning), answer the documented fields FIRST and exactly from the National Study / Moroccan ethnobotany fields in the records below, quoting numbers exactly as given (e.g. citations count). Never substitute general knowledge (e.g. fruit/oil) for a documented field (e.g. documented part used = leaves). Only a field that is absent may be supplemented with general knowledge, clearly labeled as general information not from the project database, and never with invented numbers or citation counts.\n"
        "- If a DB NAME MAPPING block is provided, it is authoritative: the vernacular name equals exactly that scientific name. Never replace it with a similar species from memory (e.g. السنط الصفصافي = Acacia saligna, NEVER Acacia dealbata).\n\n"
        "MOROCCAN DARIJA NAME IDENTITY (CRITICAL — never confuse these):\n"
        "- أزير (azir) = rosemary, Salvia rosmarinus (syn. Rosmarinus officinalis). It is NOT oregano and NOT thyme.\n"
        "- زعتر (zaatar) = thyme (Thymus spp.) / oregano (Origanum spp.) depending on region — never rosemary.\n"
        "- شيبة (chiba) = Artemisia absinthium/arborescens; شيح (chih) = Artemisia herba-alba. They are different.\n"
        "- فليو (fliou) = Mentha pulegium; نعناع (naanaa) = Mentha spicata.\n"
        "- هندية/كرموس (hendia/karmous) = Opuntia ficus-indica; دفلى (defla) = Nerium oleander; حرمل (harmel) = Peganum harmala.\n"
        "- If a Darija name is ambiguous, state the scientific name you mean in one short phrase, then answer only the asked aspect.\n"
    )

    if fixed_species:
        prompt += f"\nCURRENT ACTIVE PLANT IN USER VIEW: {fixed_species.replace('_', ' ')}\n"

    if db_context:
        prompt += f"\nVERIFIED LOCAL DATABASE RECORDS (priority facts, already filtered to the asked aspect):\n{db_context}\n"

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
            "temperature": 0.35,
            "maxOutputTokens": 650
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
            "temperature": 0.35,
            "max_tokens": 650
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


_URL_RE = re.compile(r"https?://[^\s)\]<>\"']+|www\.[^\s)\]<>\"']+")

def _strip_unverified_urls(answer: str, db_context: str) -> str:
    """Remove any URL not present verbatim in the provided DB context.

    The model must never invent source links; only links already in the
    verified local records may reach the user.
    """
    if not answer:
        return answer
    allowed = set(_URL_RE.findall(db_context or ""))
    # Markdown links [text](url): keep text, drop url if unverified.
    def _md(m):
        text, url = m.group(1), m.group(2).strip()
        return m.group(0) if url in allowed else text
    answer = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", _md, answer)
    def _bare(m):
        url = m.group(0).rstrip(".,;:!?")
        return m.group(0) if url in allowed else ""
    answer = _URL_RE.sub(_bare, answer)
    answer = re.sub(r"\(\s*\)", "", answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer.strip()

# Deterministic label prepended when a comparison uses general knowledge
# for a species absent from the DB (Hamza's rule: general knowledge is
# allowed, but must be clearly labeled as not from the project database).
_MORPHOLOGY_GENERAL_LABEL = {
    "ar": "ملاحظة: وصف الشكل والأوراق التالي معلومة عامة ليست من قاعدة بيانات المشروع، وقد يختلف المظهر حسب عمر النبتة والظروف.",
    "fr": "Note : la description morphologique ci-dessous est une information générale, elle ne provient pas de la base de données du projet ; l'aspect peut varier selon l'âge et les conditions.",
    "en": "Note: the morphology description below is general information, not from the project database; appearance can vary with age and conditions.",
}
_GENERAL_KNOWLEDGE_LABEL = {
    "ar": "ملاحظة: النوع الثاني غير موثق في قاعدة بيانات المشروع، فما يلي عنه معلومة عامة ليست من قاعدة بيانات المشروع.",
    "fr": "Note : la deuxième espèce n'est pas documentée dans la base du projet ; ce qui la concerne ci-dessous est une information générale, elle ne provient pas de la base de données du projet.",
    "en": "Note: the second species is not documented in the project database, so what follows about it is general information, not from the project database.",
}

# ---------------------------------------------------------------------------
# Person-vs-plant guard + greeting + off-topic short apology.
#
# "ما الفرق بين المورينغا ومحمد" must not compare Mohamed as if he were a
# species. Deterministic first-name lists (Moroccan/Arabic/French/English)
# catch the common cases before any LLM call; the system prompt carries
# the same rule for names not in the list. A name that matches a plant in
# the DB (e.g. ياسمين / Rose) is checked against the DB FIRST and is never
# guarded. Reply is short: refuse the comparison, answer the plant only.
# ---------------------------------------------------------------------------
_PERSON_NAMES_AR = (
    # Male — Moroccan / Arabic
    "محمد أحمد محمود مصطفى عمر علي حسن حسين إبراهيم إسماعيل يوسف يعقوب إسحاق موسى عيسى يحيى زكريا أيوب "
    "سليمان داود هارون خالد وليد طارق زياد عمرو عثمان بلال حمزة عباس جعفر مهدي المهدي هاشم قاسم رضا سفيان "
    "ياسين أمين كريم نبيل سمير رشيد فؤاد هشام علاء باسم تامر شريف ماجد سامي رامي هاني وائل عادل جمال كمال "
    "ناصر منصور سعيد فريد حكيم أنس أسامة معاذ حذيفة طلحة الزبير زيد ثابت أنور أيمن أشرف حسام آدم ريان لؤي "
    "جاد نزار مراد يونس إدريس إلياس لحسن الحسين العربي التهامي بوشعيب صلاح نور الدين عبد الله عبد الرحمن "
    "عبد العزيز عبد الحميد عبد القادر عبد اللطيف عبد المجيد عبد الناصر عبد الرحيم عبد الكريم عبد السلام "
    "عبد الحكيم عبد الجليل عبد الوهاب عبد الرزاق عبد الصمد عبد الغني عبد الفتاح عبد المنعم عبد الهادي "
    "عبد الواحد عبد الإله عبد الحق عبد النبي عبد المولى عبد الكبير عبد العالي عبد الحفيظ أبو بكر "
    # Female — Moroccan / Arabic
    "فاطمة مريم خديجة عائشة حفصة زينب رقية سارة هاجر آسية بلقيس نورة هدى إيمان أسماء أمل رجاء وفاء صفاء "
    "دعاء شيماء سناء هناء غادة رنا لينا دينا سلمى سلوى ليلى نادية سامية كريمة لطيفة حليمة ربيعة جميلة نعيمة "
    "فتيحة زهرة فاطمة الزهراء ياسمين سكينة حنان بشرى دنيا كوثر مروة نسرين ريم رباب سهام سميرة رشيدة مليكة "
    "أمينة سعاد نزهة إلهام أحلام ابتسام إكرام إسراء آلاء أروى أريج أسيل أفنان أماني أميرة آية بتول بسمة "
    "بيان تسنيم تقى جنى جود جوري حلا حنين حياة خولة دارين دانا درة دلال ديمة رزان رشا رغد رفيف رهف روان "
    "روضة رؤى زينة سديم سمر سمية سندس سهى شذى شروق شيماء صبا صباح صفية ضحى عبير عزيزة عفاف علا علياء "
    "غدير غزل غفران فاتن فدوى فرح فريدة فوزية فيروز قمر كاميليا لبنى لجين لمى لميس لمياء ليان ماجدة ماريا "
    "ماسة مايا مرام مرح مزنة مشاعل ملاك ملك منار منال منى منيرة مها مودة ميس ميساء ميسون ميمونة ميرال ميرنا"
).split()
_PERSON_NAMES_LATIN = (
    # Moroccan / Arabic transliterations
    "mohamed mohammed muhammad ahmed ahmad mahmoud mustafa mostafa omar ali hassan hussein ibrahim ismail "
    "youssef yousef yusuf yakoub moussa issa yahya zakaria ayoub slimane daoud haroun khalid walid tariq "
    "ziad amr othman bilal hamza abbas jaafar mehdi mahdi hachem kacem reda rida soufiane yassine yassin "
    "amine karim nabil samir rachid fouad hicham hisham alaa bassem tamer cherif majid sami rami hani wael "
    "adel jamal kamal nasser mansour said farid hakim anas oussama osama mouad adam rayan jad nizar mourad "
    "younes youness idriss driss ilyas elias larbi tehami bouchaib salah nour abdelilah abdeljalil abdelhak "
    "fatima maryam mariam khadija aicha aisha hafsa zineb zainab rokia sara sarah hajar assia balkis noura "
    "houda imane asmae amal rajaa wafaa safaa douaa chaimae sanaa hanaa ghada rana lina dina salma salwa "
    "leila layla nadia samia karima latifa halima rabiaa jamila naima fatiha zahra yasmine yasmina soukaina "
    "hanane bouchra dounia kaoutar maroua nisrine rim ribab siham samira rachida malika amina souad nouzha "
    "ilham ahlam ibtissam ikram israa alaa arwa arij assil afnane amani amira aya batoul basma bayane "
    "tasnim toka jana joud jouri hala hanine hayat khaoula darine dana dorra dalal dima razane racha raghad "
    "rahaf rawane raouda roaa zina sadim samar soumia sondos souha chada chourouk chaima saba sabah safia "
    "doha abir aziza afaf ola alia ghadir ghazal ghofrane fatene fadoua farah farida fouzia fayrouz kamar "
    "camelia loubna loujaine lama lamiss lamiaa liane majda maria massa maya maram marah mazna machael "
    "malak malika manar manal mouna mounira maha mawada mais maisa maysoun maymouna miral mirna "
    # French first names
    "jean pierre marie sophie claire julie camille lea emma louis hugo lucas gabriel raphael arthur jules "
    "noah ethan liam mael paul antoine thomas nicolas alexandre maxime julien guillaume francois michel "
    "philippe alain patrick daniel david stephane christophe laurent olivier frederic eric bruno thierry "
    "pascal didier andre jacques bernard rene maurice gerard henri georges charles robert roger marcel "
    "chloe jade louise alice anna ambre alba romy rose iris violette jasmine lily marguerite flora "
    "helene celine anais ines zoe elodie aurelie nathalie valerie veronique beatrice cecile agnes brigitte "
    "monique sylvie martine isabelle catherine francoise dominique michele annie josiane chantal jacqueline "
    "danielle nicole patricia sandrine laurence corinne fabienne karine stephanie christelle severine "
    "virginie emilie aurore pauline marion mathilde charlotte margaux manon oceane leonie adele agathe eva "
    "mia nina sofia sophia olivia "
    # English first names
    "john james robert michael william richard joseph thomas charles daniel matthew anthony mark donald "
    "steven andrew joshua kenneth kevin brian george edward ronald timothy jason jeffrey ryan jacob gary "
    "nicholas eric jonathan stephen larry justin scott frank brandon benjamin samuel gregory alexander "
    "patrick jack dennis jerry tyler aaron jose nathan henry douglas zachary kyle jeremy harold keith "
    "christian roger terry austin sean gerald carl jordan bryan billy bruce gabriel logan alan juan wayne "
    "ralph roy eugene randy vincent russell elijah bobby johnny philip patricia jennifer linda elizabeth "
    "barbara susan jessica karen nancy lisa betty margaret sandra ashley kimberly emily michelle amanda "
    "melissa deborah stephanie rebecca laura sharon cynthia kathleen amy angela shirley anna brenda pamela "
    "nicole helen samantha katherine christine debra rachel carolyn janet ruth maria olivia heather diane "
    "julie joyce victoria kelly christina lauren joan evelyn judith andrea hannah megan cheryl jacqueline "
    "martha madison teresa gloria janice grace judy theresa beverly denise marilyn amber danielle abigail "
    "brittany diana natalie alexis lori kayla"
).split()
_PERSON_WORDS = (
    "الإنسان إنسان شخص رجل امرأة مرأة بشر الأستاذ الأستاذة المعلم المعلمة الطبيب الطبيبة المهندس المهندسة "
    "الطالب الطالبة الولد البنت الصبي الفتاة الشاب الشابة العجوز الطفل الطفلة الأم الأب الأخ الأخت الجد الجدة "
    "العم العمة الخال الخالة الصديق الصديقة الجار الجارة الزوج الزوجة الابن الابنة أنا نحن أنت أنتم هو هي هم هن "
    "moi toi lui elle nous vous eux je tu il on quelqu'un personne homme femme garçon fille enfant monsieur "
    "madame me you him her us them someone somebody person man woman boy girl child mr mrs miss doctor "
    "teacher student friend mother father brother sister myself himself herself"
).split()
_PERSON_TOKENS = tuple(dict.fromkeys(_PERSON_NAMES_AR + _PERSON_NAMES_LATIN + _PERSON_WORDS))
_PERSON_NAME_NORM = {_normalize_name(t) for t in _PERSON_NAMES_AR + _PERSON_NAMES_LATIN}
_PERSON_TOKEN_NORM = {_normalize_name(t): t for t in _PERSON_TOKENS}

def _clean_compared_side(side: str) -> str:
    s = str(side or "").strip(" ؟?.!،,")
    # Drop trailing aspect phrases: "محمد من حيث الفوائد" -> "محمد"
    s = re.split(r"\s+(?:من حيث|من ناحية|من جهة|في الفوائد|في السمية|في الاستعمالات|en termes de|in terms of)\b", s)[0]
    s = re.sub(r"^(?:نبتة|النبتة|عشبة|العشبة|plante|plant|herbe|herb)\s+", "", s, flags=re.IGNORECASE)
    return s.strip(" ؟?.!،,")

def _parse_comparison_sides(query: str) -> list:
    q = str(query or "").strip()
    if "بيني" in q:
        m2 = re.search(r"وبين\s+(.+?)[؟?.!]*$", q)
        if m2:
            return ["أنا", _clean_compared_side(m2.group(1))]
    m = re.search(
        r"(?:بين|entre|between)\s+(.+?)\s+(?:وبين|و|et|and)\s*(.+?)[؟?.!]*$",
        q, flags=re.IGNORECASE,
    )
    if not m:
        m = re.search(r"(?:قارن|قارني|comparer|compare)\s+(.+?)\s+(?:و|et|and)\s*(.+?)[؟?.!]*$",
                      q, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"^(.+?)\s+(?:vs\.?|versus|contre)\s+(.+?)[؟?.!]*$", q, flags=re.IGNORECASE)
        if m:
            first = re.sub(r"^.*?(?:الفرق|différence|difference|compare|comparer|قارن)\s+", "",
                           m.group(1), flags=re.IGNORECASE)
            return [_clean_compared_side(first), _clean_compared_side(m.group(2))]
    if m:
        return [_clean_compared_side(m.group(1)), _clean_compared_side(m.group(2))]
    return [q]

def _person_match(side: str) -> str:
    """Return the matched person name/word in a compared side, or ''."""
    norm = _normalize_name(side)
    if not norm:
        return ""
    variants = {norm}
    # Arabic proclitics: ومحمد / بالإنسان must still match محمد / الإنسان.
    variants.add(re.sub(r"(?<=\s)[وبلف](?=ال)", "", " " + norm + " ").strip())
    words = norm.split()
    if words and len(words[0]) > 2 and words[0][0] in "وبلف":
        variants.add(" ".join([words[0][1:]] + words[1:]))
    # Proper names first (so الأستاذ محمد reports محمد), longest first.
    ordered = sorted(_PERSON_TOKEN_NORM.items(), key=lambda kv: -len(kv[0]))
    for want_names in (True, False):
        for tok_norm, tok_disp in ordered:
            if (tok_norm in _PERSON_NAME_NORM) != want_names:
                continue
            if any(f" {tok_norm} " in f" {v} " for v in variants):
                # Latin names are stored lowercase: display Mohamed, not mohamed.
                return tok_disp.title() if tok_disp.isascii() else tok_disp
    return ""

def _side_is_plant_db(side: str, species_df=None, aliases_map: dict = None) -> bool:
    """DB check FIRST: a compared name that is a plant in the DB
    (ياسمين, Rose...) must never be treated as a person."""
    clean = _clean_compared_side(side)
    norm = _normalize_name(clean)
    if not norm:
        return False
    if any(_normalize_name(k) == norm for k in _CURATED_NAME_MAPPINGS):
        return True
    try:
        mappings = _find_db_name_mappings(clean, species_df, aliases_map)
    except Exception:
        return False
    for m in mappings:
        if m.get("ambiguous"):
            continue
        name_norm = _normalize_name(m.get("name", ""))
        sci_norm = _normalize_name(m.get("sci", ""))
        if name_norm and (name_norm == norm or norm.startswith(name_norm + " ")
                          or name_norm in _name_variants(clean)):
            return True
        if sci_norm and (sci_norm == norm or sci_norm in norm):
            return True
    return False

def _person_comparison_info(user_query: str, species_df=None, aliases_map: dict = None):
    """{'person': display, 'proper': bool, 'plant': side} or None."""
    q = str(user_query or "").strip()
    if "comparison" not in _detect_intents(q):
        return None
    sides = _parse_comparison_sides(q)
    person, proper, plant = "", False, ""
    for side in sides:
        matched = _person_match(side)
        if matched and not _side_is_plant_db(side, species_df, aliases_map):
            if not person:
                person = matched
                proper = _normalize_name(matched) in _PERSON_NAME_NORM
        elif not plant:
            plant = _clean_compared_side(side)
    if not person:
        return None
    if plant and _person_match(plant) and not _side_is_plant_db(plant, species_df, aliases_map):
        plant = ""  # both sides are people: no plant to answer about
    if len(sides) == 1:
        plant = ""
        try:
            for m in _find_db_name_mappings(q, species_df, aliases_map):
                if not m.get("ambiguous") and _normalize_name(m["name"]) != _normalize_name(person):
                    plant = m["name"]
                    break
        except Exception:
            pass
    return {"person": person, "proper": proper, "plant": plant}

def _person_comparison_note(info: dict, lang: str) -> str:
    """Short clear refusal of the comparison (Hamza's wording)."""
    person, proper, plant = info.get("person", ""), info.get("proper"), info.get("plant", "")
    if lang == "fr":
        who = f"« {person} » n'est pas une plante" if proper else "l'autre élément n'est pas une plante"
        note = f"Non, je ne peux pas comparer car {who} dans notre base de données."
        if plant:
            note += f" Voici uniquement des informations sur {plant} :"
    elif lang == "en":
        who = f"“{person}” is not a plant" if proper else "the other side is not a plant"
        note = f"No, I can't compare because {who} in our database."
        if plant:
            note += f" Here is information about {plant} only:"
    else:
        who = f"«{person}» ليس نبتة" if proper else "الطرف الثاني ليس نبتة"
        note = f"لا، لا أستطيع المقارنة لأن {who} في قاعدة بياناتنا."
        if plant:
            note += f" إليك معلومات عن {plant} فقط:"
    return note

def _person_comparison_reply(user_query: str, lang: str, species_df=None, aliases_map: dict = None) -> str:
    info = _person_comparison_info(user_query, species_df, aliases_map)
    if not info:
        return ""
    note = _person_comparison_note(info, lang)
    if info.get("plant"):
        return note  # generate() appends the plant-only answer after it
    offer = {
        "fr": "Posez-moi une question sur une plante, et je vous réponds volontiers.",
        "en": "Ask me about a plant instead, and I'll gladly answer.",
        "ar": "اسألني عن نبتة بدلاً من ذلك، وسأجيبك بكل سرور.",
    }.get(lang, "")
    return f"{note}\n\n{offer}" if offer else note

def _plant_only_query(user_query: str, plant: str):
    """Turn a plant-vs-person comparison into a plant-only question,
    keeping the aspect the user asked about (فوائد / سمية / أوراق...)."""
    q = _normalize_query(user_query)
    if any(k in q for k in ("سميه", "اضرار", "خطر", "toxic", "toxique", "danger")):
        return f"ما هي أضرار واحتياطات استعمال نبتة {plant}؟", ["toxicity"]
    if any(k in q for k in ("تحضير", "طريقه استعمال", "كيف يستعمل", "preparer", "préparer", "how to use", "prepare")):
        return f"كيف تُحضَّر وتُستعمل نبتة {plant}؟", ["preparation"]
    if any(k in q for k in ("اوراق", "أوراق", "شكل", "feuille", "leaf", "leaves")):
        return f"ما شكل أوراق نبتة {plant} وما اسمها العلمي؟", ["identification"]
    if any(k in q for k in ("فوائد", "منافع", "bienfait", "benefit", "vertus")):
        return f"ما هي فوائد واستعمالات نبتة {plant}؟", ["benefits"]
    return f"حدثني باختصار عن نبتة {plant}: فوائدها واستعمالاتها واحتياطاتها.", ["general"]

# --- Greeting: reply warmly, never with the out-of-scope apology. ---
_GREETING_PATTERNS = [
    (r"السلام عليكم|سلام عليكم|وعليكم السلام", "salaam"),
    (r"صباح الخير|صباح النور", "morning_ar"),
    (r"مساء الخير|مساء النور", "evening_ar"),
    (r"مرحبا|أهلا|اهلا|سلام|لاباس|كيف حالك|كيفاش راك|كيف داير", "hello_ar"),
    (r"bonjour|bonsoir|salut|coucou", "hello_fr"),
    (r"hello|hi|hey|good morning|good afternoon|good evening", "hello_en"),
    (r"شكرا|بارك الله فيك|merci|thank you|thanks", "thanks"),
]
_GREETING_SOCIAL_WORDS = {
    "ورحمة", "الله", "وبركاته", "كيف", "حالك", "حالكم", "لاباس", "بخير", "الحمد", "لله",
    "comment", "allez", "vous", "ca", "ça", "va", "how", "are", "you", "doing",
    "beaucoup", "very", "much", "لك", "جزيلا", "وسهلا", "بك", "بكم",
}

def _greeting_kind(query: str):
    """(kind, is_greeting_only) or (None, False)."""
    norm = _normalize_name(query)
    if not norm:
        return None, False
    for pattern, kind in _GREETING_PATTERNS:
        m = re.search(rf"(?<![A-Za-z\u0621-\u064a\u066e-\u06d3])(?:{pattern})(?![A-Za-z\u0621-\u064a\u066e-\u06d3])",
                      str(query or ""), flags=re.IGNORECASE)
        if not m:
            continue
        rest = _normalize_name(str(query)[:m.start()] + " " + str(query)[m.end():])
        _social_norm = {_normalize_name(w) for w in _GREETING_SOCIAL_WORDS}
        rest_words = [w for w in rest.split() if _normalize_name(w) not in _social_norm]
        return kind, len(rest_words) == 0
    return None, False

def _greeting_reply(query: str, lang: str) -> str:
    kind, only = _greeting_kind(query)
    if not kind or not only:
        return ""
    if kind == "salaam":
        return "وعليكم السلام ورحمة الله وبركاته 🌿 كيف أستطيع مساعدتك في النباتات اليوم؟"
    if kind == "morning_ar":
        return "صباح النور 🌿 كيف أستطيع مساعدتك في النباتات اليوم؟"
    if kind == "evening_ar":
        return "مساء النور 🌿 كيف أستطيع مساعدتك في النباتات اليوم؟"
    if kind == "thanks":
        return {"fr": "Avec plaisir 🌿 Posez-moi une question sur une plante quand vous voulez.",
                "en": "You're welcome 🌿 Ask me about a plant whenever you like."}.get(
                    lang, "العفو 🌿 اسألني عن أي نبتة متى شئت.")
    if lang == "fr" or kind == "hello_fr":
        return "Bonjour et bienvenue 🌿 Comment puis-je vous aider avec les plantes aujourd'hui ?"
    if lang == "en" or kind == "hello_en":
        return "Hello and welcome 🌿 How can I help you with plants today?"
    return "مرحباً بك 🌿 كيف أستطيع مساعدتك في النباتات اليوم؟"

def _greeting_prefix(query: str, lang: str) -> str:
    """Warm greeting to prepend when a greeting precedes a real question."""
    kind, only = _greeting_kind(query)
    if not kind or only:
        return ""
    if kind == "salaam":
        return "وعليكم السلام ورحمة الله وبركاته. "
    if lang == "fr" or kind == "hello_fr":
        return "Bonjour. "
    if lang == "en" or kind == "hello_en":
        return "Hello. "
    return "مرحباً بك. "

# --- Off-topic: short apology, no answer. Deterministic strong keywords;
# the system prompt carries the same rule for everything else. Plant
# questions are exempt (plant words / DB name / active plant), except
# programming/math requests, which are off-topic even about plants. ---
_OFFTOPIC_STRONG = [
    r"اكتب (لي )?(كود|برنامج|سكريبت)", r"برمجة|مبرمج", r"\bpython\b|\bjavascript\b|\bjava\b|\bhtml\b|\bcss\b|\bsql\b",
    r"\bcode\b|\bprogrammer\b|\bscript\b", r"احسب لي|حل (لي )?(هذه )?(المعادلة|المسألة)|رياضيات|تكامل|مشتقة",
    r"كرة القدم|مباراة|الدوري|كأس العالم", r"\bfootball\b|\bsoccer\b",
    r"بيتكوين|عملات رقمية|بورصة|أسهم", r"\bbitcoin\b|\bcrypto\b|\bstock market\b",
    r"احك (لي )?نكتة|اكتب (لي )?(قصة|شعر|قصيدة|أغنية)", r"\bjoke\b|\bpoem\b|\bsong lyrics\b",
]
_OFFTOPIC_GENERAL = [
    r"سياسة|انتخابات|رئيس الدولة|حكومة|حرب|أخبار اليوم", r"\bpolitique\b|\bélection", r"\bpolitics\b|\belection\b",
    r"فيلم|مسلسل|أغنية|موسيقى|مغني", r"\bfilm\b|\bmovie\b|\bsong\b|\bmusic\b",
    r"طقس اليوم|درجة الحرارة اليوم|نشرة جوية", r"\bmétéo\b", r"\bweather forecast\b",
    r"عاصمة (فرنسا|المغرب|إسبانيا|إيطاليا|ألمانيا|مصر|الجزائر|تونس)", r"\bcapitale de\b", r"\bcapital of\b",
    r"من اخترع|من اكتشف|في أي سنة|تاريخ الحرب", r"\bqui a inventé\b", r"\bwho invented\b|\bwho discovered\b",
    r"ترجم (لي )?هذه الجملة|ترجمة هذه الجملة", r"\btraduis cette phrase\b", r"\btranslate this sentence\b",
    r"كم ثمن (الهاتف|السيارة|الحاسوب)|اشتري (هاتف|سيارة)", r"\bacheter un (téléphone|ordinateur)\b",
]
_PLANT_CONTEXT_WORDS = (
    "نبتة نبات عشبة أعشاب زعتر شيح شيبة أزير مورينغا زيتون سنط ورقة أوراق زهرة أزهار ثمرة ثمار بذور جذر جذور "
    "ساق زراعة غرس سقي تربة فوائد سمية تحضير استعمالات مركبات "
    "plante plantes herbe herbes botanique feuille feuilles fleur fleurs graine graines racine racines "
    "culture arrosage sol bienfaits toxicité préparation composés "
    "plant plants herb herbs botanical leaf leaves flower flowers seed seeds root roots "
    "cultivation watering soil benefits toxicity preparation compounds"
).split()

def _off_topic_reply(query: str, lang: str, species_df=None, aliases_map: dict = None,
                     fixed_species: str = "") -> str:
    q = str(query or "")
    q_low = q.lower()
    apology = _t(lang, "out_of_scope")
    if any(re.search(p, q_low, flags=re.IGNORECASE) for p in _OFFTOPIC_STRONG):
        return apology
    # "من هو محمد؟" / "who is Mohamed?" — a person question, not a plant one.
    m = re.search(r"(?:من هو|من هي|شكون هو|شكون هي|qui est|who is)\s+(.+?)[؟?.!]*$", q, flags=re.IGNORECASE)
    if m and _person_match(m.group(1)) and not _side_is_plant_db(m.group(1), species_df, aliases_map):
        return apology
    if not any(re.search(p, q_low, flags=re.IGNORECASE) for p in _OFFTOPIC_GENERAL):
        return ""
    # Plant context exempts general keywords (e.g. طقس مناسب لزراعة الزعتر).
    norm = _normalize_name(q)
    if any(_normalize_name(w) in norm.split() for w in _PLANT_CONTEXT_WORDS):
        return ""
    if fixed_species and re.search(r"هذه|هذا|cette|ce|cet|this|that", q_low):
        return ""
    try:
        if _find_db_name_mappings(q, species_df, aliases_map):
            return ""
    except Exception:
        pass
    return apology

def _generate_assistant_reply(
    user_query: str,
    history: list,
    lang: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict,
    fixed_species: str = ""
) -> str:
    # Greeting first: warm reply, never the out-of-scope apology.
    _greeting = _greeting_reply(user_query, lang)
    if _greeting:
        return _greeting
    _greet_prefix = _greeting_prefix(user_query, lang)
    # Plant-vs-person comparison: refuse the comparison briefly, then
    # answer ONLY about the plant side (name unavailable / not in DB).
    _person_info = _person_comparison_info(user_query, species_df, aliases_map)
    _person_note = ""
    effective_query = user_query
    effective_history = history
    intents = None
    if _person_info:
        if not _person_info.get("plant"):
            return _greet_prefix + _person_comparison_reply(
                user_query, lang, species_df, aliases_map)
        _person_note = _person_comparison_note(_person_info, lang)
        effective_query, intents = _plant_only_query(user_query, _person_info["plant"])
        effective_history = [dict(m) for m in (history or [])]
        for _m in reversed(effective_history):
            if _m.get("role") == "user" and _m.get("content") == user_query:
                _m["content"] = effective_query
                break
        else:
            effective_history.append({"role": "user", "content": effective_query})
    else:
        # Off-topic: short apology, no answer (deterministic keywords;
        # the system prompt carries the same rule for the rest).
        _off_topic = _off_topic_reply(user_query, lang, species_df, aliases_map, fixed_species)
        if _off_topic:
            return _greet_prefix + _off_topic
    gemini_key, groq_key = _get_api_keys()
    if not gemini_key and not groq_key:
        if _person_info:
            return _greet_prefix + _person_comparison_reply(
                user_query, lang, species_df, aliases_map)
        return _t(lang, "no_api_warn")

    if intents is None:
        intents = _detect_intents(user_query)
    db_context = _retrieve_relevant_db_context(
        query=effective_query,
        species_df=species_df,
        species_lookup=species_lookup,
        aliases_map=aliases_map,
        fixed_species=fixed_species,
        intents=intents
    )
    # Comparison with an undocumented species is allowed from general
    # knowledge (Hamza's rule), but the answer gets a deterministic
    # general-information label prepended below; DB name mapping in
    # db_context remains authoritative and URL stripping still applies.
    # Morphology fields do not exist in DB records: a morphology
    # comparison is general knowledge even when BOTH species records
    # were retrieved (previous check count<2 never fired then, so no
    # label was shown — live audit round 5).
    morphology_comparison = (
        not _person_info and "comparison" in intents and _is_morphology_query(user_query))
    comparison_general = (
        not _person_info and "comparison" in intents
        and (db_context.count("Scientific Name:") < 2 or morphology_comparison)
    )

    system_prompt = _build_system_prompt(lang=lang, db_context=db_context, fixed_species=fixed_species, intents=intents)
    if _person_info:
        system_prompt += (
            "\nPERSON COMPARISON OVERRIDE (CRITICAL): the user compared the plant "
            f"«{_person_info['plant']}» with «{_person_info['person']}», which is a "
            "person's name / not a plant and is not in the database. A short note "
            "saying the comparison is refused is already shown to the user before "
            "your answer — do NOT repeat it, do NOT mention or describe the person, "
            "and answer ONLY about the plant, briefly.\n"
        )

    errors = []
    reply = ""
    if gemini_key:
        reply, g_err = _call_gemini_rest(gemini_key, system_prompt, effective_history)
        if g_err:
            errors.append(g_err)
    if not reply and groq_key:
        reply, q_err = _call_groq_rest(groq_key, system_prompt, effective_history)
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
    reply = _strip_unverified_urls(reply, db_context)
    reply = _apply_morphology_guards(reply, db_context + " " + user_query)
    _mappings_now = _find_db_name_mappings(effective_query, species_df, aliases_map)
    if reply and not _person_info and any(m.get("ambiguous") for m in _mappings_now):
        # Bare السنط: deterministically list documented species and remove
        # any false "no documented data" claim.
        for _false in ("لا توجد معلومات موثقة", "لا توجد بيانات موثقة",
                       "غير موثق في قاعدة البيانات", "غير موثقة في قاعدة البيانات",
                       "no documented data", "not documented in the database",
                       "aucune donnée documentée"):
            reply = reply.replace(_false, "توجد أنواع موثقة في قاعدة البيانات")
        _amb = [m for m in _mappings_now if m.get("ambiguous")]
        if not all(m["sci"].lower() in reply.lower() for m in _amb[:3]):
            _lst = "، ".join(f"{m['name']} = {m['sci']}" for m in _amb[:5])
            _note = {
                "ar": f"ملاحظة: «السنط» وحده اسم يشمل أنواعاً موثقة عدة في قاعدة البيانات، منها: {_lst}. حدّد النوع المقصود للمقارنة الدقيقة.",
                "fr": f"Note : ce nom seul couvre plusieurs espèces documentées dans la base, dont : {_lst}. Précisez l'espèce visée.",
                "en": f"Note: that bare name covers several documented species in the database, including: {_lst}. Please specify which species you mean.",
            }.get(lang, "")
            if _note and _note not in reply:
                reply = f"{_note}\n\n{reply}"
    if not _person_info and "comparison" in intents and reply:
        # Deterministically ensure the second (mapped) species is named
        # by its scientific name, not only by its vernacular name.
        _fixed_low = str(fixed_species or "").replace("_", " ").lower()
        for _m in _mappings_now:
            if _m["sci"].lower() != _fixed_low and _m["sci"].lower() not in reply.lower():
                reply = f"{_m['name']} = {_m['sci']}.\n\n{reply}"
    if "distribution" in intents and reply:
        _dlbl = {"ar": "ملاحظة: معلومات الانتشار التالية معلومة عامة ليست من قاعدة بيانات المشروع ما لم تكن موثقة في البطاقة.",
                 "fr": "Note : les informations de répartition ci-dessous sont une information générale, elle ne provient pas de la base de données du projet sauf mention documentée.",
                 "en": "Note: the distribution information below is general information, not from the project database unless documented in the sheet."}.get(lang, "")
        if _dlbl and _dlbl not in reply and "ليست من قاعدة بيانات المشروع" not in reply:
            reply = f"{_dlbl}\n\n{reply}"
    if comparison_general and reply:
        _labels = _MORPHOLOGY_GENERAL_LABEL if morphology_comparison else _GENERAL_KNOWLEDGE_LABEL
        label = _labels.get(lang, _labels["en"])
        if label not in reply:
            reply = f"{label}\n\n{reply}"
    if _person_note and reply:
        reply = f"{_person_note}\n\n{reply}"
    if _greet_prefix and reply:
        reply = _greet_prefix + reply
    return reply

def _flora_chat_style(theme: str = "dark", lang: str = "ar"):
    # Unified botanical palette shared with the app redesign:
    # deep green + emerald + warm sand. Streamlit CSS only, no assets.
    _fab_label = {"ar": "العشاب", "fr": "L'herboriste", "en": "Herbalist"}.get(lang, "Herbalist")
    st.markdown("""<style>
    :root {
      --flora-deep:#063f2e; --flora-pine:#0a5c40; --flora-emerald:#0e9f6e;
      --flora-mint:#a7f3d0; --flora-sand:#e8dcc3; --flora-sand-soft:#f5ecd7;
      --flora-ink:#10231b; --flora-paper:#fbf8ef;
    }
    /* ---------- Header card ---------- */
    .flora-header {position:relative;overflow:hidden;text-align:center;
      background:
        radial-gradient(560px 220px at 88% -40%, rgba(232,220,195,.28), transparent 62%),
        radial-gradient(480px 240px at 8% 118%, rgba(14,159,110,.42), transparent 60%),
        linear-gradient(135deg, var(--flora-deep) 0%, var(--flora-pine) 52%, #0b6e4f 100%);
      border:1px solid rgba(232,220,195,.42);border-radius:24px;
      padding:26px 22px 22px;margin:8px 0 14px;
      box-shadow:0 16px 36px rgba(3,32,23,.38), inset 0 1px 0 rgba(255,255,255,.14);}
    .flora-header::after {content:"";position:absolute;inset-inline:0;bottom:0;height:4px;
      background:linear-gradient(90deg, transparent, var(--flora-sand), var(--flora-emerald), transparent);}
    .flora-header .flora-badge {display:inline-block;background:rgba(245,236,215,.14);
      border:1px solid rgba(232,220,195,.55);color:var(--flora-sand-soft);
      border-radius:999px;padding:4px 16px;font-size:.82rem;font-weight:700;
      letter-spacing:.04em;margin-bottom:12px;backdrop-filter:blur(3px);}
    .flora-title {font-size:clamp(1.6rem,4.5vw,2.25rem);font-weight:800;color:#ffffff;
      letter-spacing:-.02em;line-height:1.3;text-wrap:balance;}
    .flora-sub {color:#dff3e7;font-size:1rem;line-height:1.85;max-width:660px;margin:10px auto 0;text-wrap:balance;}
    .flora-species {display:inline-block;margin-top:14px;background:rgba(4,36,26,.55);
      border:1px solid rgba(232,220,195,.5);color:var(--flora-sand-soft);
      border-radius:999px;padding:5px 18px;font-size:.95rem;font-weight:600;}
    .flora-hint {text-align:center;color:var(--flora-sand);font-size:.88rem;font-weight:600;
      margin:2px auto 12px;background:rgba(232,220,195,.10);
      border:1px solid rgba(232,220,195,.28);border-radius:999px;
      padding:5px 16px;width:fit-content;max-width:94%;}
    /* ---------- Layout shell ---------- */
    [class*="st-key-flora_ui_"] {min-width:0;max-width:920px;margin-inline:auto;}
    [class*="st-key-flora_ui_"] [data-testid="stVerticalBlockBorderWrapper"] {
      border-radius:22px!important;border:1px solid rgba(167,243,208,.26)!important;
      background:linear-gradient(180deg, rgba(6,63,46,.34), rgba(10,35,27,.55))!important;
      box-shadow:inset 0 1px 0 rgba(255,255,255,.06), 0 10px 26px rgba(3,32,23,.25);}
    [class*="st-key-flora_ui_"] [data-testid="stVerticalBlockBorderWrapper"] > div {
      scrollbar-width:thin;scrollbar-color:rgba(14,159,110,.65) transparent;}
    /* Quick-prompt row wraps instead of squeezing on phones */
    [class*="st-key-flora_ui_"] [data-testid="stHorizontalBlock"] {flex-wrap:wrap;gap:.55rem!important;}
    [class*="st-key-flora_ui_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex:1 1 210px!important;min-width:min(210px,100%)!important;width:auto!important;}
    /* ---------- Chat bubbles ---------- */
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"] {background:transparent!important;
      border:0!important;box-shadow:none!important;padding:9px 8px!important;
      align-items:flex-start;gap:.65rem;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageAvatarUser"],
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageAvatarAssistant"] {
      border-radius:50%!important;flex:0 0 auto;
      box-shadow:0 4px 12px rgba(3,32,23,.35);}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageAvatarUser"] {
      background:linear-gradient(135deg,var(--flora-emerald),var(--flora-pine))!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageAvatarAssistant"] {
      background:linear-gradient(135deg,var(--flora-sand-soft),var(--flora-sand))!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction:row-reverse;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
      flex:0 1 auto;width:auto;max-width:80%;
      background:linear-gradient(135deg,#0e9f6e,#0a6b4a);
      border:1px solid rgba(167,243,208,.55);border-radius:20px 20px 6px 20px;
      padding:12px 17px;color:#ffffff!important;
      box-shadow:0 8px 20px rgba(6,63,46,.35);}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
      flex:0 1 auto;width:auto;max-width:87%;
      background:linear-gradient(180deg,var(--flora-paper),var(--flora-sand-soft));
      border:1px solid rgba(232,220,195,.85);border-radius:20px 20px 20px 6px;
      padding:12px 17px;color:var(--flora-ink)!important;
      box-shadow:0 8px 20px rgba(3,32,23,.22);}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] {
      line-height:1.9;font-size:1.02rem;min-width:0;overflow-wrap:anywhere;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] p {margin:0 0 .45em;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] p:last-child {margin-bottom:0;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] ul,
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] ol {margin:.25em 0 .5em;padding-inline-start:1.35em;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] li {margin:.18em 0;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] h1,
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] h2,
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] h3 {
      color:var(--flora-pine);font-size:1.08rem;margin:.4em 0 .3em;}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] strong {color:var(--flora-deep);}
    [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] a {color:#0a6b4a;text-underline-offset:2px;}
    /* ---------- Input ---------- */
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] {border-radius:999px!important;
      background:rgba(4,36,26,.82)!important;
      border:1.5px solid rgba(232,220,195,.5)!important;padding:3px 4px 3px 12px!important;
      box-shadow:0 10px 24px rgba(3,32,23,.32);
      transition:border-color .18s ease, box-shadow .18s ease;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"]:focus-within {
      border-color:var(--flora-emerald)!important;
      box-shadow:0 0 0 3px rgba(14,159,110,.28), 0 10px 24px rgba(3,32,23,.32);}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] > div,
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] [data-baseweb="textarea"],
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] [data-baseweb="base-input"] {
      background:transparent!important;border:none!important;box-shadow:none!important;
      border-radius:999px!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] textarea {
      background:transparent!important;border:none!important;box-shadow:none!important;
      outline:none!important;color:#ffffff!important;font-size:16px!important;
      line-height:1.35!important;padding:6px 4px!important;min-height:34px!important;height:34px!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] textarea::placeholder {color:rgba(232,220,195,.72)!important;}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] button {
      background:linear-gradient(135deg,var(--flora-emerald),var(--flora-pine))!important;
      color:#ffffff!important;border-radius:50%!important;
      min-width:38px;min-height:38px;width:38px;height:38px;box-shadow:0 5px 14px rgba(6,63,46,.45);}
    [class*="st-key-flora_ui_"] [data-testid="stChatInput"] button:hover {filter:brightness(1.1);}
    /* ---------- Quick-prompt chips & buttons ---------- */
    [class*="st-key-flora_ui_"] .stButton button {border-radius:999px!important;
      border:1.5px solid rgba(232,220,195,.42)!important;
      background:rgba(232,220,195,.09)!important;color:var(--flora-sand-soft)!important;
      font-size:.9rem!important;font-weight:650!important;white-space:normal!important;
      line-height:1.6!important;padding:10px 16px!important;min-height:48px;width:100%;
      box-shadow:0 4px 14px rgba(3,32,23,.20);
      transition:background .18s ease,border-color .18s ease,transform .18s ease,box-shadow .18s ease;}
    [class*="st-key-flora_ui_"] .stButton button:hover {
      border-color:var(--flora-emerald)!important;
      background:linear-gradient(135deg,rgba(14,159,110,.85),rgba(10,92,64,.9))!important;
      color:#ffffff!important;transform:translateY(-1px);
      box-shadow:0 8px 20px rgba(6,63,46,.38);}
    [class*="st-key-flora_ui_"] .stButton button:active {transform:translateY(0) scale(.99);}
    [class*="st-key-flora_ui_"] .stButton button:focus-visible {
      outline:3px solid var(--flora-mint)!important;outline-offset:2px;}
    /* Clear-chat: quieter than the chips */
    [class*="st-key-"][class*="_clear"] .stButton button,
    [class*="st-key-"][class*="_clear"] button {
      background:transparent!important;border-color:rgba(232,220,195,.3)!important;
      color:rgba(245,236,215,.82)!important;box-shadow:none!important;
      width:auto!important;min-height:44px;padding-inline:20px!important;}
    /* ---------- Welcome / empty state ---------- */
    .flora-empty {text-align:center;padding:38px 20px 30px;margin:6px;
      border:1.5px dashed rgba(232,220,195,.38);border-radius:20px;
      background:radial-gradient(420px 180px at 50% 0%, rgba(14,159,110,.20), transparent 65%);}
    .flora-empty .flora-empty-icon {display:inline-flex;align-items:center;justify-content:center;
      width:72px;height:72px;border-radius:50%;font-size:2.3rem;line-height:1;margin-bottom:14px;
      background:linear-gradient(135deg,var(--flora-sand-soft),var(--flora-sand));
      box-shadow:0 10px 24px rgba(3,32,23,.30);}
    .flora-empty .flora-empty-title {color:#ffffff;font-size:1.28rem;font-weight:800;margin-bottom:8px;}
    .flora-empty .flora-empty-body {color:#dff3e7;font-size:1rem;line-height:1.9;max-width:540px;margin:0 auto;text-wrap:balance;}
    /* ---------- Spinner ---------- */
    [class*="st-key-flora_ui_"] [data-testid="stSpinner"] {color:var(--flora-mint)!important;}

    /* ---------- L3CHAB floating button (WhatsApp-style) ---------- */
    .st-key-l3chab_fab {position:fixed!important;
      right:calc(18px + env(safe-area-inset-right,0px));
      bottom:calc(98px + env(safe-area-inset-bottom,0px));
      z-index:999991!important;width:auto!important;}
    .st-key-l3chab_fab button {width:64px!important;height:64px!important;min-height:64px!important;
      border-radius:50%!important;border:2px solid rgba(232,220,195,.75)!important;
      background:radial-gradient(circle at 32% 28%, #17c98a, #0e9f6e 45%, #063f2e 100%)!important;
      color:#ffffff!important;font-size:1.75rem!important;line-height:1!important;
      padding:0!important;box-shadow:0 14px 32px rgba(3,32,23,.55), 0 0 0 6px rgba(14,159,110,.18)!important;
      transition:transform .18s ease, box-shadow .18s ease;}
    .st-key-l3chab_fab button:hover {transform:translateY(-2px) scale(1.05);
      box-shadow:0 18px 38px rgba(3,32,23,.6), 0 0 0 9px rgba(14,159,110,.24)!important;}
    .st-key-l3chab_fab button:active {transform:scale(.97);}
    .st-key-l3chab_fab button:focus-visible {outline:3px solid var(--flora-mint)!important;outline-offset:3px;}
    .st-key-l3chab_fab::after {content:"__FAB_LABEL__";position:absolute;right:50%;bottom:-20px;
      transform:translateX(50%);background:rgba(6,63,46,.92);color:var(--flora-sand-soft);
      border:1px solid rgba(232,220,195,.5);border-radius:999px;padding:1px 10px;
      font-size:.72rem;font-weight:800;white-space:nowrap;pointer-events:none;
      box-shadow:0 6px 14px rgba(3,32,23,.4);}
    @keyframes l3chab-pulse {0%{box-shadow:0 14px 32px rgba(3,32,23,.55),0 0 0 0 rgba(14,159,110,.45);}
      70%{box-shadow:0 14px 32px rgba(3,32,23,.55),0 0 0 16px rgba(14,159,110,0);}
      100%{box-shadow:0 14px 32px rgba(3,32,23,.55),0 0 0 0 rgba(14,159,110,0);}}
    .st-key-l3chab_fab button {animation:l3chab-pulse 2.6s ease-out infinite;}
    /* ---------- L3CHAB floating panel ---------- */
    .st-key-l3chab_panel {position:fixed!important;
      right:calc(16px + env(safe-area-inset-right,0px));
      bottom:calc(16px + env(safe-area-inset-bottom,0px));
      width:min(520px, calc(100vw - 24px))!important;
      height:min(820px, calc(100dvh - 32px));
      max-height:calc(100dvh - 32px);
      overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin;
      z-index:999990!important;border-radius:26px;
      background:linear-gradient(180deg, rgba(8,47,35,.98), rgba(6,32,24,.98));
      border:1.5px solid rgba(232,220,195,.45);
      box-shadow:0 28px 64px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.08);
      padding:12px 16px 12px;}
    /* Panel inner layout: header row fixed at top, chat scrolls, input pinned bottom */
    .st-key-l3chab_panel > div[data-testid="stVerticalBlock"] {
      height:100%;display:flex;flex-direction:column;gap:.35rem;}
    .st-key-l3chab_panel [data-testid="stHorizontalBlock"] {
      flex-direction:row!important;flex-wrap:nowrap!important;align-items:center;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] {
      flex:1 1 auto;min-height:0;display:flex;flex-direction:column;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] > div[data-testid="stVerticalBlock"] {
      flex:1 1 auto;min-height:0;display:flex;flex-direction:column;gap:.35rem;}
    .st-key-l3chab_panel [data-testid="stVerticalBlockBorderWrapper"] {
      flex:1 1 auto;min-height:140px;height:auto!important;overflow:hidden;}
    .st-key-l3chab_panel [data-testid="stVerticalBlockBorderWrapper"] > div {
      height:100%!important;max-height:100%!important;overflow-y:auto!important;}
    .st-key-l3chab_panel [data-testid="stChatInput"] {
      position:sticky;bottom:0;z-index:6;flex:0 0 auto;}
    .st-key-l3chab_panel .flora-header {padding:18px 16px 15px;border-radius:20px;margin:2px 0 10px;}
    .st-key-l3chab_panel .flora-title {font-size:1.45rem;}
    .st-key-l3chab_panel .flora-sub {font-size:.92rem;line-height:1.75;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] {max-width:100%;}
    .st-key-l3chab_panel .flora-empty {padding:24px 14px 18px;}
    .st-key-l3chab_general button {
      border-radius:999px!important;min-height:44px!important;font-weight:750!important;}
    /* Close: clear circular ✕ only, no text */
    .st-key-l3chab_close {flex:0 0 auto!important;width:auto!important;}
    .st-key-l3chab_close button {
      width:44px!important;height:44px!important;min-height:44px!important;
      border-radius:50%!important;padding:0!important;
      font-size:1.3rem!important;font-weight:800!important;line-height:1!important;
      color:#ffffff!important;
      background:rgba(220,38,38,.88)!important;
      border:1.5px solid rgba(255,255,255,.65)!important;
      box-shadow:0 8px 20px rgba(0,0,0,.45)!important;}
    .st-key-l3chab_close button:hover {background:#dc2626!important;filter:brightness(1.12);}
    /* ---------- Ask-L3CHAB call-to-action under a plant ---------- */
    .l3chab-cta {text-align:center;margin:18px auto 6px;padding:18px 16px;max-width:640px;
      border-radius:22px;border:1.5px dashed rgba(232,220,195,.45);
      background:radial-gradient(420px 160px at 50% 0%, rgba(14,159,110,.22), transparent 65%),
                 linear-gradient(180deg, rgba(6,63,46,.4), rgba(10,35,27,.5));}
    .l3chab-cta .l3chab-cta-icon {font-size:2rem;line-height:1;}
    .l3chab-cta .l3chab-cta-hint {color:#dff3e7;font-size:.95rem;line-height:1.85;margin-top:6px;}
    [class*="st-key-l3chab_ask_"] button {border-radius:999px!important;min-height:52px!important;
      font-size:1.05rem!important;font-weight:800!important;color:#ffffff!important;
      border:1.5px solid rgba(232,220,195,.6)!important;
      background:linear-gradient(135deg,#0e9f6e,#0a5c40)!important;
      box-shadow:0 12px 26px rgba(6,63,46,.45)!important;}
    [class*="st-key-l3chab_ask_"] button:hover {filter:brightness(1.12);}
    /* ---------- Mobile ---------- */
    @media (max-width:640px) {
      .flora-header {padding:20px 15px 17px;border-radius:20px;margin-bottom:11px;}
      .flora-sub {font-size:.95rem;line-height:1.8;}
      .flora-hint {font-size:.83rem;}
      [class*="st-key-flora_ui_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        flex:1 1 46%!important;min-width:min(46%,100%)!important;}
      [class*="st-key-flora_ui_"] .stButton button {font-size:.86rem!important;padding:10px 12px!important;}
      [class*="st-key-flora_ui_"] [data-testid="stChatMessage"] {padding:8px 4px!important;gap:.5rem;}
      [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
      [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
        max-width:93%;padding:11px 14px;}
      [class*="st-key-flora_ui_"] [data-testid="stChatMessageContent"] {font-size:1rem;line-height:1.85;}
      .flora-empty {padding:30px 14px 24px;}
      .flora-empty .flora-empty-icon {width:62px;height:62px;font-size:2rem;}
      .st-key-l3chab_fab {right:calc(14px + env(safe-area-inset-right,0px));bottom:calc(94px + env(safe-area-inset-bottom,0px));}
      .st-key-l3chab_fab button {width:60px!important;height:60px!important;min-height:60px!important;}
      .st-key-l3chab_panel {right:8px;left:8px;bottom:calc(10px + env(safe-area-inset-bottom,0px));width:auto!important;height:min(860px, calc(100dvh - 20px));max-height:calc(100dvh - 20px);padding:10px 12px;border-radius:22px;}
    }
    @media (prefers-reduced-motion:reduce) {
      [class*="st-key-flora_ui_"] .stButton button,
      [class*="st-key-flora_ui_"] [data-testid="stChatInput"] {transition:none!important;}
      [class*="st-key-flora_ui_"] .stButton button:hover {transform:none;}
      .st-key-l3chab_fab button {animation:none;}
    }
    </style>""", unsafe_allow_html=True)
    if theme == "light":
        st.markdown("""<style>
    :root { --l3chab-name:#0b3d2c; }
    .st-key-l3chab_panel {
      background:linear-gradient(180deg,#ffffff,#eaf5ee)!important;
      border-color:rgba(11,110,79,.45)!important;
      box-shadow:0 28px 64px rgba(6,63,46,.30)!important;}
    .st-key-l3chab_panel [data-testid="stVerticalBlockBorderWrapper"] {
      background:linear-gradient(180deg,#f4faf6,#e7f3ec)!important;
      border-color:rgba(11,110,79,.30)!important;}
    .st-key-l3chab_panel [data-testid="stChatInput"] {
      background:#ffffff!important;border-color:rgba(11,110,79,.5)!important;
      box-shadow:0 10px 24px rgba(6,63,46,.18)!important;}
    .st-key-l3chab_panel [data-testid="stChatInput"] textarea {color:#10231b!important;caret-color:#10231b!important;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"],
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] * {
      color:#10231b!important;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
      background:linear-gradient(180deg,#ffffff,#f3ead2)!important;border-color:rgba(11,110,79,.35)!important;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * {
      color:#ffffff!important;}
    .st-key-l3chab_panel [class*="st-key-flora_ui_"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
      background:linear-gradient(135deg,#0e9f6e,#0a6b4a)!important;}
    .st-key-l3chab_panel .flora-empty .flora-empty-title {color:#0b3d2c!important;}
    .st-key-l3chab_panel .flora-empty .flora-empty-body {color:#23483a!important;}
    .st-key-l3chab_panel [data-testid="stChatInput"] textarea::placeholder {color:#5b7a6c!important;}
    .st-key-l3chab_panel .flora-species {background:rgba(11,110,79,.12)!important;color:#0b3d2c!important;}
    .st-key-l3chab_panel .stButton button {color:#0b3d2c!important;}
    .st-key-l3chab_close button {color:#ffffff!important;}
    .l3chab-cta {background:linear-gradient(180deg,#ffffff,#eaf5ee)!important;
      border-color:rgba(11,110,79,.45)!important;}
    .l3chab-cta .l3chab-cta-hint {color:#23483a!important;}
    </style>""", unsafe_allow_html=True)
    st.markdown(f'<style>.st-key-l3chab_fab::after {{content:"{_fab_label}"!important;}}</style>', unsafe_allow_html=True)



def _flora_header(lang: str, page_dir: str, title_key: str, sub_key: str, species_name: str = ""):
    species_html = ""
    if species_name:
        species_html = f'<div><span class="flora-species">🌱 <i dir="ltr">{html.escape(species_name)}</i></span></div>'
    st.markdown(
        f'<div dir="{page_dir}" style="display:flex;align-items:center;gap:10px;padding:2px 4px 8px;">'
        f'<span style="display:inline-flex;align-items:center;justify-content:center;width:38px;height:38px;'
        f'border-radius:50%;background:linear-gradient(135deg,#10b981,#065f46);font-size:1.15rem;'
        f'box-shadow:0 4px 12px rgba(6,63,46,.45);">🌿</span>'
        f'<span style="font-size:1.15rem;font-weight:800;color:var(--l3chab-name,#ffffff);">{html.escape(_t(lang, "general_title"))}</span>'
        f'{species_html}</div>',
        unsafe_allow_html=True,
    )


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
    fixed_species: str = "",
    compact: bool = False
):
    if chat_state_key not in st.session_state:
        st.session_state[chat_state_key] = []

    with st.container(key=f"flora_ui_{widget_prefix}"):
        if page_dir == "rtl":
            st.markdown(f'<style>.st-key-flora_ui_{widget_prefix} [data-testid="stChatMessageContent"] {{direction:rtl;text-align:right;}} .st-key-flora_ui_{widget_prefix} textarea {{direction:rtl;text-align:right;}}</style>', unsafe_allow_html=True)
        triggered_prompt = None

        chat_container = st.container(height=300 if compact else 440, border=True)
        empty_welcome = None
        with chat_container:
            if not st.session_state[chat_state_key]:
                empty_welcome = st.empty()
            for msg in st.session_state[chat_state_key]:
                avatar = "🧑" if msg["role"] == "user" else "🌿"
                with st.chat_message(msg["role"], avatar=avatar):
                    _flora_display_message(msg["content"], msg["role"], page_dir)

        user_input = st.chat_input(_t(lang, "input_placeholder"), key=f"{widget_prefix}_input")
        active_question = triggered_prompt or user_input

        if active_question:
            if empty_welcome is not None:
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
    """Call-to-action under an identified/searched plant.

    The conversation itself lives in the floating L3CHAB panel
    (render_floating_assistant), pre-loaded with this species, so the
    user keeps one assistant everywhere instead of a chat block per plant.
    """
    clean_sp = species_raw.replace("_", " ").strip()
    safe_slug = re.sub(r"[^a-zA-Z0-9_]", "_", clean_sp)

    _flora_chat_style()
    st.markdown(
        f'<div class="l3chab-cta" dir="{page_dir}">'
        f'<div class="l3chab-cta-icon">🌿</div>'
        f'<div class="l3chab-cta-hint">{html.escape(_t(lang, "ask_plant_hint"))}</div></div>',
        unsafe_allow_html=True,
    )
    if st.button(
        _t(lang, "ask_plant_btn"),
        key=f"l3chab_ask_{key_prefix}_{safe_slug}_{lang}",
        use_container_width=True,
    ):
        st.session_state["l3chab_fixed_species"] = clean_sp
        st.session_state["l3chab_open"] = True
        st.rerun()


def render_floating_assistant(
    lang: str,
    page_dir: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict,
    theme: str = "dark"
):
    """L3CHAB as a WhatsApp-style floating circle, bottom-right.

    Visible on every view; tapping it toggles a chat panel anchored
    above it. If a plant was chosen via the ask-button, the panel is
    pre-loaded with that species (plant quick prompts + fixed context);
    otherwise it is the general botanical chat.
    """
    _flora_chat_style(theme=theme, lang=lang)
    if "l3chab_open" not in st.session_state:
        st.session_state["l3chab_open"] = False
    if "l3chab_fixed_species" not in st.session_state:
        st.session_state["l3chab_fixed_species"] = ""

    # The circle's only job is to open the panel: hide it while open.
    if not st.session_state["l3chab_open"]:
        if st.button("🌿", key="l3chab_fab", help=_t(lang, "fab_help")):
            st.session_state["l3chab_open"] = True
            st.rerun()
        return

    fixed_species = st.session_state.get("l3chab_fixed_species", "") or ""
    with st.container(key="l3chab_panel"):
        top_close, top_general = st.columns([0.16, 1], gap="small")
        with top_close:
            if st.button(_t(lang, "close_btn"), key="l3chab_close", help=_t(lang, "fab_help")):
                st.session_state["l3chab_open"] = False
                st.rerun()
        with top_general:
            if fixed_species and st.button(
                _t(lang, "general_chat_btn"), key="l3chab_general", use_container_width=True
            ):
                st.session_state["l3chab_fixed_species"] = ""
                st.rerun()

        if fixed_species:
            safe_slug = re.sub(r"[^a-zA-Z0-9_]", "_", fixed_species)
            _flora_header(lang, page_dir, "plant_chat_title", "plant_chat_sub",
                          species_name=fixed_species)
            _render_chat_interface(
                chat_state_key=f"floramind_plant_chat_panel_{safe_slug}",
                widget_prefix=f"panel_{safe_slug}",
                lang=lang,
                page_dir=page_dir,
                species_df=species_df,
                species_lookup=species_lookup,
                aliases_map=aliases_map,
                quick_prompts=[
                    _t(lang, "q1_plant"), _t(lang, "q2_plant"),
                    _t(lang, "q3_plant"), _t(lang, "q4_plant"),
                ],
                fixed_species=fixed_species,
                compact=True,
            )
        else:
            _flora_header(lang, page_dir, "general_title", "general_sub")
            _render_chat_interface(
                chat_state_key="floramind_general_chat_history",
                widget_prefix="general_ai",
                lang=lang,
                page_dir=page_dir,
                species_df=species_df,
                species_lookup=species_lookup,
                aliases_map=aliases_map,
                quick_prompts=[
                    _t(lang, "q1_gen"), _t(lang, "q2_gen"), _t(lang, "q3_gen"),
                ],
                fixed_species="",
                compact=True,
            )


def render_general_assistant_tab(
    lang: str,
    page_dir: str,
    species_df: pd.DataFrame,
    species_lookup: dict,
    aliases_map: dict
):
    """Kept for import compatibility; the app now uses the floating panel."""
    _flora_chat_style()
    _flora_header(lang, page_dir, "general_title", "general_sub")
    _render_chat_interface(
        chat_state_key="floramind_general_chat_history",
        widget_prefix="general_ai",
        lang=lang,
        page_dir=page_dir,
        species_df=species_df,
        species_lookup=species_lookup,
        aliases_map=aliases_map,
        quick_prompts=[
            _t(lang, "q1_gen"), _t(lang, "q2_gen"), _t(lang, "q3_gen"),
        ],
        fixed_species=""
    )
