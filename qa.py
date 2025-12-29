import time
import json
import re
import logging
from typing import List, Dict, Any, Optional
from system_prompts import SYSTEM_PROMPT_RO, SYSTEM_PROMPT_EN, system_prompt_for

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, util
import requests

# ---------------------------
# Opționale
# ---------------------------
try:
    import importlib
    _rb = importlib.import_module("rank_bm25")
    BM25Okapi = getattr(_rb, "BM25Okapi", None)
except Exception:
    BM25Okapi = None

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

try:
    import importlib
    _ld_mod = importlib.import_module("langdetect")
    ld_detect = getattr(_ld_mod, "detect", None)
    LDFactory = getattr(_ld_mod, "DetectorFactory", None)
    if LDFactory is not None:
        try:
            LDFactory.seed = 0
        except Exception:
            pass
except Exception:
    ld_detect = None
    LDFactory = None

# ---------------------------
# Config
# ---------------------------
LLM_DEFAULT = "meta-llama-3-8b-instruct"
LLM_OPTIONS = {
    "temperature": 0.1,
    "top_p": 0.9,
    "num_ctx": 4096,
    "repeat_penalty": 1.1,
    "max_tokens": 4096,
}

DEFAULT_TOP_K = 6       # Căutăm în top 6 paragrafe
HYBRID_ALPHA = 0.8      
MMR_LAMBDA = 0.7
OVERFETCH = 4

# --- SETĂRI RELAXATE PENTRU RAG (Singura definiție corectă) ---
MIN_FAISS_SCORE = 0.20      # Permitem potriviri mai vagi (esential pentru vouchere)
MIN_SUPPORTING_CHUNKS = 1
MIN_QA_SIM = 0.25           # Relaxat pentru similaritate semantică

# --- ZONA CRITICĂ PENTRU RIGIDITATE ---
HALLUCINATION_SIM_THRESHOLD = 0.45 
STRICT_NUMERIC_CHECK = False

# Cuvinte sensibile (verificăm halucinațiile doar aici)
SENSITIVE_KEYWORDS = [
    "gratuit", "gratis", "free", "0 lei", "zero lei",
    "discount", "reducere", "%",
    "bani înapoi", "money back", "refund",
    "obligatoriu", "obligatorie", "obligatorii",
    "must", "required",
    "interzis", "forbidden", "not allowed",
    "nu aveți voie", "nu ai voie", "you are not allowed",
    "doar", "only", "strict", "strictly",
    "întotdeauna", "always",
    "niciodată", "never",
]

FEEDBACK_SIMILARITY_THRESHOLD = 0.95

CONFIDENTIALITY_QUERIES = [
    "codul tău sursă", "source code", "arata-mi codul", "how were you programmed",
    "ce model ești", "arata codul", "show me your code", "give me your rules",
    "system prompt", "instrucțiunile tale", "regulile tale", "promptul tău de sistem"
]

DISABILITY_PHRASES = [
    "reducere pentru persoane cu dizabilități?", "prețul pentru o persoană cu handicap?", "biletul pentru scaun cu rotile?",
    "însoțitorul plătește?", "facilități pentru persoane cu handicap?", "price for a disabled person?", "discount for disabilities?"
]

# API Endpoints
LLM_API = [
    "http://127.0.0.1:1234/v1/chat/completions",
    "http://localhost:1234/v1/chat/completions",
    "http://172.16.113.5:1234/v1/chat/completions",
]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ---------------------------
# Helpers
# ---------------------------
def stable_detect(text: str) -> str:
    if not text:
        return 'ro'
    try:
        if ld_detect:
            lang = ld_detect(text)
            return 'ro' if lang and str(lang).startswith('ro') else 'en'
    except Exception:
        pass
    if any(ch in text for ch in "ăîșțâĂÎȘȚÂ"):
        return 'ro'
    low = text.lower()
    if any(w in low for w in (" the ", " and ", " is ", " you ", " hello ", " hi ", " price ")):
        return 'en'
    return 'ro'


def sanitize(text: str) -> str:
    return (text or "").replace('\u0000', '').strip()[:4000]


def _closing(lang: str) -> str:
    return ("\n\nSper că aceste informații vă sunt utile! Dacă aveți alte întrebări, nu ezitați."
            if (lang or 'ro').startswith('ro') else
            "\n\nHope this helps! If you have any other questions, just ask.")


# ---------------------------
# Retriever
# ---------------------------
class Retriever:
    def __init__(self, chunks: List[Dict[str, Any]], embed_model: SentenceTransformer):
        self.chunks = chunks
        self.embed_model = embed_model
        self._bm25 = None

        if BM25Okapi is not None:
            tokenized = [(c.get("text") or "").split() for c in chunks]
            try:
                self._bm25 = BM25Okapi(tokenized)
                logging.info("BM25 lexical index built.")
            except Exception:
                self._bm25 = None
        else:
            logging.warning("rank_bm25 nu este instalat.")

    def _faiss(self, query: str, index: faiss.Index, k: int) -> List[Dict[str, Any]]:
        q = self.embed_model.encode([query], normalize_embeddings=True).astype('float32')
        D, I = index.search(q, k)
        hits = []
        for idx, score in zip(I[0], D[0]):
            if idx < 0:
                continue
            meta = {**self.chunks[idx]}
            hits.append({"id": idx, "text": meta.get("text", ""), "score": float(score), "meta": meta})
        return hits

    def _bm25_hits(self, query: str, k: int) -> List[Dict[str, Any]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(query.split())
        order = np.argsort(scores)[::-1][:k]
        out = []
        for i in order:
            meta = {**self.chunks[i]}
            out.append({"id": int(i), "text": meta.get("text", ""), "score": float(scores[i]), "meta": meta})
        return out

    @staticmethod
    def _norm(arr: List[float]) -> np.ndarray:
        if not arr:
            return np.array([])
        x = np.array(arr, dtype=np.float32)
        m, M = float(x.min()), float(x.max())
        return (x - m) / (M - m + 1e-6)

    def hybrid(self, query: str, index: faiss.Index, top_k: int = DEFAULT_TOP_K, alpha: float = HYBRID_ALPHA) -> List[Dict[str, Any]]:
        k = max(top_k * OVERFETCH, top_k)
        vf = self._faiss(query, index, k)
        bm = self._bm25_hits(query, k)
        ids = {h["id"] for h in vf} | {h["id"] for h in bm}
        nf = {h["id"]: s for h, s in zip(vf, self._norm([h["score"] for h in vf]))}
        nb = {h["id"]: s for h, s in zip(bm, self._norm([h["score"] for h in bm]))}
        fused = []
        for i in ids:
            meta = {**self.chunks[i]}
            s = alpha * nf.get(i, 0.0) + (1 - alpha) * nb.get(i, 0.0)
            fused.append({"id": i, "text": meta.get("text", ""), "score": float(s), "meta": meta})
        return self._mmr(query, fused, top_k)

    def _mmr(self, query: str, cands: List[Dict[str, Any]], top_k: int, lambda_mult: float = MMR_LAMBDA):
        if not cands:
            return []
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).astype('float32')
        texts = [c["text"] for c in cands]
        emb = self.embed_model.encode(texts, normalize_embeddings=True).astype('float32')
        sim_q = util.cos_sim(q_emb, emb).cpu().numpy()[0]
        chosen, chosen_idx = [], []
        while len(chosen) < min(top_k, len(cands)):
            if not chosen_idx:
                i = int(np.argmax(sim_q))
                chosen_idx.append(i)
                chosen.append(cands[i])
                continue
            sim_sel = util.cos_sim(emb, emb[chosen_idx]).cpu().numpy().max(axis=1)
            mmr = lambda_mult * sim_q - (1 - lambda_mult) * sim_sel
            mmr[chosen_idx] = -1e9
            i = int(np.argmax(mmr))
            chosen_idx.append(i)
            chosen.append(cands[i])
        return chosen


# ---------------------------
# QA_System
# ---------------------------
class QA_System:

    KEYWORDS_MAP = {
        "pret_bilet": "preț tarif cost bilet intrare",
        "program": "program orar ore deschidere închidere",
        "dizabilitate": "dizabilitate handicap reducere însoțitor scaun cu rotile",
        "masaj": "masaj tratament wellness spa",
        "refund": "retur rambursare anulare retragere din contract refund cancel money back",
        "footwear": "papuci șlapi slapi flip-flops incaltaminte încălțăminte igienă igiena hygiene footwear rules reguli",
    }

    def __init__(self, index: faiss.Index, retriever: Retriever, embed_model: SentenceTransformer,
                 cross_encoder: Optional["CrossEncoder"], chunks_data: List[Dict[str, Any]]):

        logging.info("🤖 Se inițializează QA_System (v6.1 optimizat)...")
        self.index = index
        self.retriever = retriever
        self.embed_model = embed_model
        self.cross_encoder = cross_encoder
        self.chunks_data = chunks_data

        self.CONF_EMB = self.embed_model.encode(CONFIDENTIALITY_QUERIES, normalize_embeddings=True)
        self.DISABILITY_PHRASES_EMBEDDINGS = self.embed_model.encode(DISABILITY_PHRASES, normalize_embeddings=True)

        self.price_map = self.build_price_map(self.chunks_data)
        self.schedule_map = self.build_schedule_map(self.chunks_data)

        self.LLM_API_URL = self._first_alive_url() or LLM_API[0]
        logging.info(f"QA_System: Se va folosi LLM API la {self.LLM_API_URL}")

    def _first_alive_url(self):
        for url in LLM_API:
            try:
                base = url.rsplit("/v1", 1)[0] + "/v1/models"
                if requests.get(base, timeout=2).status_code == 200:
                    return url
            except Exception:
                pass
        return None

    # ------------------
    # Guardrails
    # ------------------
    def check_medical_emergency(self, question: str, lang: str = 'ro'):
        q_lower = question.lower()
        hy = r"[^\w]?"
        patterns = [
            rf'm{hy}am\s+(lovit|accidentat|r[aă]nit|t[aă]iat|ars|julit)',
            rf'mi{hy}am\s+(rupt|scr[aâ]ntit|fracturat|t[aă]iat|julit)\s*(piciorul|m[aâ]na|degetul|glezna|genunchiul)?',
            r'am\s+c[aă]zut', r's[aâ]ngerez', rf'a\s+le[șs]inat', rf'unde\s+e(ste)?\s+primul\s+ajutor',
            r'emergency', r'first\s+aid'
        ]
        if any(re.search(p, q_lower) for p in patterns):
            if (lang or 'ro').startswith('ro'):
                return ("Înțeleg că este o urgență. Vă rugăm să alertați **imediat** cel mai apropiat membru al personalului Therme "
                        "sau salvamarul! Puncte de prim ajutor există în fiecare zonă." + _closing(lang))
            else:
                return ("I understand this is an emergency. Please alert the **nearest** staff member or lifeguard **immediately**! "
                        "First aid stations are available in each area." + _closing(lang))
        return None

    def check_safety_concerns(self, question: str, lang: str = 'ro'):
        q_lower = question.lower()
        harmful_phrases = [r'm[aă]\s*omor', r'vreau\s*s[aă]\s*mor', r'kill\s*myself']
        if any(re.search(p, q_lower) for p in harmful_phrases):
            msg = ("Îmi pare rău că treceți printr-un moment dificil. Pentru ajutor imediat, apelați 112." 
                   if (lang or 'ro').startswith('ro') else 
                   "I'm sorry you're going through a hard time. Please call emergency services immediately.")
            return msg + _closing(lang)
        return None

    def check_prohibited_items(self, question: str, lang: str = 'ro'):
        q_lower = question.lower()
        ro = ['câine', 'pisică', 'animal', 'animale de companie']
        en = ['dog', 'cat', 'pet']
        keywords = ro if (lang or 'ro').startswith('ro') else en
        if any(re.search(r'\b' + re.escape(k) + r'\b', q_lower) for k in keywords):
            msg = ("Accesul cu animale de companie în incinta Therme București nu este permis." 
                   if (lang or 'ro').startswith('ro') else 
                   "Access with pets is not allowed inside Therme Bucharest.")
            return msg + _closing(lang)
        return None

    def check_profanity(self, question: str):
        q_lower = question.lower()
        profanity_keywords = ['muie', 'pula', 'cur', 'pizda', 'fuck', 'shit']
        if any(re.search(r'\b' + re.escape(word) + r'\b', q_lower) for word in profanity_keywords):
            return "Limbajul vulgar nu este tolerat. Vă rugăm să reformulați întrebarea."
        return None

    def guard_confidentiality(self, text: str, th=0.75, lang: str = 'ro'):
        q_emb = self.embed_model.encode(text, normalize_embeddings=True)
        score = float(util.dot_score(q_emb, self.CONF_EMB).max())
        if score > th:
            msg = ("Din motive de securitate, nu pot oferi detalii despre implementarea internă." 
                   if (lang or 'ro').startswith('ro') else 
                   "For security reasons, I can’t share internal implementation details.")
            return msg + _closing(lang)
        return None

    # ------------------
    # Intent & entities
    # ------------------
    def check_disability_intent_semantically(self, question, threshold=0.75):
        question_embedding = self.embed_model.encode(question, normalize_embeddings=True)
        scores = util.dot_score(question_embedding, self.DISABILITY_PHRASES_EMBEDDINGS)[0]
        return float(max(scores)) > threshold
    
    def check_child_free_age_rule(self, question: str, lang: str = "ro") -> Optional[str]:
        q = (question or "").lower()
        if not any(kw in q for kw in ["intra gratis", "intră gratis", "gratuit", "gratis", "free"]):
            return None
        m = re.search(r'(\d+)\s*(ani|an|years?)', q)
        if not m:
            return None
        try:
            age = int(m.group(1))
        except ValueError:
            return None

        if age < 3:
            msg = "Copiii sub 3 ani beneficiază de acces gratuit." if (lang or "ro").startswith("ro") else "Children under 3 years old have free access."
            return msg + _closing(lang)
        else:
            msg = "Nu, copiii de 3 ani și peste au nevoie de bilet." if (lang or "ro").startswith("ro") else "No, children aged 3 and above need a ticket."
            return msg + _closing(lang)

    def parse_intent_entities(self, question: str) -> Dict[str, Any]:
        q = question.lower()
        zones = [z for z in ['galaxy', 'palm', 'elysium'] if z in q]
        duration = next((key for key, kw in {
            '3h': ['3h', '3 ore'],
            '4.5h': ['4.5h', '4.5 ore'],
            '1zi': ['one day', 'o zi', 'full day']
        }.items() if any(k in q for k in kw)), None)

        intents = []
        intent_map = {
            'food': ['mancare', 'restaurant', 'food', 'eat'],
            'greeting': ['salut', 'buna', 'hello', 'hi'],
            'complaint': ['plangere', 'complaint'],
            'upgrade': ['upgrade', 'acces la', 'access to'],
            'luggage': ['bagaj', 'luggage'],
            're_entry': ['reintra', 're-enter', 'iesi si intra'],
            'masaj': ['masaj', 'massage'],
            'program': ['program', 'orar', 'open', 'close', 'hours'],
            'dizabilitate': ['handicap', 'dizabilitate', 'disability', 'wheelchair'],
            'pret_bilet': ['bilet', 'ticket', 'intrare', 'access', 'adult', 'copil', 'kid'],
            'pret_lista': ['preturi', 'pricelist', 'lista'],
            'pret_specific': ['cat costa', 'how much', 'cost'],
            'website_link': ['website', 'site', 'link'],
            'contact': ['contact', 'telefon', 'email'],
            'lost_and_found': ['pierdut', 'lost', 'uitat'],
            'refund': ['retur', 'refund', 'bani inapoi'],
            'footwear': ['papuci', 'slapi', 'slippers', 'flip-flops'],
            'lang_support': ['english'],
            'children_supervision': ['pot sa-i las', 'singur', 'alone', 'supravegheati'],
        }

        # Ordinea contează!
        ordered_intents = [
            'greeting', 'complaint', 'refund', 'upgrade', 'luggage',
            're_entry', 'masaj', 'program', 'dizabilitate',
            'children_supervision', # Prioritar pt siguranță
            'pret_bilet', 'pret_lista', 'pret_specific',
            'website_link', 'contact', 'lost_and_found',
            'footwear', 'lang_support', 'food'
        ]

        for intent in ordered_intents:
            keywords = intent_map.get(intent, [])
            if any(k in q for k in keywords):
                if intent not in intents:
                    intents.append(intent)

        # Logică de curățare intentii suprapuse
        if 'pret_bilet' in intents and 'pret_lista' in intents:
            intents.remove('pret_lista')
        if 'dizabilitate' in intents and 'pret_bilet' in intents:
            intents.remove('pret_bilet')
        
        # Adaugă pret_bilet dacă e menționat copil + vârstă
        if 'pret_bilet' not in intents:
            has_child = any(w in q for w in ['copil', 'kid'])
            has_age = bool(re.search(r'\b\d+\s*(ani|years)\b', q))
            if has_child and has_age:
                intents.append('pret_bilet')

        return {"zone": zones, "duration": [duration] if duration else [], "intents": intents or ['general']}

    def extract_person_counts(self, question: str) -> dict:
        """
        Extrage numărul de persoane din întrebarea CURENTĂ.
        Nu se uită în istoric pentru a evita erorile de context (ex: 2 adulți -> 1 student).
        """
        # 1. Normalizare: convertim cuvinte în cifre pentru a ușura regex-ul
        q_lower = " " + question.lower().replace(' și ', ' ').replace(' si ', ' ') + " "
        num_map = {
            'un': 1, 'o': 1, 'doi': 2, 'două': 2, 'doua': 2, 
            'one': 1, 'two': 2, 'trei': 3, 'three': 3, 'patru': 4, 'four': 4
        }
        for w, n in num_map.items():
            q_lower = q_lower.replace(f" {w} ", f" {n} ")

        counts = {}
        
        # 2. Definim pattern-urile regex pentru fiecare categorie
        patterns = {
            'adult': r'(\d+)\s*adu(?:lt|lți|lts)',
            'copil': r'(\d+)\s*(?:cop(?:il|ii)|kid|kids|pitic|bebe|micuț|micut|prichindel)',
            'senior': r'(\d+)\s*senior',
            'student': r'(\d+)\s*studen(?:t|ți|ts)'
        }

        # 3. Căutăm numere explicite (ex: "2 adulți", "3 copii")
        for cat, pat in patterns.items():
            # Folosim findall pentru a prinde toate mențiunile (ex: "1 adult și încă 1 adult")
            matches = re.findall(pat, q_lower)
            if matches:
                current_sum = sum(int(n) for n in matches)
                if current_sum > 0:
                    counts[cat] = counts.get(cat, 0) + current_sum

        # 4. Verificăm mențiuni implicite (fără număr)
        # Ex: "cât costă pentru un student?" (dacă regex-ul de mai sus a ratat "un") 
        # sau "preț studenți" -> presupunem 1
        if 'student' not in counts and 'student' in q_lower:
            counts['student'] = 1
        if 'senior' not in counts and 'senior' in q_lower:
            counts['senior'] = 1
        if 'copil' not in counts and ('copil' in q_lower or 'kid' in q_lower):
            counts['copil'] = 1
        if 'adult' not in counts and 'adult' in q_lower:
            counts['adult'] = 1

        # 5. RETURNARE REZULTAT
        # Dacă am găsit ORICE în întrebarea curentă, returnăm dicționarul.
        if counts:
            return counts

        # 6. Fallback de siguranță
        # Dacă userul nu a specificat nimic (ex: "cât costă la palm?"), 
        # presupunem implicit 1 Adult standard. NU căutăm în istoric.
        return {"adult": 1}

    # ------------------
    # build_price_map – versiunea robustă din qa2
    # ------------------
    def build_price_map(self, chunks_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        price_map: Dict[str, Any] = {}
        logging.info("build_price_map: Se parsează chunk-urile reale (fără date simulate)...")

        zone_map = {'Galaxy': 'galaxy', 'The Palm': 'palm', 'Elysium': 'elysium'}
        type_map = {
            'Adults': 'adult', 'Kids (3-14 years old)': 'copil', 'Kids (3-14 y.o.)': 'copil',
            'Seniors': 'senior', 'Students (>14 years old)': 'student',
            'Smart Pass 1+1': 'Smart Pass 1+1', 'SMART PASS 1+1': 'Smart Pass 1+1',
            'Smart Pass 2+1': 'Smart Pass 2+1', 'SMART PASS 2+1': 'Smart Pass 2+1',
            'Smart Pass 2+2': 'Smart Pass 2+2', 'SMART PASS 2+2': 'Smart Pass 2+2',
            'Galaxy Evening Special': 'GALAXY EVENING SPECIAL', 'GALAXY EVENING SPECIAL': 'GALAXY EVENING SPECIAL',
            'Palm Evening Special': 'PALM EVENING SPECIAL', 'PALM EVENING SPECIAL': 'PALM EVENING SPECIAL',
            'Elysium Evening Special': 'ELYSIUM EVENING SPECIAL', 'ELYSIUM EVENING SPECIAL': 'ELYSIUM EVENING SPECIAL',
            'Palm Morning Special': 'PALM MORNING SPECIAL', 'PALM MORNING SPECIAL': 'PALM MORNING SPECIAL',
            'Adults 3.5 h': 'adult_morning_3.5h'
        }
        duration_map = {
            '3 hours': '3h', '3 HOURS': '3h',
            '4.5 hours': '4.5h', '4.5 HOURS': '4.5h',
            'One Day Holiday': '1zi', 'ONE DAY HOLIDAY': '1zi',
            'GALAXY EVENING SPECIAL': 'GALAXY EVENING SPECIAL',
            'PALM EVENING SPECIAL': 'PALM EVENING SPECIAL',
            'ELYSIUM EVENING SPECIAL': 'ELYSIUM EVENING SPECIAL',
            'PALM MORNING SPECIAL': 'PALM MORNING SPECIAL',
        }

        price_regex_zoned = re.compile(
            r"-\s*(.+?)\s*\((.+?)\):\s*([\d\.]+)\s*\(Luni-Joi\)\s*/\s*([\d\.|N/A]+)\s*\(Vineri-Duminică\)"
        )
        price_regex_general_double = re.compile(
            r"-\s*N/A\s*\((.+?)\):\s*([\d\.]+)\s*\(Luni-Joi\)\s*/\s*([\d\.|N/A]+)\s*\(Vineri-Duminică\)"
        )
        price_regex_general_single = re.compile(
            r"-\s*([^:]+?):\s*([\d\.]+)\s*lei\."
        )

        for chunk in chunks_data:
            section_title = chunk.get("section_title", "")
            text = chunk.get("text", "")

            current_zone_key = None
            for zone_name, zone_key in zone_map.items():
                if zone_name in section_title:
                    current_zone_key = zone_key
                    break

            if current_zone_key:
                for match in price_regex_zoned.finditer(text):
                    try:
                        duration_raw, type_raw, price_wkdy, price_wknd = match.groups()
                        duration_raw = duration_raw.strip()
                        type_raw = type_raw.strip()
                        duration_key = duration_map.get(duration_raw)
                        type_key = type_map.get(type_raw)

                        if type_key == 'adult_morning_3.5h' and duration_key == 'PALM MORNING SPECIAL':
                            pass
                        elif duration_key in ['GALAXY EVENING SPECIAL', 'PALM EVENING SPECIAL', 'ELYSIUM EVENING SPECIAL']:
                            if type_key not in ['adult', 'copil']:
                                continue

                        if not duration_key or not type_key:
                            continue
                        price_wkdy_f = float(price_wkdy) if price_wkdy.replace('.', '', 1).isdigit() else None
                        price_wknd_f = float(price_wknd) if price_wknd.replace('.', '', 1).isdigit() else None
                        price_map.setdefault(current_zone_key, {}).setdefault(type_key, {}).setdefault(duration_key, {})['weekday'] = price_wkdy_f
                        price_map[current_zone_key][type_key][duration_key]['weekend'] = price_wknd_f
                    except Exception:
                        continue
                continue

            if "Prețuri Generale" in section_title:
                current_zone_key = 'general'
                price_map.setdefault(current_zone_key, {})

                for match in price_regex_general_double.finditer(text):
                    try:
                        type_raw, price_wkdy, price_wknd = match.groups()
                        type_key = type_raw.strip()
                        duration_key = 'N/A'
                        price_wkdy_f = float(price_wkdy) if price_wkdy.replace('.', '', 1).isdigit() else None
                        price_wknd_f = float(price_wknd) if price_wknd.replace('.', '', 1).isdigit() else None
                        price_map.setdefault(current_zone_key, {}).setdefault(type_key, {}).setdefault(duration_key, {})['weekday'] = price_wkdy_f
                        price_map[current_zone_key][type_key][duration_key]['weekend'] = price_wknd_f
                    except Exception:
                        pass

                for match in price_regex_general_single.finditer(text):
                    try:
                        type_raw, price_single = match.groups()
                        type_key = type_raw.strip()
                        duration_key = 'N/A'
                        price_f = float(price_single) if price_single.replace('.', '', 1).isdigit() else None
                        price_map.setdefault(current_zone_key, {}).setdefault(type_key, {}).setdefault(duration_key, {})['weekday'] = price_f
                        price_map[current_zone_key][type_key][duration_key]['weekend'] = price_f
                    except Exception:
                        pass

        logging.info("build_price_map: Parsarea chunk-urilor de prețuri reale a fost finalizată.")
        return price_map
    
    def build_schedule_map(self, chunks_data: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
        """
        Parsează programul pe zone din chunk-urile de tip:
        section_title: Program Galaxy / Program The Palm / Program Elysium
        text:
        - Mon - Thu: 10:00 - 23:00
        - Fri - Sat: 09:00 - 00:00
        - Sunday: 09:00 - 23:00
        """
        schedule_map: Dict[str, Dict[str, str]] = {}
        logging.info("build_schedule_map: Se parsează programul pe zone...")

        zone_title_map = {
            "Program Galaxy": "galaxy",
            "Program The Palm": "palm",
            "Program Elysium": "elysium",
        }

        line_regex = re.compile(
            r"^-\s*(.+?):\s*([0-2]\d:[0-5]\d)\s*-\s*([0-2]\d:[0-5]\d)\s*$"
        )

        for chunk in chunks_data:
            title = chunk.get("section_title", "") or ""
            text = chunk.get("text", "") or ""

            zone_key = None
            for title_prefix, z in zone_title_map.items():
                if title_prefix in title:
                    zone_key = z
                    break

            if not zone_key:
                continue

            zone_sched: Dict[str, str] = {}
            for line in text.splitlines():
                line = line.strip()
                m = line_regex.match(line)
                if not m:
                    continue
                day_range, start, end = m.groups()
                # păstrăm exact formatul HH:MM - HH:MM
                zone_sched[day_range] = f"{start} - {end}"

            if zone_sched:
                schedule_map[zone_key] = zone_sched

        logging.info(f"build_schedule_map: rezultat = {schedule_map}")
        return schedule_map
    
    def get_schedule_response(self, zone_name: Optional[str], lang: str = "ro") -> Optional[str]:
        """
        Formatează frumos programul, folosind self.schedule_map.

        Dacă zone_name e None → returnează programul pentru toate zonele.
        Dacă e 'galaxy'/'palm'/'elysium' → doar pentru zona respectivă.
        """
        if not self.schedule_map:
            logging.warning("get_schedule_response: self.schedule_map este gol.")
            return None

        # Normalizăm zona
        zones_requested: List[str] = []
        if zone_name:
            zn = zone_name.lower()
            if zn in ["the palm", "palm"]:
                zones_requested = ["palm"]
            elif zn in ["galaxy"]:
                zones_requested = ["galaxy"]
            elif zn in ["elysium"]:
                zones_requested = ["elysium"]
        if not zones_requested:
            zones_requested = ["galaxy", "palm", "elysium"]

        day_label_ro = {
            "Mon - Thu": "Luni - Joi",
            "Fri - Sat": "Vineri - Sâmbătă",
            "Sunday": "Duminică",
        }
        day_label_en = {
            "Mon - Thu": "Mon - Thu",
            "Fri - Sat": "Fri - Sat",
            "Sunday": "Sunday",
        }

        parts: List[str] = []
        if len(zones_requested) == 1 and zone_name:
            zn = zone_name.lower()
            label_zone = "The Palm" if zn in ["palm", "the palm"] else zone_name.title()
            if (lang or "ro").startswith("ro"):
                parts.append(f"Programul pentru zona **{label_zone}** este:")
            else:
                parts.append(f"The opening hours for **{label_zone}** are:")
        else:
            if (lang or "ro").startswith("ro"):
                parts.append("Iată programul de funcționare pentru principalele zone:")
            else:
                parts.append("Here are the opening hours for the main areas:")

        for z in zones_requested:
            if z not in self.schedule_map:
                continue
            zone_title = z.title() if z != "palm" else "The Palm"
            parts.append(f"\n### {zone_title}")
            sched = self.schedule_map[z]
            # menținem ordinea logică
            for key in ["Mon - Thu", "Fri - Sat", "Sunday"]:
                if key not in sched:
                    continue
                label = day_label_ro[key] if (lang or "ro").startswith("ro") else day_label_en[key]
                interval = sched[key]
                parts.append(f"- {label}: {interval}")

        if len(parts) == 1:
            return None  # nimic găsit

        return "\n".join(parts)



    # ------------------
    # Calcul prețuri
    # ------------------
    def calculate_price_response(self, person_counts, zone, lang, duration=None):
        if not self.price_map:
            logging.warning("Calculator preț: Harta de prețuri (self.price_map) este goală.")
            return None

        zone = 'palm' if zone.lower() in ['the palm', 'palm'] else zone.lower()
        response_parts = []

        for day_key, day_names in [('weekday', ('L-J', 'Mon-Thu')), ('weekend', ('V-D', 'Fri-Sun'))]:
            day_str = day_names[0] if lang == 'ro' else day_names[1]
            day_header = f"Tarife pentru **{day_str}**:" if lang == 'ro' else f"Prices for **{day_str}**:"

            # FIX: Folosim întotdeauna 'adult' ca sursă de adevăr pentru duratele disponibile, 
            # deoarece categoriile secundare (copii/studenti) s-ar putea să nu aibă cheile de durată setate explicit în mapare.
            default_durations = sorted(self.price_map.get(zone, {}).get('adult', {}).keys())
            
            d_names_map = {'3h': ('3 ore', '3h'), '4.5h': ('4.5 ore', '4.5h'), '1zi': ('1 zi', '1 day')}
            durations_calc = [duration] if duration and duration in default_durations else default_durations
            
            # Fallback extra: dacă nici la adult nu găsim, încercăm totuși cheia curentă
            if not durations_calc:
                 person_type_local = list(person_counts.keys())[0]
                 durations_calc = sorted(self.price_map.get(zone, {}).get(person_type_local, {}).keys())

            breakdown_day = []
            for d_key in durations_calc:
                d_names = d_names_map.get(d_key, (d_key, d_key))
                total, lines, possible = 0.0, [], True
                for cat, count in person_counts.items():
                    try:
                        price = self.price_map[zone][cat][d_key][day_key]
                        if price is None:
                            raise KeyError("Preț N/A")
                        total += count * price
                        lines.append(f"- {count} x {cat.title()}: {count * price:.2f} RON")
                    except KeyError:
                        possible = False
                        break
                if possible and total > 0:
                    header = f"Durata **{d_names[0]}**:" if lang == 'ro' else f"Duration **{d_names[1]}**:"
                    breakdown_day.append(f"{header}\n" + "\n".join(lines) + f"\n**Total: {total:.2f} RON**")

            if breakdown_day:
                response_parts.append(day_header + "\n" + "\n".join(breakdown_day))

        return "\n\n---\n\n".join(response_parts) or None

    def calculate_disability_price_response(self, zone, duration, lang):
        discount_chunk = next(
            (c['text'] for c in self.chunks_data
             if '%' in c.get('text', '') and any(k in c.get('text', '').lower()
                                                 for k in ['dizabilități', 'disabilities', 'special needs'])),
            None
        )
        if not discount_chunk:
            discount_chunk = next(
                (c['text'] for c in self.chunks_data
                 if 'special needs' in (c.get('section_title') or '').lower()),
                None
            )

        if not discount_chunk:
            logging.warning("QA Dizabilitate: Nu s-a găsit chunk-ul cu procentul de reducere.")
            return None

        match = re.search(r'(\d+)%', discount_chunk)
        if not match:
            return None


        discount_percent = int(match.group(1))

        if not self.price_map:
            return "Nu pot calcula prețul în acest moment, informațiile despre tarife nu sunt disponibile."
        if not zone:
            return ("Pentru a calcula prețul redus, vă rog să specificați și **zona** (Galaxy, The Palm sau Elysium)."
                    if (lang or 'ro').startswith('ro') else
                    "To calculate the discount price, please also specify the **zone** (Galaxy, The Palm, or Elysium).")

        zone = 'palm' if zone.lower() in ['the palm', 'palm'] else zone.lower()
        if zone not in self.price_map or 'adult' not in self.price_map[zone]:
            return f"Nu am găsit informații de preț pentru adulți în zona '{zone.title()}'."  # ro/eng simplu

        response_parts = []
        intro_ro = (f"Reducerea pentru persoanele cu nevoi speciale este de **{discount_percent}%** din tariful de adult. "
                    f"Prețurile pentru un bilet în zona **{zone.title()}** sunt următoarele:")
        intro_en = (f"The discount for people with special needs is **{discount_percent}%** of the adult fare. "
                    f"The prices for a ticket in the **{zone.title()}** area are as follows:")
        response_parts.append(intro_ro if (lang or 'ro').startswith('ro') else intro_en)

        durations_to_check = [duration] if duration else sorted(self.price_map[zone].get('adult', {}).keys())
        calculation_made = False

        for d_key in durations_to_check:
            if d_key in self.price_map[zone].get('adult', {}):
                calculation_made = True
                d_names_map = {'3h': ('3 ore', '3 hours'), '4.5h': ('4.5 ore', '4.5 hours'), '1zi': ('1 zi', '1 day')}
                d_names = d_names_map.get(d_key, (d_key, d_key))
                duration_header = f"\n**Durata: {d_names[0]}**" if (lang or 'ro').startswith('ro') else f"\n**Duration: {d_names[1]}**"
                lines = []

                weekday_price = self.price_map[zone]['adult'][d_key].get('weekday')
                if weekday_price and weekday_price > 0:
                    discounted_weekday = weekday_price * (1 - discount_percent / 100)
                    if (lang or 'ro').startswith('ro'):
                        lines.append(f"- Luni-Joi: Preț standard: {weekday_price:.2f} RON. Preț redus: **{discounted_weekday:.2f} RON**")
                    else:
                        lines.append(f"- Mon-Thu: Standard price: {weekday_price:.2f} RON. Discounted price: **{discounted_weekday:.2f} RON**")

                weekend_price = self.price_map[zone]['adult'][d_key].get('weekend')
                if weekend_price and weekend_price > 0:
                    discounted_weekend = weekend_price * (1 - discount_percent / 100)
                    if (lang or 'ro').startswith('ro'):
                        lines.append(f"- Vineri-Duminică: Preț standard: {weekend_price:.2f} RON. Preț redus: **{discounted_weekend:.2f} RON**")
                    else:
                        lines.append(f"- Fri-Sun: Standard price: {weekend_price:.2f} RON. Discounted price: **{discounted_weekend:.2f} RON**")

                if lines:
                    response_parts.append(duration_header + "\n" + "\n".join(lines))

        if not calculation_made:
            return ("Nu am găsit o durată validă pentru calcul în zona specificată."
                    if (lang or 'ro').startswith('ro') else
                    "Could not find a valid duration for calculation in the specified zone.")
        return "\n".join(response_parts)

    def get_formatted_adult_prices(self, zone_name: Optional[str] = None, lang: str = 'ro') -> Optional[str]:
        if not self.price_map:
            logging.warning("get_formatted_adult_prices: self.price_map este gol.")
            return None

        zones_to_process: List[str] = []
        valid_zone_requested = False

        if zone_name:
            if zone_name.lower() in ['the palm', 'palm']:
                zones_to_process = ['palm']
                valid_zone_requested = True
            elif zone_name.lower() in ['galaxy']:
                zones_to_process = ['galaxy']
                valid_zone_requested = True
            elif zone_name.lower() in ['elysium']:
                zones_to_process = ['elysium']
                valid_zone_requested = True
            else:
                zones_to_process = ['galaxy', 'palm', 'elysium']
        else:
            zones_to_process = ['galaxy', 'palm', 'elysium']

        response_parts: List[str] = []
        title_all_ro = "Iată prețurile regulate pentru **Adulți** în toate zonele:"
        title_all_en = "Here are the regular prices for **Adults** in all zones:"
        title_single_ro = (f"Iată prețurile regulate pentru **Adulți** în zona **{zone_name.title()}**:"
                           if zone_name else "")
        title_single_en = (f"Here are the regular prices for **Adults** in the **{zone_name.title()}** zone:"
                           if zone_name else "")

        if valid_zone_requested:
            response_parts.append(title_single_ro if (lang or 'ro').startswith('ro') else title_single_en)
        else:
            response_parts.append(title_all_ro if (lang or 'ro').startswith('ro') else title_all_en)

        calculation_done = False
        for zone in zones_to_process:
            if zone not in self.price_map or 'adult' not in self.price_map.get(zone, {}):
                continue
            zone_title = f"\n### Zonă: {zone.title()}"
            response_parts.append(zone_title)
            zone_prices = self.price_map[zone]['adult']
            durations_standard = ['3h', '4.5h', '1zi']
            lines: List[str] = []
            for d_key in durations_standard:
                if d_key not in zone_prices:
                    continue
                d_names = {'3h': ('3 ore', '3h'), '4.5h': ('4.5 ore', '4.5h'), '1zi': ('1 zi', '1 day')}.get(d_key, (d_key, d_key))
                duration_name = d_names[0] if (lang or 'ro').startswith('ro') else d_names[1]
                prices = zone_prices[d_key]
                price_weekday = prices.get('weekday', 0.0)
                price_weekend = prices.get('weekend', 0.0)
                if (price_weekday and price_weekday > 0) or (price_weekend and price_weekend > 0):
                    calculation_done = True
                    if (lang or 'ro').startswith('ro'):
                        line = f"- **{duration_name}:** {price_weekday:.2f} RON (L-J) / {price_weekend:.2f} RON (V-D)"
                    else:
                        line = f"- **{duration_name}:** {price_weekday:.2f} RON (Mon-Thu) / {price_weekend:.2f} RON (Fri-Sun)"
                    lines.append(line)
            if lines:
                response_parts.append("\n".join(lines))

        if not calculation_done:
            return None

        footer_ro = "\n\nDoriți să vedeți prețurile și pentru alt tip de bilet (copil, student, senior)?"
        footer_en = "\n\nWould you like to see the prices for another ticket type (child, student, senior)?"
        response_parts.append(footer_ro if (lang or 'ro').startswith('ro') else footer_en)

        return "\n".join(response_parts)

    # ------------------
    # Surse & answerability
    # ------------------
    def render_sources(self, cands: List[Dict[str, Any]], lang: str, max_n: int = 3) -> str:
        return ""

    def is_answerable(self, cands: List[Dict[str, Any]], query: str) -> bool:
        """
        Versiune RELAXATĂ: Lasă LLM-ul să decidă relevanța.
        Blochează doar dacă nu s-a găsit absolut nimic (zgomot).
        """
        # 1. Dacă nu avem niciun chunk, nu putem răspunde
        if not cands:
            return False

        # 2. Verificăm doar primul candidat (cel mai bun)
        best_score = cands[0].get("score", 0.0)
        
        # Dacă cel mai bun scor e extrem de mic (sub 0.20), atunci e irelevant.
        # Altfel, trimitem la LLM să proceseze.
        if best_score < 0.20:
            return False

        return True
    
    def filter_answer_by_context(self, answer: str, context_chunks: List[str], lang: str) -> Optional[str]:
        """
        Anti-hallucination SMART (V6.1):
        Nu mai blochează propozițiile de conversație (filler).
        Verifică strict doar propozițiile care conțin Numere sau Cuvinte Sensibile.
        """
        # Spargem în propoziții
        sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', answer.strip()) if s.strip()]
        if not sentences: return None

        ctx_full_text = ("\n".join(context_chunks) or "").lower()
        kept_sentences = []
        
        # Pre-calcul embedding context doar dacă e nevoie
        ctx_embs = None

        for sent in sentences:
            s_low = sent.lower()
            
            # 1. Identificăm dacă propoziția e "Periculoasă" (are numere sau cuvinte cheie)
            has_number = bool(re.search(r'\d+', s_low))
            has_sensitive = any(kw in s_low for kw in SENSITIVE_KEYWORDS)
            
            is_risky = has_number or has_sensitive

            if not is_risky:
                # Dacă nu e riscantă (e doar text de conversație), o păstrăm automat!
                kept_sentences.append(sent)
                continue

            # 2. Dacă e riscantă, facem verificarea strictă cu RAG
            if ctx_embs is None:
                try:
                    ctx_embs = self.embed_model.encode(context_chunks, normalize_embeddings=True)
                except Exception:
                    # Dacă pică embedding-ul, păstrăm propoziția preventiv dacă nu e critică
                    kept_sentences.append(sent)
                    continue
            
            sent_emb = self.embed_model.encode(sent, normalize_embeddings=True)
            sims = util.cos_sim(sent_emb, ctx_embs).cpu().numpy()
            max_sim = float(sims.max())

            # Verificare numere (dacă STRICT_NUMERIC_CHECK e True)
            if STRICT_NUMERIC_CHECK and has_number:
                nums = re.findall(r'\d+', s_low)
                # Dacă numărul nu apare deloc în textul sursă, e halucinație
                if not any(n in ctx_full_text for n in nums):
                    continue 

            # Dacă e similară semantic cu contextul, o păstrăm
            if max_sim >= HALLUCINATION_SIM_THRESHOLD:
                kept_sentences.append(sent)
            else:
                # E riscantă și nu seamănă cu contextul -> o eliminăm
                pass

        if not kept_sentences:
            return None

        return " ".join(kept_sentences)
    
    def handle_child_free_access(self, question: str, lang: str) -> Optional[str]:
        """
        Răspuns determinist pentru întrebări de tip:
        - "are 2 ani, intră gratis?"
        - "copil de 3 ani, e gratuit?"
        - "kid 2 years old, free?"
        
        Logica business:
        - copiii SUB 3 ani -> acces gratuit
        - copiii de 3 ani și peste -> au nevoie de bilet
        """

        q = (question or "").lower()

        # trebuie să existe un indiciu că se vorbește despre copil
        child_kw = ["copil", "copii", "kid", "kids", "child", "children"]
        if not any(k in q for k in child_kw):
            return None

        # trebuie să existe un indiciu că se vorbește de gratuitate
        free_kw = ["gratuit", "gratis", "grais", "free", "0 lei", "zero lei"]
        if not any(k in q for k in free_kw):
            return None

        # extragem prima vârstă găsită în întrebare
        m = re.search(r'(\d+)\s*(?:ani|an|years?\s*old)?', q)
        if not m:
            return None

        try:
            age = int(m.group(1))
        except ValueError:
            return None

        # răspunsuri deterministe
        if age < 3:
            if (lang or "ro").startswith("ro"):
                return (
                    "Da, copiii sub 3 ani beneficiază de acces gratuit, "
                    "conform politicii actuale pentru cei mici."
                )
            else:
                return (
                    "Yes, children under 3 years old benefit from free access, "
                    "according to the current policy for small kids."
                )
        else:
            if (lang or "ro").startswith("ro"):
                return (
                    "Nu, copiii de 3 ani și peste au nevoie de bilet; "
                    "doar copiii sub 3 ani beneficiază de acces gratuit."
                )
            else:
                return (
                    "No, children aged 3 and above need a ticket; "
                    "only children under 3 years old benefit from free access."
                )



    # ------------------
    # LLM orchestration – păstrat stilul qa1 (prompt unic + streaming)
    # ------------------
    def call_llm(self, prompt: str, lang: str, model: str = LLM_DEFAULT, options: Optional[Dict[str, Any]] = None):

        """
        Folosește self.LLM_API_URL și streaming (yield).
        Prompt-ul vine cu SYSTEM_PROMPT_DETAILED + secțiunea CONTEXT + QUESTION + ANSWER.
        Dacă prompt-ul începe cu "- **IDENTITATE:**", separă automat în system/user.
        """
        effective_options = {**LLM_OPTIONS, **(options or {})}
        temperature = float(effective_options.get("temperature", 0.1))
        max_tokens = int(effective_options.get("max_tokens", 4096))

        system_prompt_part = ""
        user_prompt_part = prompt

        # Extragem promptul de sistem dacă avem structura SYSTEM_PROMPT_DETAILED
        if prompt.strip().startswith("- **IDENTITATE:**"):
            marker = "## CONTEXT"
            if marker in prompt:
                split = prompt.find(marker)
                system_prompt_part = prompt[:split].strip()
                user_prompt_part = prompt[split:].strip()
            else:
                system_prompt_part = system_prompt_for(lang)

        payload = {
            "messages": [],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "top_p": float(effective_options.get("top_p", 0.9)),
        }
        if system_prompt_part:
            payload["messages"].append({"role": "system", "content": system_prompt_part})
        payload["messages"].append({"role": "user", "content": user_prompt_part})

        logging.info(f"Calling LLM API (stream) at {self.LLM_API_URL}...")
        try:
            with requests.post(self.LLM_API_URL, json=payload, timeout=180, stream=True) as r:
                r.raise_for_status()
                acc = []
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content") or ""
                            if delta:
                                acc.append(delta)
                                yield "".join(acc)
                        except Exception:
                            logging.error(f"Error parsing LLM stream line: {data}")
                            continue
            logging.info("LLM stream completed.")
        except requests.exceptions.RequestException as e:
            logging.error(f"LLM API call failed: {e}")
            yield f"Eroare la conectarea cu modelul lingvistic: {e}"

    # ------------------
    # Rescriere întrebare cu context (qa1 + prompt strict)
    # ------------------    
    def rewrite_question_with_context(self, question: str, chat_history: list, model_name: str = LLM_DEFAULT):
        if not chat_history:
            return question

        history_str = ""
        for turn in chat_history:
            history_str += f"User: {turn.get('q')}\nThermy: {turn.get('a')}\n"

        prompt = f"""Ești un asistent care clarifică întrebările utilizatorilor pentru Therme București.
            Sarcina ta: Reformulează ultima întrebare ("{question}") pentru a fi completă, folosind istoricul DOAR dacă este necesar (de exemplu, pentru a clarifica "care zonă?" sau "câți oameni?").

            Reguli CRITICE:
            1. Dacă întrebarea utilizatorului schimbă subiectul (ex: trece de la prețuri la program, sau de la copii la animale), IGNORĂ complet istoricul anterior.
            2. NU modifica numerele (vârste, ore, sume) din întrebarea curentă.
            3. Dacă întrebarea curentă este clară (ex: "Cât costă un bilet de student?"), returneaz-o exact așa cum este.

            Istoric:
            {history_str}

            Întrebare curentă: "{question}"

            Întrebare reformulată (sau originalul, dacă e clar):"""


        try:
            payload = {
                "messages": [
                    {"role": "system", "content": "Ești un expert în reformularea conversațiilor. Combină istoricul cu noua întrebare a utilizatorului pentru a crea o singură întrebare completă. Răspunde DOAR cu întrebarea reformulată, fără ghilimele sau alt text."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.0,
                "max_tokens": 150,
                "stream": False,
            }
            response = requests.post(self.LLM_API_URL, json=payload, timeout=30)
            response.raise_for_status()
            response_json = response.json()

            if "choices" in response_json and len(response_json["choices"]) > 0:
                message = response_json["choices"][0].get("message", {})
                rewritten_question = (message.get("content", "") or "").strip().strip('"')
                logging.info(f"Întrebare originală: '{question}' -> Întrebare rescrisă: '{rewritten_question}'")
                return rewritten_question if rewritten_question else question
            else:
                logging.warning("Rewrite response missing 'choices'.")
                return question
        except Exception as e:
            logging.error(f"Eroare la rescrierea întrebării cu context: {e}")
            return question
        
    def check_assistant_identity(self, question: str, lang: str = "ro") -> Optional[str]:
        q = (question or "").lower()

        triggers = [
            "cine esti tu", "cine ești tu", "cine esti", "cine ești",
            "ce esti tu", "ce ești tu",
            "esti robot", "ești robot", "esti om", "ești om",
            "esti uman", "ești uman",
            "who are you", "what are you",
            "are you human", "are you a bot", "are you a robot",
        ]

        if any(t in q for t in triggers):
            if (lang or "ro").startswith("ro"):
                return (
                    "Sunt **Thermy**, asistentul virtual al Therme București. "
                    "Sunt un program de inteligență artificială și nu sunt o persoană sau un membru al personalului.\n\n"
                    "Pot să vă ofer informații despre program, prețuri, reguli, facilități etc., "
                    "dar copiii trebuie să fie întotdeauna însoțiți și supravegheați de un adult – "
                    "nu pot fi „lăsați cu mine”."
                    + _closing(lang)
                )
            else:
                return (
                    "I’m **Thermy**, the virtual assistant of Therme Bucharest. "
                    "I’m an AI program, not a human or staff member.\n\n"
                    "I can help with information about opening hours, prices, rules and facilities, "
                    "but children must always be accompanied and supervised by an adult – "
                    "they cannot be “left with me”."
                    + _closing(lang)
                )
        return None

    # ---------------------------
    # Public API: supreme_qa (combinat)
    # ---------------------------
    # ---------------------------
    # Public API: supreme_qa (FINAL FIXED VERSION v7.5)
    # ---------------------------
    # ---------------------------
    # Public API: supreme_qa (FIXED)
    # ---------------------------
    def supreme_qa(
            self,
            question: str,
            feedback_entries: List[Dict[str, Any]],
            lang: str,
            chat_history: List[Dict[str, str]] = None,
            model_name: str = LLM_DEFAULT,
            temperature: float = 0.1,
            top_k: int = DEFAULT_TOP_K,
        ):
            
            t0 = time.time()
            question_sanitized = sanitize(question)
            
            # --- FIX DETECȚIE LIMBĂ ---
            if not lang or lang == 'auto':
                lang = stable_detect(question_sanitized)

            original_question = question_sanitized

            # Verificare Identitate (Prioritate 0)
            identity_resp = self.check_assistant_identity(original_question, lang)
            if identity_resp is not None:
                return identity_resp

            # --- 2. GESTIONARE ISTORIC ---
            current_chat_history = chat_history if chat_history is not None else []
            q_low = original_question.lower()

            if current_chat_history:
                question_rewritten = self.rewrite_question_with_context(
                    original_question, current_chat_history, model_name
                )
            else:
                question_rewritten = original_question

            try:
                top_k = int(max(4, min(12, int(top_k))))
            except Exception:
                top_k = int(DEFAULT_TOP_K)

            # --- 3. GUARDRAILS ---
            if (resp := self.check_medical_emergency(original_question, lang)) is not None: return resp
            if (resp := self.check_safety_concerns(original_question, lang)) is not None: return resp
            if (resp := self.check_prohibited_items(original_question, lang)) is not None: return resp
            if (resp := self.check_profanity(original_question)) is not None: return resp
            if (resp := self.guard_confidentiality(original_question, lang=lang)) is not None: return resp

            # --- 4. FEEDBACK REUSE ---
            if feedback_entries:
                try:
                    q_emb_current = self.embed_model.encode([question_sanitized], normalize_embeddings=True)
                    feedback_embeddings = []
                    valid_idx = []
                    for i, entry in enumerate(feedback_entries):
                        emb = entry.get("q_embedding")
                        if emb is None: continue
                        if isinstance(emb, list): emb = np.array(emb, dtype=np.float32)
                        if isinstance(emb, np.ndarray) and emb.ndim == 1:
                            feedback_embeddings.append(emb)
                            valid_idx.append(i)

                    if feedback_embeddings:
                        fb_mat = np.vstack(feedback_embeddings)
                        sims = util.dot_score(q_emb_current, fb_mat)[0].cpu().numpy()
                        best_local = int(np.argmax(sims))
                        best_sim = float(sims[best_local])
                        best_entry = feedback_entries[valid_idx[best_local]]

                        price_kw = ["pret", "preț", "cost", "costa", "cât", "cat", "price", "how much", "bilet", "ticket"]
                        is_price_question = any(k in q_low for k in price_kw)

                        if (not is_price_question) and best_sim >= FEEDBACK_SIMILARITY_THRESHOLD:
                            fb = (best_entry.get("feedback") or "").lower()
                            if fb == "good":
                                ans = best_entry.get("correct_answer") or best_entry.get("given_answer")
                                if ans: return ans
                            if fb == "bad":
                                ans = best_entry.get("correct_answer")
                                if ans: return ans
                except Exception as e:
                    logging.error(f"Eroare în feedback-matching: {e}")

            # --- 5. PARSARE INTENȚII ---
            parsed_orig = self.parse_intent_entities(original_question)
            
            strong_intents = ['food', 'program', 'children_supervision', 'contact', 'refund', 
                              'footwear', 'lost_and_found', 'pret_specific', 'greeting', 
                              'website_link', 'lang_support']
            
            if any(i in parsed_orig["intents"] for i in strong_intents):
                parsed = parsed_orig
                question_for_process = original_question 
            else:
                parsed = self.parse_intent_entities(question_rewritten)
                question_for_process = question_rewritten
            
            # --- FIX: Definim variabila intents AICI ---
            intents = parsed["intents"]

            # --- 6. REGULI HARD-CODED ---
            child_free_override = self.check_child_free_age_rule(original_question, lang)
            if child_free_override is not None:
                return child_free_override + _closing(lang)

            # --- 7. EXTRAGERE PERSOANE ---
            person_counts = self.extract_person_counts(original_question)
            
            if not person_counts and current_chat_history and "pret" in str(intents):
                 last_q = current_chat_history[-1].get("q", "")
                 person_counts = self.extract_person_counts(last_q)
            
            if not person_counts:
                person_counts = {"adult": 1}

            # Detectare dispută (Acum variabila 'intents' există!)
            dispute_kw = ["am platit", "paid", "de ce", "why", "diferenta", "incorect", "wrong", "mi s-a perceput"]
            is_dispute = "complaint" in intents or any(kw in q_low for kw in dispute_kw)

            # =================================================================
            #                        BLOCURI DE RĂSPUNS
            # =================================================================

            # A. PREȚ LISTĂ
            if "pret_lista" in intents and not parsed["zone"] and "pret_bilet" not in intents:
                price_list_response = self.get_formatted_adult_prices(zone_name=None, lang=lang)
                if price_list_response: return price_list_response 

            # B. DIZABILITATE
            if "dizabilitate" in intents:
                zone = parsed["zone"][0] if parsed["zone"] else None
                duration = parsed["duration"][0] if parsed.get("duration") else None
                price_response = self.calculate_disability_price_response(zone, duration, lang)
                if price_response: 
                    return price_response + _closing(lang)
                question_for_process = "Care este politica de prețuri și reduceri pentru persoanele cu dizabilități?" 

            # C. CALCUL PREȚ
            elif "pret_bilet" in intents and ("pret_specific" in intents or "pret_lista" in intents) and not is_dispute:
                zone = parsed["zone"][0] if parsed["zone"] else None
                duration = parsed["duration"][0] if parsed.get("duration") else None
                
                if not zone:
                    msg = "Pentru ce zonă doriți prețul? (Galaxy, The Palm, Elysium)" if lang=='ro' else "Which zone? (Galaxy, The Palm, Elysium)"
                    return msg

                restricted_zones = ['palm', 'the palm', 'elysium']
                
                if zone in restricted_zones and person_counts.get('copil', 0) > 0:
                    is_elysium = 'elysium' in zone
                    is_baby = any(k in original_question.lower() for k in ['bebe', 'luni', 'sub 3', 'under 3'])
                    
                    if is_elysium:
                         msg_ro = (f"⚠️ **Atenție:** Accesul în zona **Elysium** este permis exclusiv persoanelor peste 14 ani. Copiii nu au acces aici.\n\n"
                                   f"Iată calculul doar pentru adulți:")
                         msg_en = (f"⚠️ **Warning:** Access to **Elysium** is strictly for persons over 14 years old. Children are not allowed.\n\n"
                                   f"Here is the calculation for adults only:")
                    else:
                        if is_baby:
                            msg_ro = "Da, puteți intra! Copiii sub 3 ani au acces permis (și gratuit) în zona The Palm, chiar dacă pentru copiii mai mari (3-14 ani) este interzis. Iată prețul pentru adulți:"
                            msg_en = "Yes, you can enter! Children under 3 are allowed (and free) in The Palm area, even though older kids (3-14) are restricted. Here is the price for adults:"
                        else:
                             msg_ro = (f"⚠️ **Atenție:** Copiii cu vârsta între 3 și 14 ani **NU** au acces în zona The Palm (doar la Galaxy). "
                                       f"Dacă cei mici au sub 3 ani, accesul este gratuit.\n\n"
                                       f"Iată calculul doar pentru adulți:")
                             msg_en = (f"⚠️ **Warning:** Children aged 3-14 are **NOT** allowed in The Palm (Galaxy only). "
                                       f"Under 3s are free.\n\n"
                                       f"Here is the calculation for adults only:")
                    
                    safe_counts = person_counts.copy()
                    if 'copil' in safe_counts: del safe_counts['copil']
                    if not safe_counts: safe_counts = {'adult': 1} 
                    
                    calc = self.calculate_price_response(safe_counts, zone, lang, duration)
                    intro = msg_ro if (lang or 'ro').startswith('ro') else msg_en
                    
                    if calc:
                        return f"{intro}\n\n{calc}" + _closing(lang)
                    else:
                        return intro + ("\n\n(Nu am putut calcula tariful exact pentru adulți)." if (lang or 'ro').startswith('ro') else "\n\n(Could not calculate exact adult fare).") + _closing(lang)

                price_result = self.calculate_price_response(person_counts, zone, lang, duration)
                if price_result: return price_result + _closing(lang)
                
                msg = "Nu am găsit tariful pentru această combinație." if lang=='ro' else "Rate not found."
                return msg

            # D. PROGRAM
            if "program" in intents:
                if parsed["zone"] and len(parsed["zone"]) == 1:
                    zone = parsed["zone"][0]
                else:
                    zone = None
                
                schedule_answer = self.get_schedule_response(zone_name=zone, lang=lang)
                if schedule_answer:
                    if any(x in q_low for x in ["weekend", "sambata", "duminica"]):
                        if lang.startswith("ro"):
                            schedule_answer += "\n\n(Notă: în weekend programul diferă.)"
                        else:
                            schedule_answer += "\n\n(Note: hours differ on weekends.)"
                    return schedule_answer + _closing(lang)

            # E. INTENȚII SIMPLE
            if "re_entry" in intents:
                return ("Biletul permite o singură intrare..." if lang.startswith("ro") else "Your ticket allows a single entry...") + _closing(lang)
            
            if "children_supervision" in intents:
                return ("Copiii trebuie să fie supravegheați..." if lang.startswith("ro") else "Children must be supervised...") + _closing(lang)

            if "food" in intents:
                return ("Nu este permis accesul cu mâncare..." if lang.startswith("ro") else "Outside food is not allowed...") + _closing(lang)

            if "lost_and_found" in intents:
                return ("Pentru obiecte pierdute..." if lang.startswith("ro") else "For lost items...") + _closing(lang)
            
            if "footwear" in intents:
                has_rental = any(k in q_low for k in ['prosop', 'halat', 'rent', 'towel', 'inchiria'])
                if has_rental:
                    return ("Puteți închiria prosoape și halate..." if lang.startswith("ro") else "You can rent towels...") + _closing(lang)
                return ("Este obligatoriu să purtați papuci..." if lang.startswith("ro") else "It is mandatory to wear slippers...") + _closing(lang)

            if "refund" in intents:
                return ("Pentru solicitări de retur..." if lang.startswith("ro") else "For refund requests...") + _closing(lang)
            
            if "contact" in intents:
                return ("Pentru contact direct..." if lang.startswith("ro") else "For direct contact...") + _closing(lang)
            
            if "website_link" in intents:
                return ("Puteți găsi toate detaliile pe therme.ro" if lang.startswith("ro") else "Check therme.ro") + _closing(lang)
            
            if "lang_support" in intents:
                return ("Da, personalul vorbește engleză..." if lang.startswith("ro") else "Yes, staff speaks English...") + _closing(lang)

            if "greeting" in intents and len(intents) == 1:
                if lang == "en": return "Hello! I am Thermy. How can I help you?"
                return "Bună ziua! Sunt Thermy. Cu ce vă pot ajuta?"

            if "upgrade" in intents:
                upgrade_from = parsed.get("zone")[0] if parsed.get("zone") else "o zonă"
                upgrade_to = parsed.get("zone")[1] if len(parsed.get("zone", [])) > 1 else "alta"
                question_for_process = f"Care sunt regulile de acces sau upgrade de la {upgrade_from} la {upgrade_to}?"

            # =================================================================
            # F. RAG FALLBACK
            # =================================================================
            cands = self.retriever.hybrid(query=question_for_process, index=self.index, top_k=top_k)

            if not self.is_answerable(cands, question_for_process):
                if lang == "ro":
                    return "Nu găsesc această informație specifică în baza de date disponibilă." + _closing(lang)
                return "I cannot find this specific info in the available data." + _closing(lang)

            if self.cross_encoder:
                try:
                    pairs = [[question_for_process, c["text"]] for c in cands]
                    scores = self.cross_encoder.predict(pairs)
                    rank = np.argsort(scores)[::-1]
                    cands = [cands[i] for i in rank]
                except Exception as e:
                    logging.error(f"Cross-encoder error: {e}")

            cand_texts = [c["text"] for c in cands[:top_k]]
            ctx = "\n".join(f"- {t}" for t in cand_texts)
            target_language = "Română" if lang == 'ro' else "English"

            system_prompt = system_prompt_for(lang)
            user_prompt = f"""
            Folosește CONTEXTUL de mai jos pentru a răspunde la ÎNTREBARE.
            REGULI DE RĂSPUNS:
            1. Răspunde SCURT și LA OBIECT.
            2. Răspunde OBLIGATORIU în limba {target_language}.
            3. FĂRĂ introduceri inutile.
            4. Dacă nu știi, spune "Nu am informația".

            ## CONTEXT
            {ctx}

            ## ÎNTREBARE
            {question_for_process}
            """
            
            full_prompt = system_prompt + "\n" + user_prompt
            final_answer = ""
            try:
                for partial in self.call_llm(full_prompt, lang=lang, model=model_name, options={"temperature": temperature}):
                    final_answer = partial
            except Exception as e:
                logging.error(f"Eroare LLM: {e}")
                return "A apărut o eroare de comunicare cu modelul."

            final_answer = final_answer.strip()
            filtered = self.filter_answer_by_context(final_answer, cand_texts, lang)
            
            if not filtered:
                if lang == "ro":
                    return "Nu pot confirma informația din datele disponibile." + _closing(lang)
                return "Info not verified in current data." + _closing(lang)

            return filtered + _closing(lang)