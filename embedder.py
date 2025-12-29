# -*- coding: utf-8 -*-
"""
Therme Bucharest Embedder v2.5 – versiune stabilizată pentru acuratețe
---------------------------------------------------------------------
✔ Optimizat pentru BAAI/bge-m3 (multilingv, cross-lingual)
✔ Normalizează texte (fără newline, whitespace redundant)
✔ Detectează topicuri extinse: prețuri, program, wellness, evenimente etc.
✔ Include titlu/secțiune clar, fără redundanțe
✔ Normalize embeddings (float32) pentru FAISS inner_product
✔ Compatibil 100% cu retrieverul din qa.py
"""

import os
import json
import logging
import numpy as np
import faiss
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ------------------------------
# CONFIGURARE
# ------------------------------
EMBED_MODEL_NAME   = "BAAI/bge-m3"
CHUNK_SOURCE_FILE  = "chunks_therme.jsonl"
FAISS_INDEX_FILE   = "therme_faiss_m3.index"
CHUNK_DATA_FILE    = "therme_chunks_m3.pkl"

# FAISS HNSW
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200

# Model
MAX_SEQ_LENGTH = 512
BATCH_SIZE_GPU = 192
CPU_PROCESSES  = max(2, os.cpu_count() // 2)

# ------------------------------
# UTILS
# ------------------------------
def detect_topic(chunk: dict) -> str:
    """Identifică topicul principal al fragmentului pentru a ghida embeddingul."""
    text = (chunk.get("text") or "").lower()
    title = (chunk.get("page_title") or "").lower()
    all_txt = f"{title} {text}"

    if any(k in all_txt for k in ["sauna fest", "aufguss", "festival", "eveniment", "evening special"]):
        return "Evenimente, oferte și festivaluri"
    if any(k in all_txt for k in ["preț", "pret", "tarif", "bilet", "smart pass", "abonament", "cost"]):
        return "Prețuri, bilete și oferte"
    if any(k in all_txt for k in ["program", "orar", "deschis", "închidere", "hours", "open", "schedule"]):
        return "Program și orar"
    if any(k in all_txt for k in ["masaj", "tratament", "wellness", "spa", "saună", "sauna"]):
        return "Wellness, saune și tratamente"
    if any(k in all_txt for k in ["acces", "reguli", "regulament", "copii", "vârstă", "entry", "access rules"]):
        return "Reguli și condiții de acces"
    if any(k in all_txt for k in ["restaurant", "food", "mâncare", "bar", "drink", "băutură"]):
        return "Restaurante și baruri"
    if any(k in all_txt for k in ["retur", "ramburs", "refund", "anulare", "cancel", "payment"]):
        return "Plăți, retururi și anulări"
    return "Informații generale"

def clean_text(t: str) -> str:
    """Normalizează textul: spații, diacritice, linii goale."""
    if not t:
        return ""
    t = t.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    while "  " in t:
        t = t.replace("  ", " ")
    return t.strip()

def augment_chunk_text_for_embedding(chunk: dict) -> str:
    topic = detect_topic(chunk)
    page_title = clean_text(chunk.get("page_title") or "")
    section_title = clean_text(chunk.get("section_title") or "")
    text = clean_text(chunk.get("text") or "")

    # 🚀 ADĂUGAT: semnal clar pentru modelul semantic
    summary_hint = ""
    if "preț" in text or "bilet" in text:
        summary_hint = "Acest text conține informații despre tarife și tipuri de bilete."
    elif "copii" in text or "vârst" in text:
        summary_hint = "Acest text descrie reguli de vârstă și acces în diverse zone."
    elif "program" in text:
        summary_hint = "Acest text oferă informații despre programul de funcționare."
    elif "saună" in text or "masaj" in text:
        summary_hint = "Acest text se referă la zona wellness și tratamente."

    parts = [
        f"Tema: {topic}",
        f"Tip informație: {summary_hint}",
        f"Pagina: {page_title}" if page_title else "",
        f"Secțiune: {section_title}" if section_title and section_title.lower() not in page_title.lower() else "",
        f"Conținut: {text}"
    ]
    return "\n".join([p for p in parts if p])


def iter_jsonl(path: str):
    """Iterează fișierul JSONL în mod robust (suport UTF-8, orjson fallback)."""
    import orjson
    with open(path, "rb") as f:
        for ln, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield orjson.loads(raw)
            except Exception as e:
                logging.warning(f"Linia {ln} invalidă ({e}); ignorată.")

# ------------------------------
# PRINCIPAL
# ------------------------------
def create_vector_store():
    if not Path(CHUNK_SOURCE_FILE).exists():
        logging.error(f"❌ Fișierul sursă '{CHUNK_SOURCE_FILE}' lipsește.")
        return

    logging.info("📖 Încarc fragmente din JSONL...")
    chunks = [obj for obj in iter_jsonl(CHUNK_SOURCE_FILE) if (obj.get("text") or "").strip()]
    if not chunks:
        logging.error("❌ Niciun fragment valid găsit.")
        return
    logging.info(f"✅ {len(chunks)} fragmente valide detectate.")

    logging.info("🧩 Pregătesc texte augmentate pentru embedding...")
    texts = [augment_chunk_text_for_embedding(c) for c in chunks]

    # --- MODEL ---
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"🚀 Încarc modelul '{EMBED_MODEL_NAME}' pe {device}...")
    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH

    logging.info("⚙️ Generez embedding-uri...")
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE_GPU,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    dim = emb.shape[1]
    logging.info(f"✅ Embeddings generate: shape={emb.shape}, dim={dim}")

    # --- FAISS ---
    try:
        faiss.omp_set_num_threads(os.cpu_count() or 4)
    except Exception:
        pass

    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(emb)
    faiss.write_index(index, FAISS_INDEX_FILE)
    logging.info(f"💾 FAISS salvat: '{FAISS_INDEX_FILE}' ({index.ntotal} vectori)")

    with open(CHUNK_DATA_FILE, "wb") as f:
        pickle.dump(chunks, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"💾 Chunks salvați: '{CHUNK_DATA_FILE}'")

    logging.info("🎯 Index creat cu succes și gata de utilizare!")

# ------------------------------
# EXECUȚIE
# ------------------------------
if __name__ == "__main__":
    create_vector_store()
