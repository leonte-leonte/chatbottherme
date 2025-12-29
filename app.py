# -*- coding: utf-8 -*-
"""
Enterprise Gradio app for Therme București (Thermy)
--------------------------------------------------
v2.0 - Performanță și Stabilitate
- Modelele (Embed, CrossEncoder) se încarcă o singură dată pe GPU (dacă e disponibil).
- Folosește o clasă QA_System pentru a gestiona starea (modele, index, date).
- Rezolvă eroarea critică String vs. Generator (TypeError).
"""
import os
import json
import pickle
import logging
import socket
from datetime import datetime
from ftfy import fix_text
import requests

import gradio as gr
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# NOU: Importăm CrossEncoder pentru a-l încărca pe GPU
try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

# QA enterprise (asigură-te că fișierul qa.py este în același folder)
# MODIFICAT: Importăm clasele, nu funcțiile globale
from qa import Retriever, QA_System, stable_detect

# ---------- CONFIGURARE GENERALĂ ----------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

EMBED_MODEL_NAME = "BAAI/bge-m3"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2" # NOU
INDEX_FILE = "therme_faiss_m3.index"
CHUNK_FILE = "therme_chunks_m3.pkl"
THERME_DATA_FILE = "therme_COMPLET.json"  # opțional
FEEDBACK_FILE = "therme_feedback.jsonl"
CONFIG_FILE = "therme_config.json"
CONVERSATION_LOG_FILE = "conversation_log.jsonl"


def detect_lmstudio_models():
    # ... (funcția rămâne neschimbată) ...
    url = "http://127.0.0.1:1234/v1/models"
    try:
        r = requests.get(url, timeout=2)
        if r.status_code == 200:
            j = r.json()
            if isinstance(j, dict) and "data" in j:
                models = [m["id"] for m in j["data"] if "id" in m]
                if models:
                    logging.info(f"Modele LM Studio detectate: {models}")
                    return sorted(models)
        logging.warning(f"LM Studio /v1/models a răspuns: {r.status_code}")
    except Exception as e:
        logging.warning(f"Nu s-au putut detecta modelele LM Studio: {e}")
    return ["meta-llama-3-8b-instruct"]

# ---------- ÎNCĂRCARE RESURSE LA PORNIRE (MODIFICAT) ----------
try:
    logging.info("🚀 Se încarcă resursele...")
    import torch
    import time

    # Detectare GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logging.info(f"💪 GPU activ: {gpu_name} ({gpu_mem:.1f} GB VRAM disponibile)")
    else:
        logging.warning("⚠️ Nu s-a detectat GPU CUDA – rulare pe CPU (lent).")

    start_time = time.time()


    # 1. Modelul de Embedding (pe GPU/CPU)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=device)

    # 2. Modelul Cross-Encoder (pe GPU/CPU) - NOU
    cross_encoder = None
    if CrossEncoder is not None:
        try:
            cross_encoder = CrossEncoder(CROSS_ENCODER_NAME, device=device)
            logging.info("Cross-encoder reranker încărcat pe {device}.")
        except Exception as e_ce:
            logging.warning(f"Cross-encoder nu a putut fi încărcat: {e_ce}")
    else:
        logging.warning("Cross-encoder nu este instalat; se continuă fără reranking.")

    # 3. Indexul FAISS
    index = faiss.read_index(INDEX_FILE)
    try:
        if hasattr(index, 'hnsw'):
            index.hnsw.efSearch = 50
            logging.info("Setat efSearch pentru index HNSW.")
        elif hasattr(index, 'index') and hasattr(index.index, 'hnsw'):
            index.index.hnsw.efSearch = 50
            logging.info("Setat efSearch pentru index HNSW compozit.")
    except Exception as e_faiss:
        logging.warning(f"Nu s-a putut seta efSearch: {e_faiss}")

    # 4. Chunks (Datele text)
    with open(CHUNK_FILE, "rb") as f:
        chunks_data = pickle.load(f)

    # 5. Date opționale
    therme_data = {}
    if os.path.exists(THERME_DATA_FILE):
        with open(THERME_DATA_FILE, "r", encoding="utf-8") as f:
            therme_data = json.load(f)

    # 6. Inițializare Retriever (MODIFICAT)
    # Acum primește și embed_model pentru a construi indexul BM25
    retriever = Retriever(chunks=chunks_data, embed_model=embed_model)

    # 7. Inițializare Sistem QA (MODIFICAT)
    # Injectăm toate resursele o singură dată
    qa_system = QA_System(
        index=index,
        retriever=retriever,
        embed_model=embed_model,
        cross_encoder=cross_encoder,
        chunks_data=chunks_data
    )

    logging.info(f"✅ Resurse încărcate: {index.ntotal} vectori / {len(chunks_data)} chunks.")
except Exception as e:
    logging.error(f"❌ EROARE CRITICĂ la încărcarea resurselor: {e}. Asigură-te că fișierele .index și .pkl există.", exc_info=True)
    raise SystemExit(1)

# ---------- CONFIG / FEEDBACK LOGIC ----------
# ... (funcțiile load_config, save_config, load_feedback, save_feedback, log_conversation rămân neschimbate) ...
def load_config():
    default_config = {"top_k": 8, "temperature": 0.0, "model": "mistralai/mistral-nemo-instruct-2407", "lang_mode": "auto"}
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                loaded_config = json.load(f)
                default_config.update(loaded_config)
                return default_config
        except json.JSONDecodeError:
            logging.error(f"Eroare la citirea {CONFIG_FILE}. Se folosesc valorile implicite.")
            return default_config
    return default_config


def save_config(cfg):
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        logging.error(f"Eroare la salvarea {CONFIG_FILE}: {e}")


config = load_config()


def load_feedback():
    if not os.path.exists(FEEDBACK_FILE):
        return []
    entries = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                entry = json.loads(line)
                if "q_embedding" in entry and isinstance(entry["q_embedding"], list):
                    entry["q_embedding"] = np.array(entry["q_embedding"], dtype=np.float32)
                    entries.append(entry)
                elif "q_embedding" in entry and isinstance(entry["q_embedding"], np.ndarray):
                     entry["q_embedding"] = entry["q_embedding"].astype(np.float32)
                     entries.append(entry)
                else:
                    logging.warning(f"Intrare feedback la linia {line_num} ignorată: 'q_embedding' lipsește sau nu este o listă/array.")
            except json.JSONDecodeError as e:
                logging.warning(f"Linie invalidă ({line_num}) în fișierul de feedback ignorată: {e} - Linie: {line.strip()}")
            except Exception as e:
                logging.error(f"Eroare la încărcarea unei intrări de feedback (linia {line_num}): {e}")
                continue 
    return entries


def save_feedback(entry):
    entry_to_save = entry.copy()
    if isinstance(entry_to_save.get("q_embedding"), np.ndarray):
        entry_to_save["q_embedding"] = entry_to_save["q_embedding"].tolist()
    try:
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry_to_save, ensure_ascii=False) + '\n')
    except Exception as e:
        logging.error(f"Eroare la salvarea feedback-ului: {e}")


feedback_entries = load_feedback()
logging.info(f"✅ {len(feedback_entries)} intrări de feedback încărcate.")


def log_conversation(question, answer, lang):
    log_entry = {
        "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "language": lang,
        "question": question,
        "answer": answer,
    }
    try:
        with open(CONVERSATION_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    except Exception as e:
        logging.error(f"Eroare la salvarea log-ului conversației: {e}")

# ---------- UI LOGIC ----------
with gr.Blocks(css=".gradio-container { font-family: Arial, sans-serif; font-size: 16px; }") as demo:
    gr.Markdown("## 🏝️ **Therme București – Asistent Virtual AI**")

    selected_language = gr.State(config.get("lang_mode", "auto"))

    with gr.Accordion("⚙️ Configurații Avansate", open=False):
        available_models = detect_lmstudio_models()
        current_model = config.get("model", "meta-llama-3-8b-instruct")
        if current_model not in available_models:
            available_models.append(current_model) 

        model_dd = gr.Dropdown(
            available_models,
            value=current_model,
            label="Model LLM (via LM Studio)",
            interactive=True
        )
        topk_slider = gr.Slider(3, 30, value=config.get("top_k", 8), step=1, label="Relevanță (Nr. Chunks)")
        temp_slider = gr.Slider(0.0, 1.0, value=config.get("temperature", 0.1), step=0.05, label="Creativitate (Temperature)")
        lang_dd = gr.Dropdown([
            ("Auto (RO/EN)", "auto"), ("Română", "ro"), ("English", "en")
        ], value=config.get("lang_mode", "auto"), label="Limbă răspuns")
        
    welcome_ro = "Bun venit la Therme București! 👋\n\n💡 Formulați întrebarea clar (zonă, interval, persoane).\n🌐 Limba răspuns: Română."
    welcome_en = "Welcome to Therme Bucharest! 👋\n\n💡 Ask clearly (area, time, people).\n🌐 Answer language: English."

    chatbot = gr.Chatbot(
        label="Conversație",
        height=520,
        value=[
            [None, "Bun venit la Therme București! 👋 / Welcome to Therme București! 👋\n\n💡 Descrieți întrebarea cât mai clar (zonă, interval, persoane).\n🌐 Limba răspuns: Auto (detectez RO/EN).\n"]
        ]
    )

    with gr.Row():
        msg = gr.Textbox(label="Întrebare / Question", placeholder="Ex: Care sunt prețurile? / What are the prices?", scale=7, autofocus=True, container=False)
        send_btn = gr.Button("▶️ Trimite", variant="primary", scale=1, min_width=120)
        regen_btn = gr.Button("🔁 Regenerare", variant="secondary", scale=1, min_width=120)

    last_question = gr.State("")
    last_answer = gr.State("")

    with gr.Accordion("👍👎 Feedback pentru ultimul răspuns", open=False) as feedback_accordion:
        feedback_radio = gr.Radio(["👍 Bun", "👎 Greșit"], label="Calitate Răspuns")
        correct_answer_box = gr.Textbox(label="Opțional: Răspunsul corect/complet", lines=3, visible=False)
        submit_feedback_btn = gr.Button("Trimite Feedback")

    feedback_status = gr.Markdown()

    # --- Handlers ---
    def user_sends_message(user_message, history):
        if not user_message.strip():
            return "", history
        return "", history + [[user_message, None]]

    # MODIFICAT: Funcția bot_responds
    def bot_responds(history, model_name, top_k, temp, lang_mode):
        global feedback_entries, qa_system # Folosim sistemul QA global

        if not history or history[-1][0] is None:
            yield history, "", "", gr.update(open=False), gr.update(interactive=True)
            return

        question = history[-1][0]

        chat_history_formatted = []
        for turn in history[:-1]:
            if turn[0] is not None and turn[1] is not None:
                chat_history_formatted.append({"q": turn[0], "a": turn[1]})

        lang_eff = stable_detect(question) if lang_mode == "auto" else lang_mode

        history[-1][1] = "Typing..."
        yield history, question, "Typing...", gr.update(open=False), gr.update(interactive=False)

        response_full = "" # Inițializăm
        try:
            # Apelăm metoda din clasa QA_System
            response = qa_system.supreme_qa(
                question=question,
                feedback_entries=feedback_entries,
                lang=lang_eff,
                chat_history=chat_history_formatted,
                model_name=model_name,
                temperature=temp,
                top_k=top_k
            )
            if device == "cuda":
                torch.cuda.synchronize()
            logging.info(f"✅ Sistem QA încărcat complet în {time.time() - start_time:.1f}s.")

            # NOU: Verificăm dacă răspunsul e string (direct) sau generator (stream)
            if isinstance(response, str):
                # Cazul 1: Răspuns direct (Guardrail, preț, feedback hit)
                response_full = response
                history[-1][1] = response_full
            
            else:
                # Cazul 2: Răspuns în stream (LLM RAG)
                partial_text = ""
                for partial in response:
                    partial_text = partial
                    history[-1][1] = partial_text
                    # Trimitem actualizarea UI în timp real
                    yield history, question, partial_text, gr.update(open=False), gr.update(interactive=False)
                response_full = partial_text or "Nu am primit niciun conținut."

        except Exception as e_qa:
            logging.error(f"Eroare în apelul supreme_qa: {e_qa}", exc_info=True)
            response_full = "Ne pare rău, a apărut o eroare la conectarea cu modelul local."
            history[-1][1] = response_full

        # --- Logică comună de final (se execută după try/except) ---

        # Curățăm textul final
        response_full = fix_text(response_full)
        history[-1][1] = response_full
        
        # Logăm conversația (acum loghează și răspunsurile directe)
        log_conversation(question, response_full, lang_eff)

        # Persistă setări curente
        cfg = {
            "model": model_name,
            "top_k": int(top_k),
            "temperature": float(temp),
            "lang_mode": lang_mode,
        }
        save_config(cfg)

        # Yield final: Actualizează UI cu răspunsul complet și reactivează butoanele
        yield history, question, response_full, gr.update(open=True), gr.update(interactive=True)


    def process_feedback(question, answer, feedback_choice, correct_answer_text):
        global feedback_entries, embed_model # Folosim embed_model global pt feedback

        if not question or not feedback_choice:
            message = "Nu există un răspuns pentru care să oferi feedback." if not question else "Alege o opțiune de feedback."
            return gr.update(value=message), gr.update(open=True), gr.update(value="", visible=False)

        feedback_value = "good" if feedback_choice == "👍 Bun" else "bad"
        final_correct_answer = (correct_answer_text.strip() if feedback_value == "bad" and correct_answer_text.strip() else answer)

        try:
            # Folosim modelul global (încărcat pe GPU)
            q_embedding_array = embed_model.encode([question], normalize_embeddings=True, convert_to_numpy=True)
            if q_embedding_array is None or q_embedding_array.ndim == 0:
                raise ValueError("Modelul de embedding nu a returnat un vector valid.")
            q_embedding = q_embedding_array[0] 

            feedback_exists = False
            for entry in feedback_entries:
                if entry.get("question") == question and entry.get("feedback") == feedback_value:
                    feedback_exists = True
                    break

            if feedback_exists:
                status_message = "ℹ️ Feedback similar deja înregistrat."
            else:
                entry = {
                    "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                    "question": question,
                    "q_embedding": q_embedding,
                    "given_answer": answer,
                    "feedback": feedback_value,
                    "correct_answer": final_correct_answer,
                }
                save_feedback(entry) 
                entry["q_embedding"] = np.array(q_embedding, dtype=np.float32)
                feedback_entries.append(entry)
                status_message = "✅ Mulțumim pentru feedback!"

        except Exception as e:
            logging.error(f"Eroare la procesarea feedback-ului: {e}", exc_info=True)
            status_message = f"❌ Eroare la procesarea feedback-ului: {e}"

        return gr.update(value=status_message), gr.update(open=False), gr.update(value=None), gr.update(value="", visible=False)

    # --- Wiring ---
    # ... (secțiunea de wiring rămâne neschimbată) ...
    response_args = {
        "fn": bot_responds,
        "inputs": [chatbot, model_dd, topk_slider, temp_slider, lang_dd],
        "outputs": [chatbot, last_question, last_answer, feedback_accordion, send_btn], 
        "concurrency_limit": 1 
    }

    msg.submit(
        user_sends_message,
        [msg, chatbot],
        [msg, chatbot],
        queue=False 
    ).then(**response_args)

    send_btn.click(
        user_sends_message,
        [msg, chatbot],
        [msg, chatbot],
        queue=False
    ).then(**response_args)

    def setup_regen(history):
        if not history or history[-1][0] is None:
            if history and history[-1][1] == "Typing...": return history
            return history
        history[-1][1] = None
        return history

    regen_btn.click(
        setup_regen,
        [chatbot],
        [chatbot],
        queue=False
    ).then(**response_args) 

    submit_feedback_btn.click(
        process_feedback,
        [last_question, last_answer, feedback_radio, correct_answer_box],
        [feedback_status, feedback_accordion, feedback_radio, correct_answer_box],
    )
    
    feedback_radio.change(
        lambda choice: gr.update(visible=(choice == "👎 Greșit")),
        inputs=feedback_radio,
        outputs=correct_answer_box
    )


# ---------- LANSARE SERVER LOCAL ----------
# ... (secțiunea __main__ rămâne neschimbată) ...
if __name__ == "__main__":
    def get_local_ip():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            IP = s.getsockname()[0]
        except Exception:
            IP = '127.0.0.1'
        finally:
            s.close()
        return IP

    PORT = 8000
    local_ip_address = get_local_ip()

    print("========================================================================")
    print(f"🚀 Chatbot-ul rulează pe portul {PORT}")
    print(f"   - Acces local: http://127.0.0.1:{PORT}")
    if local_ip_address != '127.0.0.1':
        print(f"   - Acces rețea locală: http://{local_ip_address}:{PORT}")
    print("   PENTRU A OPRI: Apasă CTRL+C în acest terminal.")
    print("========================================================================")

    demo.queue().launch(server_name="0.0.0.0", server_port=PORT)