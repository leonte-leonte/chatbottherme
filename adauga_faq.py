import json
import logging
import os
import csv

# --- Configurare ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

FAQ_SOURCE_FILE = 'faq_suport.csv'
CHUNK_TARGET_FILE = 'chunks_therme.jsonl'
SOURCE_URL_FOR_FAQ = "https://therme.ro/faq-added-from-csv" # URL fictiv pentru a identifica sursa

def run_faq_append():
    """
    Funcție principală care citește un fișier CSV cu noi FAQ-uri și le adaugă
    la fișierul de chunks existent, într-un format optimizat.
    Folosește modulul csv cu o configurație robustă pentru a gestiona formatări complexe.
    """
    logging.info(f"🚀 Se încearcă adăugarea de FAQ-uri personalizate din '{FAQ_SOURCE_FILE}'...")

    # Pasul 1: Verificăm dacă fișierul sursă există
    if not os.path.exists(FAQ_SOURCE_FILE):
        logging.warning(f"⚠️ Fișierul '{FAQ_SOURCE_FILE}' nu a fost găsit. Se continuă fără a adăuga FAQ-uri noi.")
        return

    # Pasul 2: Citim și validăm fișierul CSV folosind modulul 'csv' cu o configurație robustă
    faqs_to_process = []
    try:
        # Folosim encoding 'utf-8-sig' pentru a elimina automat BOM-ul (caracterul invizibil)
        with open(FAQ_SOURCE_FILE, mode='r', encoding='utf-8-sig') as infile:
            # --- MODIFICARE: Configurare robustă pentru cititorul de CSV ---
            reader = csv.reader(infile, quotechar='"', delimiter=',', quoting=csv.QUOTE_MINIMAL, skipinitialspace=True)
            
            # Verificăm header-ul
            header = next(reader)
            if header != ['Intrebare', 'Raspuns']:
                logging.error(f"❌ Fișierul CSV '{FAQ_SOURCE_FILE}' trebuie să conțină coloanele 'Intrebare' și 'Raspuns'. Am găsit: {header}")
                return
            
            # Citim fiecare rând și îl validăm
            for i, row in enumerate(reader, 2): # Start de la linia 2
                if len(row) != 2:
                    logging.warning(f"⚠️ Linia {i} din CSV este ignorată deoarece nu are exact 2 coloane. Conținut: {row}")
                    continue
                faqs_to_process.append(row)
        
        logging.info(f"✅ Au fost citite {len(faqs_to_process)} perechi valide Întrebare/Răspuns din CSV.")

    except Exception as e:
        logging.error(f"❌ A apărut o eroare la citirea sau procesarea fișierului CSV. Verificați formatarea, în special ghilimelele și virgulele.")
        logging.error(f"   Detalii eroare: {e}")
        return

    # Pasul 3: Formatăm noile FAQ-uri în formatul de "chunk"
    new_chunks = []
    for question, answer in faqs_to_process:
        if not question or not answer or not question.strip() or not answer.strip():
            logging.warning(f"⚠️ Se ignoră o linie goală sau invalidă din CSV.")
            continue

        # Formatăm textul într-un mod curat și semantic
        chunk_text = f"Întrebare: {question.strip()}\nRăspuns: {answer.strip()}"
        
        chunk = {
            "source": SOURCE_URL_FOR_FAQ,
            "page_title": "Întrebări Frecvente Suport",
            "section_title": "General", # Adăugăm o categorie generică
            "text": chunk_text
        }
        new_chunks.append(chunk)

    if not new_chunks:
        logging.warning("⚠️ Nu a fost generat niciun fragment nou valid din CSV. Procesul se oprește.")
        return

    # Pasul 4: Adăugăm noile fragmente la fișierul existent
    try:
        with open(CHUNK_TARGET_FILE, 'a', encoding='utf-8') as f:
            for chunk in new_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        logging.info(f"✅ {len(new_chunks)} fragmente noi au fost adăugate cu succes în '{CHUNK_TARGET_FILE}'.")

    except Exception as e:
        logging.error(f"❌ A apărut o eroare la scrierea în fișierul '{CHUNK_TARGET_FILE}': {e}")


if __name__ == "__main__":
    run_faq_append()

