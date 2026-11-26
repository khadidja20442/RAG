"""Pipeline RAG : PDF -> chunks -> embeddings -> FAISS -> réponse Gemini."""
import os

# À définir AVANT d'importer torch et faiss (évite le segfault sur Mac Intel)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import glob
import time

import torch  # torch doit être importé avant faiss
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_pdf(path):
    """Extrait le texte page par page."""
    reader = PdfReader(path)
    name = os.path.basename(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "page": i + 1, "source": name})
    return pages


def split_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Découpe chaque page en chunks avec chevauchement."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            content = text[start:start + chunk_size].strip()
            if content:
                chunks.append({
                    "text": content,
                    "page": page["page"],
                    "source": page["source"],
                })
            start += chunk_size - overlap
    return chunks


class RAG:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.chunks = []
        self.index = None
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.llm = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    def build_index(self, path):
        """path : un fichier PDF ou un dossier contenant des PDF."""
        if os.path.isdir(path):
            pdf_files = sorted(glob.glob(os.path.join(path, "*.pdf")))
        else:
            pdf_files = [path]

        if not pdf_files:
            raise FileNotFoundError(f"Aucun PDF trouvé dans {path}")

        pages = []
        for pdf in pdf_files:
            print(f"Lecture de {os.path.basename(pdf)}...")
            pages.extend(load_pdf(pdf))

        if not pages:
            raise ValueError("Aucun texte extrait (PDF scannés ?).")

        self.chunks = split_pages(pages)
        print(f"{len(pdf_files)} PDF, {len(self.chunks)} chunks.")

        embeddings = self.model.encode(
            [c["text"] for c in self.chunks],
            batch_size=16,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.ascontiguousarray(embeddings, dtype="float32"))

    def search(self, question, k=5):
        vec = self.model.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(vec, k)
        return [(float(s), self.chunks[i]) for s, i in zip(scores[0], indices[0])]

    def _generate(self, prompt):
        """Appelle Gemini avec réessais, puis modèle de secours."""
        models = [self.llm, "gemini-3.5-flash"]
        last_error = None
        for model in models:
            for attempt in range(3):
                try:
                    return self.client.models.generate_content(
                        model=model, contents=prompt
                    )
                except Exception as e:
                    last_error = e
                    message = str(e)
                    # On réessaie seulement pour surcharge (503) ou quota (429)
                    if "503" in message or "429" in message:
                        time.sleep(2 ** attempt * 2)  # 2 s, 4 s, 8 s
                    else:
                        raise
        raise last_error

    def ask(self, question, k=5):
        results = self.search(question, k)
        context = "\n".join(
            f"Source : {c['source']}\nPage : {c['page']}\nContenu : {c['text']}\n"
            for _, c in results
        )
        prompt = f"""Tu es un assistant expert en traitement du langage naturel.

Réponds à la question en français en utilisant uniquement les informations présentes dans le contexte.
Si l'information est absente, indique-le clairement.
Cite les documents et les pages utilisés dans ta réponse.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
"""
        response = self._generate(prompt)
        if response.text:
            return response.text

        if response.candidates:
            reason = str(response.candidates[0].finish_reason)
        elif response.prompt_feedback:
            reason = f"requête bloquée ({response.prompt_feedback.block_reason})"
        else:
            reason = "inconnue"
        return f"[Gemini n'a pas renvoyé de réponse. Raison : {reason}]"