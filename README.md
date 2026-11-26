# RAG sur PDF

Pipeline RAG : extraction d'un PDF, découpage en chunks, embeddings multilingues
(sentence-transformers), index FAISS, puis réponse générée par Gemini avec citation des pages.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # puis renseigne GEMINI_API_KEY
```

## Utilisation

Place un PDF dans `data/` puis :

```bash
python main.py data/mon_document.pdf
```

## Pistes d'amélioration

- Sauvegarder / recharger l'index FAISS
- Interface Streamlit
- Évaluation de la qualité de la recherche
