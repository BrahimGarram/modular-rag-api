"""
Configuration du projet : TOUS les réglages sont lus ici, depuis le fichier .env.
Pour changer de modèle, on modifie le .env, pas le code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet (le dossier qui contient src/, data/, .env)
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# --- LLM (génération) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# --- Embedding ---
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# --- Documents et chunking ---
DATA_DIR = ROOT_DIR / "data"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# --- Base vectorielle ---
DB_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "technova")

# --- Recherche ---
TOP_K = int(os.getenv("TOP_K", "3"))  # nombre de chunks mis dans le prompt
SCORE_MIN = float(os.getenv("SCORE_MIN", "0.0"))  # chunks en dessous de ce score ignorés