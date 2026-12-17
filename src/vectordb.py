"""
Accès à la base vectorielle ChromaDB (utilisé par ingest.py, retrieve.py et voir_db.py).
"""

import chromadb
from chromadb.errors import NotFoundError

from config import COLLECTION_NAME, DB_DIR, EMBEDDING_MODEL


def _client():
    return chromadb.PersistentClient(path=str(DB_DIR))


def creer_collection():
    """Supprime l'ancienne collection et en crée une vide (utilisé par ingest.py)."""
    client = _client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    return client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",              # comparer avec la similarité cosinus
            "embedding_model": EMBEDDING_MODEL,  # on retient avec quel modèle la base a été créée
        },
    )


def ouvrir_collection():
    """Ouvre la collection existante et vérifie qu'elle correspond au modèle d'embedding du .env."""
    try:
        collection = _client().get_collection(COLLECTION_NAME)
    except NotFoundError as e:
        raise RuntimeError("La base n'existe pas encore : lance d'abord  python src/ingest.py") from e

    modele_de_la_base = (collection.metadata or {}).get("embedding_model")
    if modele_de_la_base != EMBEDDING_MODEL:
        raise RuntimeError(
            f"La base a été créée avec le modèle {modele_de_la_base!r}, "
            f"mais le .env indique {EMBEDDING_MODEL!r}. Relance  python src/ingest.py"
        )
    return collection


def sauvegarder(collection, chunks: list[dict]) -> None:
    """Enregistre les chunks (id, texte, vecteur, source) dans ChromaDB."""
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["texte"] for c in chunks],
        embeddings=[c["vecteur"] for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
    )