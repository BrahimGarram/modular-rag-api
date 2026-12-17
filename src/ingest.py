"""
Indexation : chunking + embedding + sauvegarde dans ChromaDB.
À lancer UNE fois, puis quand les documents de data/ ou EMBEDDING_MODEL changent :
    python src/ingest.py
"""

from chunking import charger_documents, decouper
from config import DATA_DIR, DB_DIR
from embedder import creer_embedder, verifier_longueur
from vectordb import creer_collection, sauvegarder

if __name__ == "__main__":
    # 1. Chunking
    chunks = decouper(charger_documents(DATA_DIR))
    if not chunks:
        raise SystemExit(f"Aucun document .txt trouvé dans {DATA_DIR}")
    print(f"{len(chunks)} chunks")

    # 2. Embedding
    embedder = creer_embedder()
    print(f"Modèle d'embedding : {embedder.model_name}")
    verifier_longueur(embedder, chunks)
    vecteurs = embedder.encoder([c["texte"] for c in chunks])
    for chunk, vecteur in zip(chunks, vecteurs):
        chunk["vecteur"] = vecteur

    # 3. Sauvegarde dans ChromaDB (on recrée la collection pour éviter les doublons)
    collection = creer_collection()
    sauvegarder(collection, chunks)
    print(f"[OK] {collection.count()} chunks enregistrés dans {DB_DIR}")