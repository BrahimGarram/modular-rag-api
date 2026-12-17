"""
Afficher le contenu de la base ChromaDB.
Lancer APRÈS ingest.py :  python src/voir_db.py
"""

from config import DB_DIR
from vectordb import ouvrir_collection

if __name__ == "__main__":
    collection = ouvrir_collection()
    print(f"Base : {DB_DIR}")
    print(f"Modèle d'embedding de la base : {collection.metadata.get('embedding_model')}")
    print(f"Nombre de chunks : {collection.count()}\n")

    # Récupérer tout le contenu : ids, textes, métadonnées et vecteurs
    contenu = collection.get(include=["documents", "metadatas", "embeddings"])

    for id_, texte, meta, vecteur in zip(
        contenu["ids"], contenu["documents"], contenu["metadatas"], contenu["embeddings"]
    ):
        print(f"--- {id_} ---")
        print(f"Métadonnées : {meta}")
        print(f"Texte       : {texte[:80]!r}...")
        print(f"Vecteur     : {len(vecteur)} nombres, début = {[round(float(x), 4) for x in vecteur[:5]]}\n")
