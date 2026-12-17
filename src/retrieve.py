"""
Recherche dans ChromaDB (sans refaire le chunking ni l'embedding des documents).
Test :  python src/retrieve.py   (après ingest.py)
"""

from config import SCORE_MIN, TOP_K
from embedder import Embedder, creer_embedder
from vectordb import ouvrir_collection


def rechercher(
    question: str, embedder: Embedder, collection, k: int = TOP_K, score_min: float = SCORE_MIN
) -> list[dict]:
    """Renvoie les k chunks les plus proches de la question."""
    # 1. Vectoriser la question avec le MÊME modèle que les chunks
    vecteur_question = embedder.encoder([question])[0]

    # 2. ChromaDB compare ce vecteur à tous les vecteurs enregistrés
    res = collection.query(query_embeddings=[vecteur_question], n_results=k)

    # 3. Mettre le résultat dans une liste simple ([0] = résultats de la 1re question)
    resultats = []
    for id_, texte, meta, distance in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        score = 1 - distance  # distance cosinus -> similarité cosinus
        if score < score_min:
            continue
        resultats.append({"id": id_, "texte": texte, "source": meta["source"], "score": score})
    return resultats


if __name__ == "__main__":
    embedder = creer_embedder()
    collection = ouvrir_collection()
    print(f"{collection.count()} chunks dans la base")

    questions = [
        "Comment se fait le paiement ?",
        "Combien coûte l'envoi rapide ?",
        "Est-ce que je peux retourner des écouteurs ?",
    ]
    for question in questions:
        print(f"\nQuestion : {question}")
        for r in rechercher(question, embedder, collection):
            print(f"  {r['score']:.3f}  {r['id']}  {r['texte'][:60]!r}")