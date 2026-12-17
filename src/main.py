"""
RAG en ligne de commande.
Lancer APRÈS ingest.py :  python src/main.py
"""

from embedder import creer_embedder
from llm import creer_llm
from pipeline import repondre
from vectordb import ouvrir_collection

if __name__ == "__main__":
    embedder = creer_embedder()
    collection = ouvrir_collection()
    llm = creer_llm()

    print(f"RAG prêt : {collection.count()} chunks | embedding : {embedder.model_name} | LLM : {llm.model_name}")
    print("Tape 'q' pour quitter.")

    while True:
        try:
            question = input("\nTa question : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue

        try:
            reponse, chunks = repondre(question, embedder, collection, llm)
        except Exception as e:
            print(f"Erreur : {e}")
            continue

        print("\nRéponse :", reponse)
        if chunks:
            print("Sources  :", ", ".join(f"{c['id']} ({c['score']:.2f})" for c in chunks))
