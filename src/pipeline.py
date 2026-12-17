"""
Le pipeline RAG : question -> retrieval -> prompt -> LLM -> réponse.
Utilisé par main.py (terminal) et api.py (serveur).
"""

from config import TOP_K
from embedder import Embedder
from generation import construire_prompt, generer_reponse
from llm import LLM
from retrieve import rechercher

REPONSE_SANS_CONTEXTE = "Je ne sais pas : aucune information pertinente n'a été trouvée dans le guide."


def repondre(question: str, embedder: Embedder, collection, llm: LLM, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Renvoie la réponse et les chunks utilisés."""
    chunks = rechercher(question, embedder, collection, k=k)
    if not chunks:
        return REPONSE_SANS_CONTEXTE, []
    prompt = construire_prompt(question, chunks)
    return generer_reponse(llm, prompt), chunks
