"""
Les modèles d'embedding.
Toutes les classes ont les mêmes méthodes : le reste du code ne sait pas quel modèle est utilisé.
Pour en ajouter un : créer une classe qui hérite de Embedder + l'ajouter dans creer_embedder().
"""

from abc import ABC, abstractmethod

from config import EMBEDDING_MODEL, EMBEDDING_PROVIDER


class Embedder(ABC):
    """Ce que tout modèle d'embedding doit savoir faire."""

    model_name: str
    limite_tokens: int | None = None  # None = pas de limite connue

    @abstractmethod
    def encoder(self, textes: list[str]) -> list[list[float]]:
        """Transforme une liste de textes en une liste de vecteurs."""

    def compter_tokens(self, texte: str) -> int | None:
        """Nombre de tokens d'un texte (None si on ne sait pas le calculer)."""
        return None


class SentenceTransformerEmbedder(Embedder):
    """Modèle local, gratuit, avec la bibliothèque sentence-transformers."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # importé seulement si utilisé

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.limite_tokens = self.model.max_seq_length

    def encoder(self, textes: list[str]) -> list[list[float]]:
        vecteurs = self.model.encode(textes, show_progress_bar=len(textes) > 1)
        return vecteurs.tolist()  # tableau numpy -> listes Python

    def compter_tokens(self, texte: str) -> int:
        return len(self.model.tokenizer(texte)["input_ids"])


def creer_embedder() -> Embedder:
    """Crée le bon embedder selon le .env (EMBEDDING_PROVIDER + EMBEDDING_MODEL)."""
    if EMBEDDING_PROVIDER == "sentence-transformers":
        return SentenceTransformerEmbedder(EMBEDDING_MODEL)
    raise ValueError(f"EMBEDDING_PROVIDER inconnu : {EMBEDDING_PROVIDER!r}")


def verifier_longueur(embedder: Embedder, chunks: list[dict]) -> None:
    """Affiche les chunks qui dépassent la limite de tokens du modèle."""
    if embedder.limite_tokens is None:
        return
    trop_longs = 0
    for chunk in chunks:
        nb_tokens = embedder.compter_tokens(chunk["texte"])
        if nb_tokens is not None and nb_tokens > embedder.limite_tokens:
            trop_longs += 1
            print(f"  [!] {chunk['id']} : {nb_tokens} tokens (limite {embedder.limite_tokens}) → la fin sera ignorée")
    if trop_longs == 0:
        print(f"  [OK] Tous les chunks respectent la limite de {embedder.limite_tokens} tokens")