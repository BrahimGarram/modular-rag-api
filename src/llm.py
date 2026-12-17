"""
Les LLM (modèles de génération).
Toutes les classes ont la même méthode generer() : le reste du code ne sait pas quel LLM est utilisé.
Pour en ajouter un : créer une classe qui hérite de LLM + l'ajouter dans creer_llm().
"""

from abc import ABC, abstractmethod

from config import LLM_MODEL, LLM_PROVIDER, LLM_TEMPERATURE


class LLM(ABC):
    """Ce que tout LLM doit savoir faire."""

    model_name: str

    @abstractmethod
    def generer(self, prompt: str, system: str) -> str:
        """Envoie le prompt (avec les instructions système) et renvoie la réponse."""


class GeminiLLM(LLM):
    """Gemini via l'API Google (clé GEMINI_API_KEY dans le .env)."""

    def __init__(self, model_name: str, temperature: float = 0.2):
        from google import genai  # importé seulement si utilisé

        self.model_name = model_name
        self.temperature = temperature
        self.client = genai.Client()  # lit automatiquement GEMINI_API_KEY

    def generer(self, prompt: str, system: str) -> str:
        from google.genai import types

        reponse = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.temperature,
            ),
        )
        if not reponse.text:
            raise RuntimeError("Le LLM n'a renvoyé aucun texte (réponse vide ou bloquée).")
        return reponse.text


def creer_llm() -> LLM:
    """Crée le bon LLM selon le .env (LLM_PROVIDER + LLM_MODEL)."""
    if LLM_PROVIDER == "gemini":
        return GeminiLLM(LLM_MODEL, LLM_TEMPERATURE)
    raise ValueError(f"LLM_PROVIDER inconnu : {LLM_PROVIDER!r}")