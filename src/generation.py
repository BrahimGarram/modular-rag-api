"""
Génération : construire le prompt et demander la réponse au LLM.
Ce fichier ne sait pas quel LLM est utilisé : il appelle seulement llm.generer().
"""

from llm import LLM
from prompts import EXTRAIT_TEMPLATE, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


def construire_prompt(question: str, chunks: list[dict]) -> str:
    """Met les chunks trouvés et la question dans un seul texte pour le LLM."""
    contexte = "\n\n".join(
        EXTRAIT_TEMPLATE.format(numero=i, source=c["source"], texte=c["texte"])
        for i, c in enumerate(chunks, start=1)
    )
    return USER_PROMPT_TEMPLATE.format(contexte=contexte, question=question)


def generer_reponse(llm: LLM, prompt: str) -> str:
    """Envoie le prompt au LLM, avec les instructions système."""
    return llm.generer(prompt, system=SYSTEM_PROMPT)