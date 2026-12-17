import pytest

from chunking import decouper, fusionner_titres
from generation import construire_prompt
from llm import LLM
from pipeline import REPONSE_SANS_CONTEXTE, repondre


class FakeEmbedder:
    model_name = "fake"

    def encoder(self, textes):
        return [[1.0, 0.0] for _ in textes]


class FakeCollection:
    def __init__(self, distances):
        self.distances = distances

    def query(self, query_embeddings, n_results):
        d = self.distances[:n_results]
        return {
            "ids": [[f"doc_{i}" for i in range(len(d))]],
            "documents": [[f"texte {i}" for i in range(len(d))]],
            "metadatas": [[{"source": "doc.txt"} for _ in d]],
            "distances": [d],
        }


class FakeLLM(LLM):
    model_name = "fake"

    def __init__(self):
        self.prompts = []

    def generer(self, prompt, system):
        self.prompts.append(prompt)
        return "réponse"


def test_decouper_ne_coupe_pas_les_emails():
    texte = "Contact : support@technova-exemple.tn pour toute question. " * 20
    chunks = decouper([{"source": "a.txt", "texte": texte}])
    assert all(not c["texte"].startswith("tn") for c in chunks)
    assert [c["id"] for c in chunks] == [f"a.txt_{i}" for i in range(len(chunks))]


def test_fusionner_titres_rattache_le_titre_au_paragraphe():
    paragraphe = "x" * 100
    assert fusionner_titres(["Livraison", paragraphe, "Fin"]) == ["Livraison\n" + paragraphe, "Fin"]


def test_construire_prompt_contient_question_et_sources():
    prompt = construire_prompt("Quel prix ?", [{"source": "doc.txt", "texte": "10 €"}])
    assert "Quel prix ?" in prompt
    assert "[Extrait 1 - source : doc.txt]" in prompt


def test_repondre_utilise_les_chunks():
    llm = FakeLLM()
    reponse, chunks = repondre("q", FakeEmbedder(), FakeCollection([0.1, 0.2]), llm, k=2)
    assert reponse == "réponse"
    assert [c["score"] for c in chunks] == pytest.approx([0.9, 0.8])
    assert "texte 0" in llm.prompts[0]


def test_repondre_sans_chunk_pertinent_n_appelle_pas_le_llm(monkeypatch):
    from retrieve import rechercher

    monkeypatch.setattr("pipeline.rechercher", lambda q, e, c, k: rechercher(q, e, c, k=k, score_min=0.5))
    llm = FakeLLM()
    reponse, chunks = repondre("q", FakeEmbedder(), FakeCollection([0.9]), llm)
    assert reponse == REPONSE_SANS_CONTEXTE
    assert chunks == []
    assert llm.prompts == []
