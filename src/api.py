"""
API FastAPI pour poser des questions au RAG.

Lancer (depuis la racine du projet, APRÈS ingest.py) :
    uvicorn api:app --app-dir src --reload
ou simplement :
    python src/api.py

Documentation interactive : http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from config import TOP_K
from embedder import creer_embedder
from llm import creer_llm
from pipeline import repondre
from vectordb import ouvrir_collection

logger = logging.getLogger("rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Les objets lourds sont chargés une seule fois au démarrage
    app.state.embedder = creer_embedder()
    app.state.collection = ouvrir_collection()
    app.state.llm = creer_llm()
    yield


app = FastAPI(
    title="RAG TechNova",
    description="Pose une question sur le guide client TechNova.",
    lifespan=lifespan,
)


# ---------- Formats des données (entrée et sortie) ----------

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, examples=["Combien coûte la livraison express ?"])
    k: int = Field(TOP_K, ge=1, le=10, description="Nombre de chunks à mettre dans le prompt")


class Source(BaseModel):
    id: str
    source: str
    score: float
    texte: str


class ReponseRAG(BaseModel):
    question: str
    reponse: str
    sources: list[Source]


# ---------- Les routes (endpoints) ----------

@app.get("/health")
def health(request: Request):
    """Vérifier que l'API fonctionne."""
    return {"status": "ok", "chunks": request.app.state.collection.count()}


@app.post("/ask", response_model=ReponseRAG)
def ask(req: QuestionRequest, request: Request):
    """Poser une question : retrieval -> prompt -> LLM -> réponse + sources."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    state = request.app.state
    try:
        reponse, chunks = repondre(question, state.embedder, state.collection, state.llm, k=req.k)
    except Exception:
        logger.exception("Échec du pipeline RAG")
        raise HTTPException(status_code=502, detail="Impossible de générer une réponse pour le moment.")

    return ReponseRAG(
        question=question,
        reponse=reponse,
        sources=[
            Source(id=c["id"], source=c["source"], score=round(c["score"], 3), texte=c["texte"])
            for c in chunks
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)