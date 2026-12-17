"""
Chunking récursif des documents du dossier data/.
Lancer depuis la racine du projet :  python src/chunking.py
"""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR


def charger_documents(dossier: Path) -> list[dict]:
    """Lit tous les fichiers .txt du dossier."""
    documents = []
    for fichier in sorted(dossier.glob("*.txt")):
        texte = fichier.read_text(encoding="utf-8")
        documents.append({"source": fichier.name, "texte": texte})
    return documents


def fusionner_titres(morceaux: list[str], taille_min: int = 50) -> list[str]:
    """Rattache les morceaux trop courts (titres de section) au morceau suivant."""
    resultat = []
    en_attente = ""
    for morceau in morceaux:
        if len(morceau) < taille_min:
            en_attente += morceau + "\n"
            continue
        resultat.append(en_attente + morceau)
        en_attente = ""
    if en_attente:
        resultat.append(en_attente.strip())
    return resultat


def decouper(documents: list[dict]) -> list[dict]:
    """Découpe chaque document en chunks avec la stratégie récursive."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # paragraphe, ligne, phrase, mot, n'importe où
        keep_separator="end",
    )

    chunks = []
    for doc in documents:
        morceaux = fusionner_titres(splitter.split_text(doc["texte"]))
        for i, morceau in enumerate(morceaux):
            chunks.append({
                "id": f"{doc['source']}_{i}",  # identifiant unique (utile pour la vector DB)
                "source": doc["source"],       # de quel fichier vient le chunk
                "texte": morceau,
            })
    return chunks


if __name__ == "__main__":
    documents = charger_documents(DATA_DIR)
    print(f"{len(documents)} document(s) chargé(s)")

    chunks = decouper(documents)
    print(f"{len(chunks)} chunk(s) créé(s)\n")

    # Afficher les 5 premiers chunks pour vérifier
    for chunk in chunks[:5]:
        print(f"--- {chunk['id']} ({len(chunk['texte'])} caractères) ---")
        print(chunk["texte"])
        print()