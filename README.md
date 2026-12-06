<div align="center">

<img src="docs/banner.svg" alt="Modular RAG" width="100%">

<br>

### Un assistant qui répond aux questions à partir de tes documents, avec le modèle d'IA de ton choix

Les documents sont **découpés**, **vectorisés** et rangés dans une **base vectorielle**.
À chaque question, le système retrouve les passages les plus pertinents et les donne à un **LLM**,
qui rédige une réponse **sans rien inventer**, avec ses **sources**.
Le LLM et le modèle d'embedding se changent **depuis le fichier `.env`**, sans toucher au code.

<br>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20REST-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E92063?style=for-the-badge&logo=pydantic&logoColor=white)

![ChromaDB](https://img.shields.io/badge/ChromaDB-Base%20vectorielle-FF6446?style=for-the-badge&logo=databricks&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-Text%20Splitters-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)

![Gemini](https://img.shields.io/badge/Google%20Gemini-LLM%20par%20d%C3%A9faut-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Pattern](https://img.shields.io/badge/Design%20Pattern-Strategy%20%2B%20Factory-F7B93E?style=for-the-badge&logo=databricks&logoColor=black)
![Langue](https://img.shields.io/badge/Documents-Fran%C3%A7ais-EE1D52?style=for-the-badge&logo=googletranslate&logoColor=white)

<br>

[Fonctionnalités](#-fonctionnalités) •
[Fonctionnement](#-comment-ça-marche) •
[Architecture](#%EF%B8%8F-architecture) •
[Installation](#-installation) •
[Utilisation](#-utilisation) •
[Ajouter un modèle](#-ajouter-un-modèle) •
[Sécurité](#-sécurité)

</div>

---

## ✨ Fonctionnalités

<table>
<tr>
<td width="50%" valign="top">

### 📚 Indexation des documents

- ✂️ **Chunking récursif** : découpe par paragraphes puis par phrases, sans couper une idée en deux
- 🏷️ **Titres conservés** avec leur texte (pas de chunk « orphelin »)
- 🧮 **Embeddings multilingues** (384 dimensions) avec `sentence-transformers`
- ✅ **Contrôle de longueur** : alerte si un chunk dépasse la limite de tokens du modèle
- 🗄️ **Stockage persistant** dans ChromaDB : textes, vecteurs et métadonnées

</td>
<td width="50%" valign="top">

### 💬 Questions et réponses

- 🔎 **Recherche sémantique** : comprend « envoi rapide » même si le document dit « livraison express »
- 🧠 **Réponse générée par un LLM** à partir des passages trouvés uniquement
- 🚫 **Pas d'hallucination** : « je ne sais pas » si la réponse n'est pas dans les documents
- 📎 **Sources** renvoyées avec leur score de similarité
- 🌐 **API REST** avec documentation interactive (`/docs`)

</td>
</tr>
<tr>
<td colspan="2" valign="top">

### 🔌 Pour les développeurs

| | Fonctionnalité | Détail |
|:-:|---|---|
| 🔁 | **Modèles interchangeables** | LLM et embedding choisis dans le `.env` (`LLM_PROVIDER`, `EMBEDDING_MODEL`…) |
| 🧩 | **Architecture modulaire** | Un fichier par étape : chunking, embedding, base vectorielle, recherche, prompt, génération |
| 🛡️ | **Garde-fou sur la base** | La base retient son modèle d'embedding ; un changement sans réindexation est bloqué avec un message clair |
| ⚡ | **Chargement unique** | Modèles et base chargés une seule fois au démarrage, pas à chaque question |
| ✍️ | **Prompts séparés du code** | Tous les textes envoyés au LLM sont dans `prompts.py` |
| 🖥️ | **Deux interfaces** | Une console interactive (`main.py`) et une API (`api.py`) |

</td>
</tr>
</table>

---

## 🧠 Comment ça marche

Le RAG (*Retrieval-Augmented Generation*) se déroule en **deux phases** :

```mermaid
flowchart LR
    subgraph P1["📥 Phase 1 · Indexation (une fois)"]
        direction LR
        D[📄 Documents<br/>data/] --> C[✂️ Chunking<br/>récursif]
        C --> E1[🧮 Embedding<br/>des chunks]
        E1 --> DB[(🗄️ ChromaDB)]
    end
    subgraph P2["💬 Phase 2 · Question (à chaque fois)"]
        direction LR
        Q([❓ Question]) --> E2[🧮 Embedding<br/>de la question]
        E2 --> R[🔎 Recherche<br/>similarité cosinus]
        R --> PR[✍️ Prompt<br/>contexte + question]
        PR --> L[🤖 LLM]
        L --> A([✅ Réponse<br/>+ sources])
    end
    DB -. top-k chunks .-> R
```

| Lettre | Étape | Ce qui se passe |
|:-:|---|---|
| **R** | *Retrieval* | La question est vectorisée **avec le même modèle** que les chunks, puis ChromaDB renvoie les `k` chunks les plus proches |
| **A** | *Augmentation* | Les chunks trouvés et la question sont assemblés dans un prompt structuré (`CONTEXTE` / `QUESTION`) |
| **G** | *Generation* | Le LLM répond en s'appuyant **uniquement** sur le contexte fourni |

<details>
<summary><b>🔬 Exemple réel de recherche</b></summary>

<br>

Question : **« Est-ce que je peux retourner des écouteurs ? »**

| Rang | Score | Chunk | Contenu |
|:-:|:-:|---|---|
| 🥇 | **0.456** | `guide_technova.txt_7` | Retours et remboursements… *les écouteurs intra-auriculaires ne peuvent pas être retournés* |
| 🥈 | 0.209 | `guide_technova.txt_8` | Pour faire un retour, le client remplit le formulaire… |
| 🥉 | 0.202 | `guide_technova.txt_3` | Une commande peut être modifiée ou annulée… |

Le bon passage arrive premier, avec une large avance sur les suivants.

</details>

---

## 🏗️ Architecture

```mermaid
flowchart TB
    ENV[⚙️ .env] --> CFG[config.py]
    CFG --> EMB[embedder.py<br/>creer_embedder]
    CFG --> LLM[llm.py<br/>creer_llm]
    CFG --> VDB[vectordb.py]

    subgraph IDX["📥 Indexation"]
        CH[chunking.py] --> ING[ingest.py]
    end
    subgraph QA["💬 Questions"]
        RET[retrieve.py] --> GEN[generation.py]
        PRM[prompts.py] --> GEN
        GEN --> MAIN[main.py<br/>console]
        GEN --> API[api.py<br/>FastAPI]
    end

    EMB --> ING
    EMB --> RET
    VDB --> ING
    VDB --> RET
    LLM --> GEN
```

<details>
<summary><b>🧩 Les design patterns Strategy + Factory (modèles interchangeables)</b></summary>

<br>

Le reste du code ne sait **jamais** quel modèle est utilisé : il appelle seulement `llm.generer()` ou
`embedder.encoder()`. Les fonctions `creer_llm()` et `creer_embedder()` lisent le `.env` et renvoient le bon objet.

```mermaid
classDiagram
    class LLM {
        <<abstract>>
        +model_name: str
        +generer(prompt, system) str
    }
    class GeminiLLM {
        +generer(prompt, system) str
    }
    class OllamaLLM {
        <<à venir>>
    }
    class Embedder {
        <<abstract>>
        +model_name: str
        +limite_tokens: int
        +encoder(textes) list
        +compter_tokens(texte) int
    }
    class SentenceTransformerEmbedder {
        +encoder(textes) list
        +compter_tokens(texte) int
    }

    LLM <|-- GeminiLLM
    LLM <|-- OllamaLLM
    Embedder <|-- SentenceTransformerEmbedder
```

- **Strategy** : chaque fournisseur est une classe avec la même interface.
- **Factory** : `creer_llm()` / `creer_embedder()` choisissent la classe selon la configuration.
- Les bibliothèques d'un fournisseur ne sont importées **que s'il est utilisé**.

</details>

<details>
<summary><b>🗄️ Ce que contient la base vectorielle</b></summary>

<br>

| Champ ChromaDB | Exemple | Rôle |
|---|---|---|
| `ids` | `guide_technova.txt_5` | Identifiant unique du chunk |
| `embeddings` | `[-0.15, -0.05, …]` (384 nombres) | **Trouver** le chunk |
| `documents` | `Livraison\nLa livraison standard…` | Le texte **donné au LLM** |
| `metadatas` | `{"source": "guide_technova.txt"}` | **Citer** ou **filtrer** |

La collection enregistre aussi le **modèle d'embedding** utilisé et la mesure de distance (`cosine`).

</details>

---

## 🚀 Installation

### Prérequis

| Outil | Version | Lien |
|---|---|---|
| ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) | 3.10 ou plus | [python.org](https://www.python.org/downloads/) |
| ![Gemini](https://img.shields.io/badge/-Clé%20Gemini-8E75B2?logo=googlegemini&logoColor=white) | gratuite | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |

### 1️⃣ Cloner le dépôt

```bash
git clone https://github.com/<ton-utilisateur>/modular-rag-api.git
cd modular-rag-api
```

### 2️⃣ Créer l'environnement virtuel

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> 💡 Le premier lancement télécharge le modèle d'embedding depuis Hugging Face (quelques centaines de Mo), puis il reste en cache.

### 3️⃣ Configurer le `.env`

Copie le modèle puis remplis-le. Ce fichier **n'est jamais envoyé sur GitHub** :

```bash
cp .env.example .env
```

```ini
GEMINI_API_KEY=ta_cle_ici

LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash
LLM_TEMPERATURE=0.2

EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2

TOP_K=3
```

> ⚠️ Si tu changes `EMBEDDING_MODEL`, relance l'indexation (`python src/ingest.py`) : les anciens vecteurs ne sont plus comparables.

### 4️⃣ Indexer les documents

Place tes fichiers `.txt` dans `data/`, puis :

```bash
python src/ingest.py
```

---

## 💡 Utilisation

### 🖥️ En console

```bash
python src/main.py
```

```text
RAG prêt : 13 chunks | embedding : paraphrase-multilingual-MiniLM-L12-v2 | LLM : gemini-3.5-flash
Tape 'q' pour quitter.

Ta question : Combien coûte l'envoi rapide ?

Réponse : La livraison express coûte 15 dinars. Elle est disponible dans le Grand Tunis et à Sousse,
pour les commandes passées avant 13h.
Sources  : guide_technova.txt_12 (0.54), guide_technova.txt_5 (0.53), guide_technova.txt_6 (0.50)
```

### 🌐 Avec l'API

```bash
uvicorn api:app --app-dir src --reload
```

Documentation interactive : **http://127.0.0.1:8000/docs**

| Route | Méthode | Rôle |
|---|---|---|
| `/ask` | `POST` | Pose une question → réponse + sources |
| `/health` | `GET` | État de l'API et nombre de chunks indexés |
| `/docs` | `GET` | Documentation Swagger générée automatiquement |

<details>
<summary><b>📨 Exemple de requête et de réponse</b></summary>

<br>

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Est-ce que je peux retourner des écouteurs ?", "k": 3}'
```

```json
{
  "question": "Est-ce que je peux retourner des écouteurs ?",
  "reponse": "Non, les écouteurs intra-auriculaires font partie des produits qui ne peuvent pas être retournés.",
  "sources": [
    {
      "id": "guide_technova.txt_7",
      "source": "guide_technova.txt",
      "score": 0.456,
      "texte": "Retours et remboursements\nLe client dispose de 14 jours..."
    }
  ]
}
```

- `k` est facultatif (par défaut : `TOP_K` du `.env`, entre 1 et 10).
- Une question vide est refusée (`422`) ; une erreur du LLM renvoie `502`.

</details>

### 🔍 Outils

```bash
python src/retrieve.py   # teste la recherche sur quelques questions
python src/voir_db.py    # affiche le contenu de la base vectorielle
python src/chunking.py   # affiche les chunks produits
```

---

## 🔌 Ajouter un modèle

Exemple : utiliser **Ollama** (un LLM local) au lieu de Gemini.

**1.** Dans `src/llm.py`, créer la classe :

```python
class OllamaLLM(LLM):
    def __init__(self, model_name: str):
        self.model_name = model_name

    def generer(self, prompt: str, system: str) -> str:
        ...  # appel à Ollama
```

**2.** L'ajouter à la factory :

```python
def creer_llm() -> LLM:
    if LLM_PROVIDER == "gemini":
        return GeminiLLM(LLM_MODEL, LLM_TEMPERATURE)
    if LLM_PROVIDER == "ollama":
        return OllamaLLM(LLM_MODEL)
```

**3.** Changer le `.env` :

```ini
LLM_PROVIDER=ollama
LLM_MODEL=llama3
```

Aucun autre fichier n'est modifié. Le principe est le même pour un nouveau modèle d'embedding dans `src/embedder.py`.

---

## 📁 Structure du projet

```
modular-rag-api/
├── data/
│   └── guide_technova.txt   # document d'exemple (entreprise fictive)
├── docs/
│   └── banner.svg
├── src/
│   ├── config.py            # lit le .env : modèles, chemins, TOP_K
│   ├── chunking.py          # chargement et découpage récursif des documents
│   ├── embedder.py          # classes d'embedding + creer_embedder()
│   ├── llm.py               # classes de LLM + creer_llm()
│   ├── vectordb.py          # accès à ChromaDB (création, ouverture, sauvegarde)
│   ├── ingest.py            # phase 1 : chunking → embedding → ChromaDB
│   ├── retrieve.py          # recherche des chunks les plus proches
│   ├── prompts.py           # textes des prompts (instructions + template)
│   ├── generation.py        # construction du prompt + appel au LLM
│   ├── main.py              # interface console
│   ├── api.py               # API FastAPI
│   └── voir_db.py           # inspection de la base
├── chroma_db/               # base vectorielle (générée, non versionnée)
├── .env.example             # modèle de configuration
├── requirements.txt
└── README.md
```

---

## 🗺️ Pistes d'amélioration

- [ ] 🔀 **Recherche hybride** : combiner BM25 (mots exacts) et embeddings (sens) avec une fusion RRF
- [ ] ♻️ **Indexation incrémentale** : ne réindexer que les documents modifiés (empreinte du fichier)
- [ ] 📄 **Support des PDF** avec `pypdf`
- [ ] 🎯 **Reranker** pour reclasser finement les meilleurs chunks
- [ ] 🦙 **Fournisseur Ollama** pour un LLM 100 % local
- [ ] 🧪 **Tests automatisés** et jeu de questions d'évaluation

---

## 🔒 Sécurité

- 🗝️ **Aucune clé dans le code** : elles sont lues dans `.env`, ignoré par git (`.env.example` sert de modèle).
- 🚫 **Réponses ancrées dans les documents** : le prompt interdit d'inventer et impose « je ne sais pas » hors contexte.
- 🧾 **Validation des entrées** de l'API avec Pydantic (question obligatoire, `k` entre 1 et 10).
- 🛡️ **Cohérence de la base** : refus d'utiliser une base créée avec un autre modèle d'embedding.
- ⚠️ Avec l'offre gratuite de Gemini, les données envoyées peuvent être utilisées par Google : n'indexe pas de documents confidentiels.

---

<div align="center">

Réalisé par **[Ton Nom](https://github.com/<ton-utilisateur>)**

<sub>Projet RAG · TechNova est une entreprise fictive créée pour la démonstration</sub>

</div>
