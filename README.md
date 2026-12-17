<div align="center">

<img src="docs/banner.svg" alt="Modular RAG" width="100%">

<br>

### Un assistant qui répond aux questions à partir de tes documents, avec le modèle d'IA de ton choix

Les documents sont **découpés**, **vectorisés** et rangés dans une **base vectorielle**.
À chaque question, le système retrouve les passages les plus pertinents et les donne à un **LLM**,
qui rédige une réponse **sans rien inventer**, avec ses **sources**.
Le projet est **indépendant du fournisseur d'IA** : Gemini est intégré par défaut, et Claude, GPT,
Mistral ou un modèle local peuvent le remplacer **depuis le fichier `.env`**, sans modifier le pipeline.

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20REST-06B6D4?style=for-the-badge&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validation-EC4899?style=for-the-badge&logo=pydantic&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Tests-10B981?style=for-the-badge&logo=pytest&logoColor=white)

![ChromaDB](https://img.shields.io/badge/ChromaDB-Base%20vectorielle-F97316?style=for-the-badge&logo=databricks&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-Embeddings-FACC15?style=for-the-badge&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-Text%20Splitters-14B8A6?style=for-the-badge&logo=langchain&logoColor=white)

![Gemini](https://img.shields.io/badge/Google%20Gemini-LLM%20par%20d%C3%A9faut-8B5CF6?style=for-the-badge&logo=googlegemini&logoColor=white)
![Agnostic](https://img.shields.io/badge/LLM-Interchangeable-6366F1?style=for-the-badge&logo=openaigym&logoColor=white)
![Pattern](https://img.shields.io/badge/Design%20Pattern-Strategy%20%2B%20Factory-A855F7?style=for-the-badge&logo=databricks&logoColor=white)

<br>

[**✨ Fonctionnalités**](#-fonctionnalités) ·
[**🧠 Fonctionnement**](#-comment-ça-marche) ·
[**🤖 Modèles**](#-modèles) ·
[**🏗️ Architecture**](#%EF%B8%8F-architecture) ·
[**🚀 Installation**](#-installation) ·
[**💡 Utilisation**](#-utilisation) ·
[**🧪 Tests**](#-tests) ·
[**🔌 Ajouter un modèle**](#-ajouter-un-modèle) ·
[**🔒 Sécurité**](#-sécurité)

</div>

<img src="docs/divider.svg" width="100%" alt="">

## ✨ Fonctionnalités

<table>
<tr>
<td width="50%" valign="top">

### 📚 Indexation des documents

- ✂️ **Chunking récursif** : découpe par paragraphes, lignes puis phrases, sans couper une idée en deux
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
- 🎚️ **Seuil de pertinence** (`SCORE_MIN`) : le LLM n'est pas appelé si aucun passage n'est assez proche
- 📎 **Sources** renvoyées avec leur score de similarité

</td>
</tr>
<tr>
<td colspan="2" valign="top">

### 🔌 Pour les développeurs

| | Fonctionnalité | Détail |
|:-:|---|---|
| 🔁 | **Modèles interchangeables** | LLM et embedding choisis dans le `.env` (`LLM_PROVIDER`, `EMBEDDING_MODEL`…) |
| 🧩 | **Architecture modulaire** | Un fichier par étape : chunking, embedding, base vectorielle, recherche, prompt, génération |
| 🔗 | **Pipeline unique** | `pipeline.py` est partagé par la console et l'API : une seule logique à maintenir |
| 🛡️ | **Garde-fou sur la base** | La base retient son modèle d'embedding ; un changement sans réindexation est bloqué avec un message clair |
| ⚡ | **Chargement unique** | Modèles et base chargés une seule fois au démarrage, pas à chaque question |
| ✍️ | **Prompts séparés du code** | Tous les textes envoyés au LLM sont dans `prompts.py` |
| 🧪 | **Tests sans réseau** | Le pipeline est testé avec de faux modèles, sans clé API |

</td>
</tr>
</table>

<img src="docs/divider.svg" width="100%" alt="">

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

    classDef doc fill:#0E7490,stroke:#22D3EE,color:#fff
    classDef emb fill:#4338CA,stroke:#818CF8,color:#fff
    classDef db fill:#C2410C,stroke:#FB923C,color:#fff
    classDef llm fill:#7E22CE,stroke:#C084FC,color:#fff
    classDef io fill:#BE185D,stroke:#F472B6,color:#fff
    class D,C doc
    class E1,E2,R emb
    class DB db
    class PR,L llm
    class Q,A io
    style P1 fill:#ECFEFF,stroke:#06B6D4
    style P2 fill:#F5F3FF,stroke:#8B5CF6
```

| Lettre | Étape | Ce qui se passe |
|:-:|---|---|
| 🟦 **R** | *Retrieval* | La question est vectorisée **avec le même modèle** que les chunks, puis ChromaDB renvoie les `k` chunks les plus proches |
| 🟪 **A** | *Augmentation* | Les chunks trouvés et la question sont assemblés dans un prompt structuré (`CONTEXTE` / `QUESTION`) |
| 🟥 **G** | *Generation* | Le LLM répond en s'appuyant **uniquement** sur le contexte fourni |

<details>
<summary><b>🔬 Exemple réel de recherche</b></summary>

<br>

Question : **« Est-ce que je peux retourner des écouteurs ? »** (sur le guide client de test, non inclus dans le dépôt)

| Rang | Score | Chunk | Contenu |
|:-:|:-:|---|---|
| 🥇 | **0.456** | `guide_technova.txt_7` | Retours et remboursements… *les écouteurs intra-auriculaires ne peuvent pas être retournés* |
| 🥈 | 0.209 | `guide_technova.txt_8` | Pour faire un retour, le client remplit le formulaire… |
| 🥉 | 0.202 | `guide_technova.txt_3` | Une commande peut être modifiée ou annulée… |

Le bon passage arrive premier, avec une large avance sur les suivants.

</details>

<img src="docs/divider.svg" width="100%" alt="">

## 🤖 Modèles

Le projet est **indépendant du fournisseur d'IA** (*provider-agnostic*). La version actuelle utilise
**Google Gemini** pour la génération et **Sentence Transformers** pour les embeddings, mais ces choix ne sont
pas figés dans le code : chaque modèle est encapsulé dans une classe dédiée et sélectionné via le `.env`.

| Rôle | Modèle actuel | Alternatives compatibles |
|---|---|---|
| 🧠 **LLM** (génération) | ![Gemini](https://img.shields.io/badge/Google%20Gemini-8B5CF6?logo=googlegemini&logoColor=white) `gemini-3.5-flash` | OpenAI GPT · Anthropic Claude · Mistral · Llama via Ollama |
| 🧮 **Embedding** (recherche) | ![Hugging Face](https://img.shields.io/badge/Sentence%20Transformers-FACC15?logo=huggingface&logoColor=black) `paraphrase-multilingual-MiniLM-L12-v2` | `multilingual-e5` · `bge-m3` · Gemini Embedding · OpenAI Embeddings |

| Fournisseur | Exemples de modèles | `LLM_PROVIDER` | Statut |
|---|---|---|:-:|
| ![Gemini](https://img.shields.io/badge/-Google%20Gemini-8B5CF6?logo=googlegemini&logoColor=white) | Gemini Flash, Gemini Pro | `gemini` | ![Intégré](https://img.shields.io/badge/intégré-10B981) |
| ![Claude](https://img.shields.io/badge/-Anthropic%20Claude-D97757?logo=anthropic&logoColor=white) | Claude Opus, Claude Sonnet | `anthropic` | ![Prévu](https://img.shields.io/badge/prévu-64748B) |
| ![OpenAI](https://img.shields.io/badge/-OpenAI%20GPT-412991?logo=openai&logoColor=white) | Modèles GPT | `openai` | ![Prévu](https://img.shields.io/badge/prévu-64748B) |
| ![Mistral](https://img.shields.io/badge/-Mistral%20AI-FA520F?logo=mistralai&logoColor=white) | Mistral Large, Mistral Small | `mistral` | ![Prévu](https://img.shields.io/badge/prévu-64748B) |
| ![Ollama](https://img.shields.io/badge/-Ollama%20(local)-000000?logo=ollama&logoColor=white) | Llama, Qwen, Gemma | `ollama` | ![Prévu](https://img.shields.io/badge/prévu-64748B) |

> [!TIP]
> Changer de **LLM** est immédiat. Changer de **modèle d'embedding** impose de relancer `ingest.py`,
> car les vecteurs de deux modèles différents ne sont pas comparables.

<img src="docs/divider.svg" width="100%" alt="">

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
        RET[retrieve.py] --> PIP[pipeline.py]
        PRM[prompts.py] --> GEN[generation.py]
        GEN --> PIP
        PIP --> MAIN[main.py<br/>console]
        PIP --> API[api.py<br/>FastAPI]
    end

    EMB --> ING
    EMB --> RET
    VDB --> ING
    VDB --> RET
    LLM --> GEN

    classDef conf fill:#334155,stroke:#94A3B8,color:#fff
    classDef model fill:#4338CA,stroke:#818CF8,color:#fff
    classDef data fill:#0E7490,stroke:#22D3EE,color:#fff
    classDef core fill:#7E22CE,stroke:#C084FC,color:#fff
    classDef entry fill:#BE185D,stroke:#F472B6,color:#fff
    class ENV,CFG conf
    class EMB,LLM model
    class VDB,CH,ING,RET data
    class PRM,GEN,PIP core
    class MAIN,API entry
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
    class AnthropicLLM {
        <<extension>>
    }
    class OpenAILLM {
        <<extension>>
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
    LLM <|-- AnthropicLLM
    LLM <|-- OpenAILLM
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

<img src="docs/divider.svg" width="100%" alt="">

## 🚀 Installation

### Prérequis

| Outil | Version | Lien |
|---|---|---|
| ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) | 3.10 ou plus | [python.org](https://www.python.org/downloads/) |
| ![Gemini](https://img.shields.io/badge/-Clé%20Gemini-8B5CF6?logo=googlegemini&logoColor=white) | gratuite | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |

### 1️⃣ Cloner le dépôt

```bash
git clone https://github.com/BrahimGarram/modular-rag-api.git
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

> [!NOTE]
> Le premier lancement télécharge le modèle d'embedding depuis Hugging Face (quelques centaines de Mo), puis il reste en cache.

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

CHUNK_SIZE=500
CHUNK_OVERLAP=50

TOP_K=3
SCORE_MIN=0.0
```

| Variable | Rôle |
|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Taille max d'un chunk et chevauchement (en caractères) |
| `TOP_K` | Nombre de chunks mis dans le prompt |
| `SCORE_MIN` | Score minimal d'un chunk (0 = désactivé) ; sans chunk pertinent, le LLM n'est pas appelé |

> [!WARNING]
> Si tu changes `EMBEDDING_MODEL`, `CHUNK_SIZE` ou `CHUNK_OVERLAP`, relance l'indexation (`python src/ingest.py`).

### 4️⃣ Indexer les documents

Le dossier `data/` est vide dans le dépôt : **tes documents restent sur ta machine** et ne sont jamais envoyés sur GitHub
(seul `data/.gitkeep` est versionné). Place tes fichiers `.txt` (encodés en UTF-8) dans `data/`, puis :

```bash
python src/ingest.py
```

```
data/
├── .gitkeep
├── guide_client.txt      # tes documents
├── faq.txt
└── conditions_vente.txt
```

> [!NOTE]
> Les exemples de ce README (`guide_technova.txt`) viennent d'un guide client d'une entreprise fictive,
> utilisé pendant le développement et non inclus dans le dépôt.

<img src="docs/divider.svg" width="100%" alt="">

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
|---|:-:|---|
| `/ask` | ![POST](https://img.shields.io/badge/POST-10B981) | Pose une question → réponse + sources |
| `/health` | ![GET](https://img.shields.io/badge/GET-06B6D4) | État de l'API et nombre de chunks indexés |
| `/docs` | ![GET](https://img.shields.io/badge/GET-06B6D4) | Documentation Swagger générée automatiquement |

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

| Code | Cas |
|:-:|---|
| ![200](https://img.shields.io/badge/200-10B981) | Réponse générée |
| ![400](https://img.shields.io/badge/400-F59E0B) | Question composée uniquement d'espaces |
| ![422](https://img.shields.io/badge/422-F97316) | Question absente, vide, trop longue (> 1000 caractères) ou `k` hors de 1–10 |
| ![502](https://img.shields.io/badge/502-EF4444) | Le LLM n'a pas pu répondre (le détail est écrit dans les logs du serveur) |

</details>

### 🔍 Outils

```bash
python src/retrieve.py   # teste la recherche sur quelques questions
python src/voir_db.py    # affiche le contenu de la base vectorielle
python src/chunking.py   # affiche les chunks produits
```

<img src="docs/divider.svg" width="100%" alt="">

## 🧪 Tests

```bash
python -m pytest
```

Les tests utilisent de **faux modèles** (embedding, base, LLM) : ils tournent en une seconde, sans réseau ni clé API.
Ils vérifient le découpage, la construction du prompt et le pipeline complet, y compris le cas où aucun passage n'est pertinent.

<img src="docs/divider.svg" width="100%" alt="">

## 🔌 Ajouter un modèle

Exemple : remplacer Gemini par **Claude** (Anthropic).

**1.** Dans `src/llm.py`, créer une classe qui respecte l'interface `LLM` :

```python
class AnthropicLLM(LLM):
    def __init__(self, model_name: str):
        self.model_name = model_name
        # créer ici le client du SDK Anthropic (clé ANTHROPIC_API_KEY dans le .env)

    def generer(self, prompt: str, system: str) -> str:
        ...  # appel à l'API, retourne le texte de la réponse
```

**2.** La déclarer dans la factory :

```python
def creer_llm() -> LLM:
    if LLM_PROVIDER == "gemini":
        return GeminiLLM(LLM_MODEL, LLM_TEMPERATURE)
    if LLM_PROVIDER == "anthropic":
        return AnthropicLLM(LLM_MODEL)
```

**3.** Modifier le `.env` :

```ini
LLM_PROVIDER=anthropic
LLM_MODEL=<nom du modèle>
ANTHROPIC_API_KEY=ta_cle_ici
```

Aucun autre fichier n'est modifié. Le principe est le même pour un nouveau modèle d'embedding dans `src/embedder.py`.

<img src="docs/divider.svg" width="100%" alt="">

## 📁 Structure du projet

```
modular-rag-api/
├── data/                    # tes documents .txt (non versionnés)
│   └── .gitkeep
├── docs/
│   ├── banner.svg
│   └── divider.svg
├── src/
│   ├── config.py            # lit le .env : modèles, chemins, chunking, TOP_K, SCORE_MIN
│   ├── chunking.py          # chargement et découpage récursif des documents
│   ├── embedder.py          # classes d'embedding + creer_embedder()
│   ├── llm.py               # classes de LLM + creer_llm()
│   ├── vectordb.py          # accès à ChromaDB (création, ouverture, sauvegarde)
│   ├── ingest.py            # phase 1 : chunking → embedding → ChromaDB
│   ├── retrieve.py          # recherche des chunks les plus proches
│   ├── prompts.py           # textes des prompts (instructions + template)
│   ├── generation.py        # construction du prompt + appel au LLM
│   ├── pipeline.py          # phase 2 : question → recherche → réponse
│   ├── main.py              # interface console
│   ├── api.py               # API FastAPI
│   └── voir_db.py           # inspection de la base
├── tests/
│   ├── conftest.py
│   └── test_rag.py
├── chroma_db/               # base vectorielle (générée, non versionnée)
├── .env.example             # modèle de configuration
├── .gitignore
├── requirements.txt
└── README.md
```

<img src="docs/divider.svg" width="100%" alt="">

## 🗺️ Pistes d'amélioration

- [x] 🧪 **Tests automatisés** du chunking, du prompt et du pipeline
- [x] 🎚️ **Seuil de pertinence** configurable (`SCORE_MIN`)
- [ ] 🔀 **Recherche hybride** : combiner BM25 (mots exacts) et embeddings (sens) avec une fusion RRF
- [ ] ♻️ **Indexation incrémentale** : ne réindexer que les documents modifiés (empreinte du fichier)
- [ ] 📄 **Support des PDF** avec `pypdf`
- [ ] 🎯 **Reranker** pour reclasser finement les meilleurs chunks
- [ ] 🤖 **Nouveaux fournisseurs de LLM** : Claude (Anthropic), GPT (OpenAI), Mistral
- [ ] 🦙 **Fournisseur Ollama** pour un LLM 100 % local
- [ ] 📊 **Jeu de questions d'évaluation** pour mesurer la qualité des réponses

<img src="docs/divider.svg" width="100%" alt="">

## 🔒 Sécurité

| | Mesure | Détail |
|:-:|---|---|
| 🗝️ | **Aucune clé dans le code** | Elles sont lues dans `.env`, ignoré par git (`.env.example` sert de modèle) |
| 🚫 | **Réponses ancrées dans les documents** | Le prompt interdit d'inventer et impose « je ne sais pas » hors contexte |
| 🧾 | **Validation des entrées** | Pydantic : question obligatoire (1000 caractères max), `k` entre 1 et 10 |
| 🙈 | **Erreurs internes masquées** | Le client reçoit un message générique, le détail reste dans les logs |
| 🛡️ | **Cohérence de la base** | Refus d'utiliser une base créée avec un autre modèle d'embedding |

> [!CAUTION]
> Avec l'offre gratuite de Gemini, les données envoyées peuvent être utilisées par Google : n'indexe pas de documents confidentiels.

<img src="docs/divider.svg" width="100%" alt="">

<div align="center">

Réalisé par **[Brahim Garram](https://github.com/BrahimGarram)**

<sub>Projet RAG · TechNova est une entreprise fictive de vente en ligne</sub>

</div>
