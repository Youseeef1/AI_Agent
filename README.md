# Ticket Agent — Agent IA de triage et réponse de tickets support

Extension de l'agent de classification de tickets (LoRA, mars 2026) en un agent
complet : classification → recherche RAG dans la base de connaissance →
réponse automatique ou escalade humaine.

## Architecture

```
Ticket entrant
      │
      ▼
[classify_ticket]  → catégorie + priorité + sentiment
      │
      ▼
[retrieve_kb]      → recherche RAG (ChromaDB) dans les FAQ/procédures
      │
      ▼
   décision
   ├── confiance haute + priorité basse/moyenne → [draft_response] → réponse auto
   └── confiance basse OU priorité haute        → [escalate]       → ticket humain
      │
      ▼
   log SQLite (ticket, décision, réponse, temps de traitement)
```

## Stack

- **LLM (génération)** : API Groq (`llama-3.3-70b-versatile`) — gratuit, sans carte bancaire, pas de contrainte RAM/GPU
- **Embeddings** : local, CPU (léger, ~2 Go)
- **Vector store** : ChromaDB
- **Orchestration** : LangChain (agent + tools)
- **Classification** : embeddings `intfloat/multilingual-e5-large` + LogisticRegression
  (même approche que ta pipeline AI Associates — tu peux réutiliser le modèle entraîné)
- **API** : FastAPI
- **Storage** : SQLite

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# clé API gratuite pour la génération de réponse
# 1. crée un compte sur https://console.groq.com (email ou Google/GitHub, pas de CB)
# 2. génère une clé API
cp .env.example .env
# puis renseigne GROQ_API_KEY dans .env

# 1. construire la base de connaissance (RAG)
python -m src.ingest_kb

# 2. entraîner le classifieur (catégorie + priorité)
python -m src.classify --train

# 3. lancer l'API
uvicorn src.main:app --reload
```

### Note sur le choix LLM local vs API

Les embeddings (`multilingual-e5-large`) tournent en local sur CPU sans souci, quelle que soit ta config.
Pour la génération de réponse, plusieurs options :
- **8 Go de RAM** (config actuelle) : API Groq — gratuite, sans carte bancaire, rapide (matériel LPU dédié). Limité à 30 requêtes/min et ~1000 requêtes/jour sur le modèle `llama-3.3-70b-versatile`, largement suffisant pour une démo.
- **≥16 Go de RAM** : tu peux repasser sur un LLM local via Ollama (`ollama pull llama3.1`, puis remplace `ChatGroq` par `ChatOllama` dans `src/agent.py`) si tu veux zéro dépendance externe.

## Données

Les deux datasets sont téléchargés **automatiquement** au premier lancement via la librairie
Hugging Face `datasets` (pas de fichier à récupérer à la main, pas de compte requis) :

- **Base de connaissance (RAG)** : [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
  (colonnes `instruction` / `response` / `category` / `intent`)
- **Classification** : [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
  (~62k tickets réels EN/DE, colonnes `subject` + `body` → texte du ticket, `queue` → catégorie, `priority` → priorité)

Le premier appel télécharge et met en cache le dataset localement (dossier `~/.cache/huggingface`) ;
les appels suivants sont instantanés. `classify.py` échantillonne 3000 tickets par défaut
(`sample_size` dans `load_ticket_data`) pour un entraînement rapide — augmente cette valeur si tu
veux plus de précision.

## Prochaines étapes (une fois le socle fonctionnel)

- [ ] Dashboard (Streamlit ou HTML/JS comme VoiceBotMA) pour visualiser la queue
- [ ] Métriques : accuracy classification, taux d'escalade, temps de réponse moyen
- [ ] Fine-tuning LoRA du LLM local sur les réponses types (au lieu du prompt engineering)
- [ ] Passage à LangGraph si tu veux plusieurs agents spécialisés (facturation, technique, etc.)
