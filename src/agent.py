"""
Orchestration de l'agent : classification -> RAG -> décision -> réponse ou escalade.

Volontairement un pipeline simple et lisible plutôt qu'un AgentExecutor
LangChain "boîte noire" — plus facile à déboguer et à expliquer en entretien.
Tu pourras migrer vers un vrai agent (tool-calling) ou LangGraph une fois
que ce pipeline fonctionne de bout en bout.
"""
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv

from src import classify, db

load_dotenv()  # lit GROQ_API_KEY depuis .env

PERSIST_DIR = "data/chroma_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"  # génération via API Groq, gratuit

# seuils de décision — à ajuster selon les résultats du classifieur
CONFIDENCE_THRESHOLD = 0.3
HIGH_PRIORITY_LABELS = {"high", "urgent", "critical", "haute", "critique"}

_encoder = None
_category_clf = None
_priority_clf = None
_vectordb = None
_llm = None


def _lazy_init():
    global _encoder, _category_clf, _priority_clf, _vectordb, _llm
    if _encoder is None:
        _encoder, _category_clf, _priority_clf = classify.load_classifiers()
    if _vectordb is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    if _llm is None:
        _llm = ChatGroq(model=LLM_MODEL, temperature=0.2, max_tokens=500)


def retrieve_kb(ticket_text: str, k: int = 3):
    _lazy_init()
    docs = _vectordb.similarity_search(ticket_text, k=k)
    return [d.page_content for d in docs]


def draft_response(ticket_text: str, context_docs: list[str]) -> str:
    _lazy_init()
    context = "\n\n".join(context_docs)
    prompt = f"""Tu es un agent de support client. Réponds au ticket ci-dessous
en te basant UNIQUEMENT sur le contexte fourni. Si le contexte ne contient pas
la réponse, dis que tu transmets la demande à un agent humain. Sois concis et
professionnel.

Contexte (FAQ / procédures internes):
{context}

Ticket client:
{ticket_text}

Réponse:"""
    result = _llm.invoke(prompt)
    return result.content


def process_ticket(ticket_text: str) -> dict:
    _lazy_init()

    # 1. classification
    classification = classify.predict(
        ticket_text, encoder=_encoder,
        category_clf=_category_clf, priority_clf=_priority_clf,
    )

    # 2. décision d'escalade
    low_confidence = classification["category_confidence"] < CONFIDENCE_THRESHOLD
    is_urgent = str(classification["priority"]).lower() in HIGH_PRIORITY_LABELS

    if low_confidence or is_urgent:
        decision = "escalated"
        response = (
            "Ce ticket a été transmis à un agent humain "
            f"(confiance classification: {classification['category_confidence']}, "
            f"priorité: {classification['priority']})."
        )
    else:
        # 3. RAG + réponse automatique
        context_docs = retrieve_kb(ticket_text)
        decision = "auto_reply"
        response = draft_response(ticket_text, context_docs)

    # 4. logging
    db.log_ticket(
        ticket_text=ticket_text,
        category=classification["category"],
        priority=classification["priority"],
        category_confidence=classification["category_confidence"],
        decision=decision,
        response=response,
    )

    return {
        **classification,
        "decision": decision,
        "response": response,
    }
