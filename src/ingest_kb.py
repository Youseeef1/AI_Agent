"""
Construit la base de connaissance vectorielle (RAG) à partir du dataset
Bitext Customer Support, téléchargé automatiquement depuis Hugging Face
(pas de fichier à récupérer manuellement).

Usage:
    python -m src.ingest_kb
"""
from datasets import load_dataset

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
HF_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
PERSIST_DIR = "data/chroma_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SAMPLE_SIZE = 2000  # sous-ensemble pour tester rapidement (dataset complet = ~27k lignes)

def load_documents(sample_size: int = DEFAULT_SAMPLE_SIZE) -> list[Document]:
    print(f"Téléchargement de {HF_DATASET} depuis Hugging Face...")
    ds = load_dataset(HF_DATASET, split="train")
    df = ds.to_pandas()
    print(f"{len(df)} lignes récupérées au total.")

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Échantillon limité à {sample_size} lignes pour un test rapide.")

    docs = []
    for _, row in df.iterrows():
        # on indexe la question ET la réponse ensemble : le retriever doit
        # matcher sur la question de l'utilisateur, mais on a besoin de la
        # réponse dans le contexte donné au LLM
        content = f"Question: {row['instruction']}\nRéponse: {row['response']}"
        metadata = {
            "category": row.get("category", "unknown"),
            "intent": row.get("intent", "unknown"),
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def build_vectorstore(sample_size: int = DEFAULT_SAMPLE_SIZE):
    print("Chargement des documents...")
    docs = load_documents(sample_size=sample_size)
    print(f"{len(docs)} documents chargés.")

    print(f"Génération des embeddings avec {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Construction de l'index ChromaDB dans {PERSIST_DIR}...")
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    vectordb.persist()
    print("Base de connaissance prête.")


if __name__ == "__main__":
        build_vectorstore(sample_size=2000)