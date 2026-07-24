"""
Classifieur de tickets : catégorie + priorité.

Données téléchargées automatiquement depuis Hugging Face
(Tobi-Bueck/customer-support-tickets, ~62k tickets réels) — pas de fichier
à récupérer manuellement.

Même approche que la pipeline de classification d'appels AI Associates :
embeddings `multilingual-e5-large` (1024-dim) + tête LogisticRegression.
Si tu as déjà un modèle entraîné là-bas, tu peux le réutiliser directement
au lieu de ré-entraîner ici.

Usage:
    python -m src.classify --train      # entraîne et sauvegarde les modèles
    python -m src.classify --predict "mon serveur ne répond plus"
"""
import argparse
import joblib
import pandas as pd
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

HF_DATASET = "Tobi-Bueck/customer-support-tickets"
MODEL_DIR = Path("data/models")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_MAPPING = {
    "Billing and Payments": "facturation",
    "Customer Service": "compte",
    "General Inquiry": "compte",
    "Human Resources": "rh",
    "IT Support": "technique",
    "Product Support": "technique",
    "Returns and Exchanges": "livraison",
    "Sales and Pre-Sales": "commercial",
    "Service Outages and Maintenance": "technique",
    "Technical Support": "technique",
}
def load_ticket_data(sample_size: int = 15000) -> pd.DataFrame:
    """Télécharge et prépare les tickets. sample_size limite le volume pour
    un entraînement rapide en démo (le dataset complet fait ~62k lignes)."""
    print(f"Téléchargement de {HF_DATASET} depuis Hugging Face...")
    ds = load_dataset(HF_DATASET, data_files="aa_dataset-tickets-multi-lang-5-2-50-version.csv", split="train")
    df = ds.to_pandas()

    df = df.dropna(subset=["body", "queue", "priority"])
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    # subject + body -> texte du ticket ; queue (département) -> catégorie
    df["ticket_text"] = (df["subject"].fillna("") + " " + df["body"]).str.strip()
    df = df.rename(columns={"queue": "category"})
    df["category"] = df["category"].map(CATEGORY_MAPPING).fillna("autre")
    return df[["ticket_text", "category", "priority"]]


def _embed(texts: list[str], encoder: SentenceTransformer):
    return encoder.encode(texts, show_progress_bar=True, normalize_embeddings=True)


def train():
    df = load_ticket_data()
    print(f"{len(df)} tickets chargés.")

    print(f"Chargement de l'encodeur {EMBEDDING_MODEL}...")
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    X = _embed(df["ticket_text"].tolist(), encoder)

    results = {}
    for target in ["category", "priority"]:
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(X_train, y_train)

        print(f"\n--- Rapport pour '{target}' ---")
        print(classification_report(y_test, clf.predict(X_test)))

        joblib.dump(clf, MODEL_DIR / f"{target}_clf.joblib")
        results[target] = clf

    print(f"\nModèles sauvegardés dans {MODEL_DIR}/")
    return results


def load_classifiers():
    category_clf = joblib.load(MODEL_DIR / "category_clf.joblib")
    priority_clf = joblib.load(MODEL_DIR / "priority_clf.joblib")
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    return encoder, category_clf, priority_clf


def predict(text: str, encoder=None, category_clf=None, priority_clf=None):
    if encoder is None:
        encoder, category_clf, priority_clf = load_classifiers()

    embedding = _embed([text], encoder)

    category = category_clf.predict(embedding)[0]
    category_confidence = category_clf.predict_proba(embedding).max()

    priority = priority_clf.predict(embedding)[0]

    return {
        "category": category,
        "category_confidence": round(float(category_confidence), 3),
        "priority": priority,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", type=str)
    args = parser.parse_args()

    if args.train:
        train()
    elif args.predict:
        print(predict(args.predict))
    else:
        parser.print_help()
