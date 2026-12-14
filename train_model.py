"""Train the depression-detection models from the notebook and save the one the app uses.

Run from the repository root:
    python train_model.py

It trains Multinomial Naive Bayes, Logistic Regression and Random Forest on TF-IDF
features, prints their test scores, saves the Random Forest and the vectorizer to
models/, and writes images/results.png.
"""
import os
import re
import pickle

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "depression_dataset_reddit_cleaned.csv")
MODEL_DIR = os.path.join(ROOT, "models")
IMAGE_DIR = os.path.join(ROOT, "images")


def clean_text(text):
    """Same cleaning as the notebook and the app."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text


def main():
    df = pd.read_csv(DATA_PATH)
    df["clean_text"] = df["clean_text"].apply(clean_text)
    print(f"Loaded {len(df)} posts ({df['is_depression'].sum()} labelled depression)")

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["is_depression"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores[name] = accuracy_score(y_test, pred)
        print(f"\n{name}: accuracy {scores[name]:.4f}")
        print(classification_report(y_test, pred, target_names=["not depression", "depression"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
        pickle.dump(models["Random Forest"], f)
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    print("Saved models/model.pkl and models/vectorizer.pkl")

    # results figure: accuracy comparison + Random Forest confusion matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["#e9c46a", "#2a9d8f", "#264653"]
    bars = ax1.bar(list(scores), [100 * s for s in scores.values()], color=colors)
    for b, s in zip(bars, scores.values()):
        ax1.text(b.get_x() + b.get_width() / 2, 100 * s + 0.6, f"{100 * s:.1f}%", ha="center")
    ax1.set_ylim(80, 100)
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_title("Model comparison")
    ax1.spines[["top", "right"]].set_visible(False)
    ConfusionMatrixDisplay.from_estimator(
        models["Random Forest"], X_test, y_test,
        display_labels=["not depression", "depression"], cmap="BuGn", colorbar=False, ax=ax2,
    )
    ax2.set_title("Random Forest confusion matrix")
    fig.tight_layout()
    os.makedirs(IMAGE_DIR, exist_ok=True)
    fig.savefig(os.path.join(IMAGE_DIR, "results.png"), dpi=150)
    print("Saved images/results.png")


if __name__ == "__main__":
    main()
