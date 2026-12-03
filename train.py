"""
Train and compare spam classifiers.

Workflow:
1. Load labeled dataset (label, message)
2. Clean text (preprocess.py)
3. Split into train/test sets (stratified, 80/20)
4. Convert text to TF-IDF feature vectors
5. Train three models: Multinomial Naive Bayes, Logistic Regression, Linear SVM
6. Evaluate each on the held-out test set (accuracy, precision, recall, F1)
7. Save the best-performing model + vectorizer to models/
8. Save a confusion matrix + top spam-keyword plot to outputs/

Run:
    python3 src/train.py
"""

import os
import pickle

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from preprocess import clean_series

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")

    # Handle the classic SMS Spam Collection format (v1/v2 + junk columns)
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})

    df = df.dropna(subset=["label", "message"])
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    return df


def main():
    print(f"Loading dataset from {DATA_PATH} ...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} messages "
          f"({(df['label'] == 'spam').sum()} spam / {(df['label'] == 'ham').sum()} ham)")

    df["clean_message"] = clean_series(df["message"])
    y = (df["label"] == "spam").astype(int)  # 1 = spam, 0 = ham

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_message"], y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    results = {}
    print("\n--- Model comparison ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        results[name] = {"model": model, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "preds": preds}
        print(f"{name:22s} | accuracy={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}  f1={f1:.3f}")

    best_name = max(results, key=lambda n: results[n]["f1"])
    best = results[best_name]
    print(f"\nBest model: {best_name} (F1={best['f1']:.3f})")
    print("\nClassification report for best model:")
    print(classification_report(y_test, best["preds"], target_names=["ham", "spam"]))

    # Save model + vectorizer
    with open(os.path.join(MODELS_DIR, "spam_classifier.pkl"), "wb") as f:
        pickle.dump(best["model"], f)
    with open(os.path.join(MODELS_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(MODELS_DIR, "model_name.txt"), "w") as f:
        f.write(best_name)
    print(f"\nSaved model -> {MODELS_DIR}/spam_classifier.pkl")
    print(f"Saved vectorizer -> {MODELS_DIR}/vectorizer.pkl")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, best["preds"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # Top spam-indicating keywords (via Naive Bayes log-prob ratio, always computable)
    nb = results["Naive Bayes"]["model"]
    feature_names = vectorizer.get_feature_names_out()
    spam_log_prob = nb.feature_log_prob_[1]
    ham_log_prob = nb.feature_log_prob_[0]
    ratio = spam_log_prob - ham_log_prob
    top_idx = ratio.argsort()[-15:][::-1]
    top_words = [feature_names[i] for i in top_idx]
    top_scores = [ratio[i] for i in top_idx]

    plt.figure(figsize=(7, 5))
    sns.barplot(x=top_scores, y=top_words, color="crimson")
    plt.xlabel("Spam log-likelihood ratio")
    plt.title("Top 15 Spam-Indicating Keywords")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "top_spam_keywords.png"), dpi=150)
    plt.close()

    print(f"Saved plots -> {OUTPUTS_DIR}/confusion_matrix.png, {OUTPUTS_DIR}/top_spam_keywords.png")


if __name__ == "__main__":
    main()
