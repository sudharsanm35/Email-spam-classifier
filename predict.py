"""
Classify new email/SMS text using the trained model.

Usage:
    python3 src/predict.py "Congratulations! You've won a free prize, click here"
    python3 src/predict.py   (interactive mode, no arguments)
"""

import os
import sys
import pickle

from preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_artifacts():
    with open(os.path.join(MODELS_DIR, "spam_classifier.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def predict(text: str, model, vectorizer) -> tuple:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    label = "SPAM" if pred == 1 else "HAM (legitimate)"

    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(vec)[0][pred]
    elif hasattr(model, "decision_function"):
        confidence = model.decision_function(vec)[0]

    return label, confidence


def main():
    model, vectorizer = load_artifacts()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        label, confidence = predict(text, model, vectorizer)
        print(f"Message : {text}")
        print(f"Result  : {label}")
        if confidence is not None:
            print(f"Score   : {confidence:.3f}")
    else:
        print("Interactive mode — type a message and press Enter (Ctrl+C to quit)\n")
        while True:
            try:
                text = input("Email/SMS text > ")
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
            if not text.strip():
                continue
            label, confidence = predict(text, model, vectorizer)
            print(f"  -> {label}" + (f" (score={confidence:.3f})" if confidence is not None else ""))


if __name__ == "__main__":
    main()
