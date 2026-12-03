"""
Text preprocessing utilities for the Email Spam Classifier.

Steps performed on each message:
1. Lowercase
2. Remove URLs, email addresses, and numbers (replaced with placeholders,
   since their PRESENCE is a useful spam signal even after removal)
3. Remove punctuation / special characters
4. Remove extra whitespace

Note: NLTK is not used here (kept dependency-free) — sklearn's built-in
English stop word list is used instead during vectorization (see train.py).
"""

import re

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_PATTERN = re.compile(r"\S+@\S+")
NUMBER_PATTERN = re.compile(r"\d+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single raw email/SMS message for feature extraction."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_PATTERN.sub(" urllink ", text)
    text = EMAIL_PATTERN.sub(" emailaddr ", text)
    text = NUMBER_PATTERN.sub(" numbertoken ", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


def clean_series(messages) -> list:
    """Clean an iterable of raw messages."""
    return [clean_text(m) for m in messages]


if __name__ == "__main__":
    sample = "WIN a FREE iPhone now!! Click http://bit.ly/scam123 or email us at prize@fake.com, call 12345"
    print("Raw:  ", sample)
    print("Clean:", clean_text(sample))
