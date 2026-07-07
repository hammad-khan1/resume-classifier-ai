"""
Text cleaning utilities used before feeding resumes into the ML models.
"""

import re


def clean_text(text: str) -> str:
    """
    Basic cleanup: lowercase, strip URLs/emails/special chars, collapse whitespace.
    Keeps the text readable enough for TF-IDF and sentence embeddings alike.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove emails
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove non-alphanumeric characters (keep basic punctuation for readability)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse multiple spaces/newlines into one
    text = re.sub(r"\s+", " ", text).strip()

    return text


def truncate_text(text: str, max_chars: int = 20000) -> str:
    """Guard against extremely long resumes blowing up processing time."""
    return text[:max_chars] if text else ""
