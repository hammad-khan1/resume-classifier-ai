"""
Regex/keyword-based extractors for resume details.
These are heuristic, not perfect - but cover the common cases well
enough for a portfolio-grade resume classifier.
"""

import re
from src.config import SKILL_KEYWORDS


def extract_email(text: str) -> str:
    match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else "Not found"


def extract_phone(text: str) -> str:
    # Matches common phone formats: (123) 456-7890, 123-456-7890, +92 300 1234567, etc.
    match = re.search(r"(\+?\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}", text)
    return match.group(0).strip() if match else "Not found"


def extract_skills(text: str) -> list:
    """
    Matches skill keywords with word boundaries so short skills like
    "r" or "c" don't match as substrings inside unrelated words
    (e.g. "r" inside "Bachelor").
    """
    text_lower = text.lower()
    found = []
    for skill in SKILL_KEYWORDS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(set(found))


def extract_education(text: str) -> list:
    """Looks for common degree keywords and the surrounding line for context."""
    degree_keywords = [
        "bachelor", "master", "phd", "b.sc", "bsc", "m.sc", "msc", "mba",
        "b.tech", "btech", "m.tech", "mtech", "associate degree",
        "high school diploma", "ged", "doctorate", "b.a.", "b.e.", "diploma",
    ]
    lines = text.split("\n")
    found = []
    for line in lines:
        line_lower = line.lower()
        for kw in degree_keywords:
            if kw in line_lower:
                found.append(line.strip())
                break
    return found[:10] if found else ["Not clearly detected"]


def extract_experience_years(text: str) -> str:
    """Look for explicit 'X years of experience' style mentions."""
    match = re.search(r"(\d{1,2})\+?\s*(?:years|yrs)\s*(?:of)?\s*experience", text.lower())
    if match:
        return f"{match.group(1)}+ years"
    return "Not explicitly stated"


def highlight_keywords(text: str, keywords: list, max_len: int = 3000) -> str:
    """
    Wraps matched keywords in **bold** markdown for display in the UI.
    Truncates very long resumes for display purposes.
    """
    display_text = text[:max_len]
    for kw in sorted(set(keywords), key=len, reverse=True):
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        display_text = pattern.sub(lambda m: f"**{m.group(0)}**", display_text)
    return display_text


def extract_all(text: str) -> dict:
    """Convenience function that runs every extractor at once."""
    return {
        "email": extract_email(text),
        "phone": extract_phone(text),
        "skills": extract_skills(text),
        "education": extract_education(text),
        "experience": extract_experience_years(text),
    }
