"""
Heuristic resume "quality score" (0-100).

This isn't a scientific measure - it's a rough, transparent scoring system
based on common resume-writing best practices:
  - Has contact info (email/phone)
  - Has an education section
  - Mentions measurable experience / years
  - Uses a healthy number of action verbs
  - Lists a reasonable number of recognizable skills
  - Isn't too short or absurdly long
"""

from src.config import ACTION_VERBS
from src.extractors import extract_all


def score_resume(text: str) -> dict:
    details = extract_all(text)
    text_lower = text.lower()
    score = 0
    breakdown = {}

    # Contact info (15 pts)
    contact_score = 0
    if details["email"] != "Not found":
        contact_score += 8
    if details["phone"] != "Not found":
        contact_score += 7
    breakdown["Contact Info"] = contact_score
    score += contact_score

    # Education mentioned (15 pts)
    edu_score = 15 if details["education"] != ["Not clearly detected"] else 0
    breakdown["Education Section"] = edu_score
    score += edu_score

    # Experience mentioned (15 pts)
    exp_score = 15 if details["experience"] != "Not explicitly stated" else 5
    breakdown["Experience Clarity"] = exp_score
    score += exp_score

    # Skills coverage (25 pts) - scaled by number of recognized skills, capped
    num_skills = len(details["skills"])
    skills_score = min(25, num_skills * 2)
    breakdown["Skills Coverage"] = skills_score
    score += skills_score

    # Action verbs (20 pts) - rewards resumes written with strong, active language
    verb_hits = sum(1 for v in ACTION_VERBS if v in text_lower)
    verbs_score = min(20, verb_hits * 2)
    breakdown["Action-Oriented Language"] = verbs_score
    score += verbs_score

    # Length sanity check (10 pts) - too short is thin, way too long is unfocused
    word_count = len(text.split())
    if 200 <= word_count <= 1200:
        length_score = 10
    elif word_count < 200:
        length_score = max(0, int(word_count / 20))
    else:
        length_score = 5
    breakdown["Length & Focus"] = length_score
    score += length_score

    score = min(100, score)

    if score >= 80:
        verdict = "Excellent"
    elif score >= 60:
        verdict = "Good"
    elif score >= 40:
        verdict = "Needs Improvement"
    else:
        verdict = "Weak"

    return {
        "score": score,
        "verdict": verdict,
        "breakdown": breakdown,
        "word_count": word_count,
    }
