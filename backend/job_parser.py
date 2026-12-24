"""Structured Job Description (JD) parser.

Extracts job title, required vs preferred skills, experience requirements,
education expectations, key responsibilities, certifications, and domain keywords.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from backend.resume_parser import DEGREE_PATTERNS, DEGREE_RANK
from backend.skill_extractor import extract_skills

REQUIRED_MARKERS = (
    "required", "requirements", "must have", "must-have", "qualifications",
    "minimum qualifications", "basic qualifications", "what you bring",
    "required skills", "core requirements", "who you are",
)

PREFERRED_MARKERS = (
    "preferred", "nice to have", "nice-to-have", "bonus", "plus",
    "preferred qualifications", "desired", "good to have",
)

RESP_MARKERS = (
    "responsibilities", "what you will do", "what you'll do", "key responsibilities",
    "role overview", "duties", "day to day", "about the role",
)


class JobParseError(ValueError):
    """Raised when a job description is empty or invalid."""


def _split_jd_sections(text: str) -> dict[str, str]:
    """Partition job description into required, preferred, responsibilities, and general buckets."""
    buckets: dict[str, list[str]] = {
        "header": [],
        "required": [],
        "preferred": [],
        "responsibilities": [],
    }
    current = "header"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        norm = re.sub(r"[:\-•*#]+", "", line).strip().lower()

        if len(norm) <= 48:
            if any(norm == m or norm.startswith(m + " ") for m in PREFERRED_MARKERS):
                current = "preferred"
                continue
            if any(norm == m or norm.startswith(m + " ") for m in REQUIRED_MARKERS):
                current = "required"
                continue
            if any(norm == m or norm.startswith(m + " ") for m in RESP_MARKERS):
                current = "responsibilities"
                continue

        # Also handle inline markers like "Preferred: AWS, Docker"
        if re.match(r"^(?:preferred|nice\s+to\s+have|bonus)\b\s*[:\-]", line, re.IGNORECASE):
            buckets["preferred"].append(line)
            continue
        if re.match(r"^(?:required|requirements|must\s+have)\b\s*[:\-]", line, re.IGNORECASE):
            buckets["required"].append(line)
            continue

        buckets[current].append(line)

    return {k: "\n".join(v).strip() for k, v in buckets.items() if v}


def _infer_job_title(text: str) -> str:
    """Infer a concise job title from explicit title prefixes or opening line."""
    for raw_line in text.splitlines()[:6]:
        line = raw_line.strip(" •-*")
        if not line:
            continue
        m = re.match(r"^(?:job\s*title|role|position|title)\s*[:\-]\s*(.+)$", line, re.IGNORECASE)
        if m:
            return m.group(1).strip()[:80]
        if len(line.split()) <= 8 and not line.endswith("."):
            return line[:80]
    return "Target Job Role"


def _extract_min_years(text: str) -> float:
    """Parse minimum years of experience requested in the JD."""
    candidates: list[float] = []
    patterns = (
        r"\b(\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:-\s*\d+(?:\.\d+)?)?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+|industry\s+|professional\s+|work\s+|hands-on\s+)?experience\b",
        r"\bminimum\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
        r"\bat\s+least\s+(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
        r"\b(\d+(?:\.\d+)?)\+\s*(?:years?|yrs?)\b",
    )
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            val = float(m.group(1))
            if 0 < val <= 25:
                candidates.append(val)
    return min(candidates) if candidates else 0.0


def _extract_required_degree(text: str) -> dict[str, str]:
    """Identify the minimum degree requirement stated in the JD."""
    # Check lower-bound requirement first (e.g. "Bachelor's or Master's" -> minimum required is Bachelor's)
    found_levels: list[str] = []
    matched_snippet = ""

    for line in text.splitlines():
        for deg_level, pat in DEGREE_PATTERNS:
            if re.search(pat, line, re.IGNORECASE):
                found_levels.append(deg_level)
                if not matched_snippet:
                    matched_snippet = line.strip(" •-*")[:140]

    if not found_levels:
        return {"required_degree_level": "unknown", "degree_requirement_text": ""}

    # When multiple degrees appear in one requirement ("Bachelor's or Master's"),
    # the minimum acceptable degree is the lowest specified level.
    min_level = min(found_levels, key=lambda lvl: DEGREE_RANK[lvl])
    return {
        "required_degree_level": min_level,
        "degree_requirement_text": matched_snippet,
    }


def _extract_top_keywords(text: str, excluded_skills: set[str], limit: int = 12) -> list[str]:
    """Extract high-signal domain keywords not already captured in canonical skills."""
    tokens = re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.\-]{2,}\b", text.lower())
    custom_stop = ENGLISH_STOP_WORDS.union(
        {
            "experience", "years", "year", "work", "working", "team", "teams", "role",
            "skills", "required", "preferred", "strong", "ability", "using", "build",
            "building", "including", "knowledge", "understanding", "plus", "must",
            "good", "great", "excellent", "job", "description", "candidate", "company",
            "responsibilities", "qualifications", "requirements", "minimum", "degree",
            "location", "hybrid", "remote", "onsite", "about", "overview", "seeking",
            "join", "related", "field", "equivalent", "hands-on", "familiarity",
        }
    )
    filtered = [
        tok for tok in tokens
        if tok not in custom_stop and tok not in excluded_skills and not tok.isdigit()
    ]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(limit)]


def parse_job_description(job_text: str, title_override: str | None = None) -> dict[str, Any]:
    """Parse a job description string into structured requirements."""
    text = (job_text or "").strip()
    if not text or len(text.split()) < 3:
        raise JobParseError("Job description is too short or empty. Please paste a valid job description.")

    sections = _split_jd_sections(text)
    full_skills = extract_skills(text)

    req_source = sections.get("required") or ""
    pref_source = sections.get("preferred") or ""

    req_extracted = extract_skills(req_source) if req_source else None
    pref_extracted = extract_skills(pref_source) if pref_source else None

    if req_extracted and req_extracted["technical_skills"]:
        required_tech = req_extracted["technical_skills"]
    else:
        # Exclude purely preferred skills when no explicit required section existed
        pref_set = set(pref_extracted["technical_skills"]) if pref_extracted else set()
        required_tech = [s for s in full_skills["technical_skills"] if s not in pref_set]

    preferred_tech = (
        [s for s in pref_extracted["technical_skills"] if s not in required_tech]
        if pref_extracted
        else []
    )

    # Edge case: if every skill was listed under preferred, ensure required still isn't empty when full_skills has items
    if not required_tech and full_skills["technical_skills"]:
        required_tech = full_skills["technical_skills"]
        preferred_tech = []

    degree_info = _extract_required_degree(text)
    min_years = _extract_min_years(text)

    resp_lines: list[str] = []
    if sections.get("responsibilities"):
        for line in sections["responsibilities"].splitlines():
            clean = line.strip(" •-*")
            if len(clean.split()) >= 4:
                resp_lines.append(clean)

    excluded = {s.lower() for s in full_skills["all_skills"]}
    keywords = _extract_top_keywords(text, excluded_skills=excluded)

    return {
        "title": (title_override or "").strip() or _infer_job_title(text),
        "required_skills": required_tech,
        "preferred_skills": preferred_tech,
        "soft_skills": full_skills["soft_skills"],
        "certifications": full_skills["certifications"],
        "categorized_skills": full_skills["categorized"],
        "all_skills": full_skills["all_skills"],
        "min_years_experience": min_years,
        "required_degree_level": degree_info["required_degree_level"],
        "degree_requirement_text": degree_info["degree_requirement_text"],
        "responsibilities": resp_lines[:10],
        "keywords": keywords,
        "word_count": len(text.split()),
        "raw_text": text,
    }
