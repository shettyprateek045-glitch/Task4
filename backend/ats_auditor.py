"""ATS Parseability, Recruiter Impact, Context Verification & Visual Forensics Auditor.

Brings the strengths of commercial ATS platforms (Jobscan parseability checks,
Resume Worded bullet impact/action-verb scoring, SkillSyncer keyword-in-context)
while eliminating their disadvantages (black-box scores, keyword stuffing gaming,
and blindness to white-mark prompt injections).
"""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import pymupdf
from PIL import Image, ImageDraw

STRONG_ACTION_VERBS = {
    "architected", "automated", "built", "configured", "created", "decreased",
    "delivered", "deployed", "designed", "developed", "drove", "engineered",
    "enhanced", "established", "evaluated", "executed", "implemented",
    "improved", "increased", "integrated", "launched", "led", "migrated",
    "optimized", "orchestrated", "pioneered", "reduced", "refactored",
    "resolved", "scaled", "shipped", "spearheaded", "streamlined", "trained",
}

WEAK_PASSIVE_PHRASES = (
    "worked on", "responsible for", "assisted with", "helped with",
    "duties included", "involved in", "participated in", "tasked with",
)

BUZZWORD_CLICHES = (
    "hardworking", "team player", "go-getter", "self-starter",
    "synergy", "think outside the box", "results-driven", "fast learner",
)

METRIC_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\$\s*\d+(?:[.,]\d+)?[kKmMbB]?|\b\d+(?:,\d{3})+\b|\b\d+(?:\.\d+)?\s*(?:ms|s|sec|x|k|m|hrs?|hours?|days?|users?|requests?)\b)",
    re.IGNORECASE,
)


def check_is_resume_document(
    raw_text: str,
    sections: dict[str, str],
    skills: list[str],
    education: list[dict[str, str]],
    contact: dict[str, str],
) -> dict[str, Any]:
    """Verify whether the uploaded document is actually a resume vs unrelated text."""
    text_lower = (raw_text or "").lower()
    words = text_lower.split()
    signals = 0
    reasons: list[str] = []

    if len(sections) >= 2:
        signals += 2
    if contact.get("email") or contact.get("phone") or contact.get("linkedin") or contact.get("github"):
        signals += 2
    if len(skills) >= 2:
        signals += 2
    if education or any(k in text_lower for k in ("b.tech", "bachelor", "master", "university", "cgpa", "gpa", "degree")):
        signals += 1
    if any(k in text_lower for k in ("experience", "intern", "projects", "skills", "education", "summary")):
        signals += 1

    if len(words) < 25:
        reasons.append(f"Document is unusually short ({len(words)} words) for a standard resume.")
    if signals < 3:
        reasons.append("Missing standard resume structure (contact details, skills, experience, or education sections).")

    is_valid = len(words) >= 20 and signals >= 3
    return {
        "is_valid_resume": is_valid,
        "confidence_signals": signals,
        "notes": reasons,
    }


def detect_pdf_layout_complexity(file_bytes: bytes) -> dict[str, Any]:
    """Inspect PDF geometry for multi-column layouts or embedded images that trip legacy ATS parsers."""
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception:
        return {"multi_column_detected": False, "image_count": 0}

    multi_col = False
    image_count = 0
    for page in doc:
        image_count += len(page.get_images(full=False))
        width = max(page.rect.width, 1.0)
        blocks = page.get_text("blocks")
        left_blocks = 0
        right_blocks = 0
        for b in blocks:
            x0, _y0, x1, _y1, txt = b[0], b[1], b[2], b[3], b[4]
            if not str(txt).strip():
                continue
            block_w = x1 - x0
            if block_w < width * 0.45:
                if x1 < width * 0.52:
                    left_blocks += 1
                elif x0 > width * 0.45:
                    right_blocks += 1
        if left_blocks >= 3 and right_blocks >= 3:
            multi_col = True

    return {
        "multi_column_detected": multi_col,
        "image_count": image_count,
    }


def render_pdf_white_mark_overlay(file_bytes: bytes, hidden_items: list[dict[str, Any]]) -> str:
    """Render page 1 of a PDF with red dashed highlights around hidden white-mark bounding boxes.

    Returns a base64-encoded PNG data URI so recruiters can visually inspect exactly where
    invisible white-on-white text is hidden on the page.
    """
    if not file_bytes or not hidden_items:
        return ""
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        if len(doc) == 0:
            return ""
        page = doc[0]
        scale = min(1.4, 920.0 / max(page.rect.width, page.rect.height, 1.0))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        draw = ImageDraw.Draw(img, "RGBA")

        for item in hidden_items:
            if item.get("page", 1) != 1:
                continue
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [v * scale for v in bbox]
            # Expand slightly so tiny text boxes are clearly visible
            pad = 4
            rx0, ry0 = max(2, x0 - pad), max(2, y0 - pad)
            rx1, ry1 = min(pix.width - 2, x1 + pad), min(pix.height - 2, y1 + pad)
            if rx1 <= rx0:
                rx1 = min(pix.width - 2, rx0 + 180)
            if ry1 <= ry0:
                ry1 = min(pix.height - 2, ry0 + 18)

            # Semi-transparent crimson highlight + bold outline + tag
            draw.rectangle([rx0, ry0, rx1, ry1], fill=(220, 38, 38, 55), outline=(220, 38, 38, 255), width=3)
            label_y = max(2, ry0 - 16)
            draw.rectangle([rx0, label_y, min(pix.width - 2, rx0 + 215), label_y + 15], fill=(220, 38, 38, 240))
            draw.text((rx0 + 4, label_y + 2), "HIDDEN WHITE-MARK DETECTED", fill=(255, 255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


def audit_ats_readiness(resume_profile: dict[str, Any], layout_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute Jobscan-style ATS parseability + Resume-Worded bullet impact & context audit."""
    raw_text = resume_profile.get("raw_text", "")
    sections = resume_profile.get("sections", {})
    contact = resume_profile.get("contact", {})
    tech_skills = resume_profile.get("technical_skills", [])
    highlights = resume_profile.get("experience_highlights", [])
    word_count = int(resume_profile.get("word_count", 0))
    page_count = int(resume_profile.get("page_count", 1))
    ocr_used = bool(resume_profile.get("ocr_used", False))
    layout = layout_info or {}

    checks: list[dict[str, str]] = []
    score = 100

    # 1. Resume validity gate
    resume_gate = check_is_resume_document(
        raw_text,
        sections,
        resume_profile.get("all_skills", []),
        resume_profile.get("education", []),
        contact,
    )
    if not resume_gate["is_valid_resume"]:
        score -= 35
        checks.append(
            {
                "name": "Document Type Check",
                "status": "fail",
                "detail": "Document lacks standard resume sections/signals — may not be a valid resume.",
            }
        )
    else:
        checks.append(
            {
                "name": "Document Type Check",
                "status": "pass",
                "detail": "Recognized valid resume layout with core sections.",
            }
        )

    # 2. Extractability / Scanned PDF risk
    if ocr_used:
        score -= 15
        checks.append(
            {
                "name": "Digital Text Layer",
                "status": "warn",
                "detail": "Scanned/image-only document required OCR; legacy ATS parsers without OCR may read 0 words.",
            }
        )
    else:
        checks.append(
            {
                "name": "Digital Text Layer",
                "status": "pass",
                "detail": "Clean selectable text layer verified for ATS parsing.",
            }
        )

    # 3. Multi-column layout warning
    if layout.get("multi_column_detected"):
        score -= 8
        checks.append(
            {
                "name": "Single-Column ATS Layout",
                "status": "warn",
                "detail": "Multi-column text layout detected; older Taleo/Workday parsers can scramble column order.",
            }
        )
    else:
        checks.append(
            {
                "name": "Single-Column ATS Layout",
                "status": "pass",
                "detail": "Linear reading order detected; safe for standard ATS parsers.",
            }
        )

    # 4. Contact completeness
    missing_contact = [
        k for k in ("email", "phone") if not contact.get(k)
    ]
    if missing_contact:
        score -= 8
        checks.append(
            {
                "name": "Contact Reachability",
                "status": "warn",
                "detail": f"Missing or unparsed contact field(s): {', '.join(missing_contact)}.",
            }
        )
    else:
        checks.append(
            {
                "name": "Contact Reachability",
                "status": "pass",
                "detail": "Email and phone extracted cleanly outside unreachable headers.",
            }
        )

    # 5. Standard section headers
    present_core = [s for s in ("skills", "experience", "education") if s in sections]
    if len(present_core) < 2:
        score -= 10
        checks.append(
            {
                "name": "Standard Section Headings",
                "status": "warn",
                "detail": f"Detected only {len(present_core)}/3 core headings (Skills, Experience, Education).",
            }
        )
    else:
        checks.append(
            {
                "name": "Standard Section Headings",
                "status": "pass",
                "detail": f"Standard ATS headings detected: {', '.join(s.title() for s in present_core)}.",
            }
        )

    # 6. Length & conciseness
    if word_count < 120:
        score -= 12
        checks.append(
            {
                "name": "Resume Depth & Length",
                "status": "warn",
                "detail": f"Very brief ({word_count} words); most competitive resumes span 300–850 words.",
            }
        )
    elif word_count > 1400 or page_count > 3:
        score -= 6
        checks.append(
            {
                "name": "Resume Depth & Length",
                "status": "warn",
                "detail": f"Long resume ({word_count} words, {page_count} pages); consider tightening to 1–2 pages.",
            }
        )
    else:
        checks.append(
            {
                "name": "Resume Depth & Length",
                "status": "pass",
                "detail": f"Healthy length ({word_count} words, {page_count} page(s)).",
            }
        )

    # 7. Bullet Impact, Action Verbs & Context Verification (Resume Worded + Anti-Stuffing advantage)
    metric_bullets = sum(1 for b in highlights if METRIC_RE.search(b))
    strong_verb_bullets = sum(
        1 for b in highlights if b.split() and b.split()[0].lower().strip(",.:") in STRONG_ACTION_VERBS
    )
    weak_bullets = [
        b for b in highlights if any(wp in b.lower() for wp in WEAK_PASSIVE_PHRASES)
    ]

    total_bullets = max(len(highlights), 1)
    quantified_pct = round((metric_bullets / total_bullets) * 100, 1) if highlights else 0.0
    action_verb_pct = round((strong_verb_bullets / total_bullets) * 100, 1) if highlights else 0.0

    if highlights and quantified_pct < 25:
        score -= 8
        checks.append(
            {
                "name": "Quantified Impact Metrics",
                "status": "warn",
                "detail": f"Only {metric_bullets}/{len(highlights)} bullets ({quantified_pct}%) include numbers/%, $, or latency metrics.",
            }
        )
    elif highlights:
        checks.append(
            {
                "name": "Quantified Impact Metrics",
                "status": "pass",
                "detail": f"{metric_bullets}/{len(highlights)} bullets ({quantified_pct}%) contain measurable metrics.",
            }
        )

    # Skills-in-context verification (skills mentioned inside Experience/Projects vs only Skills list)
    context_text = "\n".join(
        [
            sections.get("experience", ""),
            sections.get("projects", ""),
            sections.get("summary", ""),
        ]
    ).lower()
    skills_in_context = 0
    if tech_skills and context_text.strip():
        for sk in tech_skills:
            if sk.lower() in context_text:
                skills_in_context += 1
        context_pct = round((skills_in_context / len(tech_skills)) * 100, 1)
    else:
        context_pct = 0.0

    cliches_found = [b for b in BUZZWORD_CLICHES if re.search(rf"\b{re.escape(b)}\b", raw_text, re.I)]

    return {
        "ats_readiness_score": max(0, min(100, score)),
        "is_valid_resume": resume_gate["is_valid_resume"],
        "resume_gate_notes": resume_gate["notes"],
        "checks": checks,
        "impact_metrics": {
            "total_bullets": len(highlights),
            "quantified_bullets": metric_bullets,
            "quantified_pct": quantified_pct,
            "strong_action_verbs_pct": action_verb_pct,
            "weak_passive_bullets_count": len(weak_bullets),
            "skills_in_context_count": skills_in_context,
            "total_technical_skills": len(tech_skills),
            "skills_in_context_pct": context_pct,
            "cliches_found": cliches_found,
        },
        "layout": layout,
    }
