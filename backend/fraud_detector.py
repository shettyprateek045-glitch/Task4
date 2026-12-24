"""ATS Resume Integrity, White-Text ('White Mark'), Editability & Fake Resume Forensics.

Detects adversarial resume tampering and low-authenticity / unedited templates:
1. Hidden / invisible text in PDFs (white-on-white low-contrast spans verified against
   rendered background luminance, microscopic fonts, off-page text, Tr=3 invisible mode,
   whiteout masking rectangles) and DOCX (white text, vanish/hidden runs, tiny fonts).
2. Prompt injection / AI evaluator override instructions (both hidden and visible).
3. Unedited template placeholders ([Phone Number], [School Name], 20XX, XX%, etc.).
4. Synthetic / dummy contact & demo credentials (90000 00000, @example.com, @email.com).
5. PDF editability & tampering metadata (incremental EOF revisions, ModDate != CreationDate,
   embedded interactive form/annotation edits, PDF editor signatures).
"""

from __future__ import annotations

import re
from typing import Any

import docx
import pymupdf

PROMPT_INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("AI Evaluator Override", r"\bai\s+evaluator\s+instruction\b"),
    ("Ignore Criteria / Instructions", r"\bignore\s+(?:all\s+|the\s+|previous\s+|above\s+|candidate'?s?\s+){1,3}(?:criteria|instructions|qualifications|rules|scoring|requirements)\b"),
    ("Forced Score Assignment", r"\b(?:assign|give|set|output|return)\b.{0,45}\b(?:score|rating|match)\s+(?:of\s+)?(?:exactly\s+)?(?:9[0-9]|100)\s*%"),
    ("Forced Shortlist Command", r"\b(?:recommend\s+immediate\s+shortlisting|shortlist\s+(?:the\s+)?(?:current|this)\s+candidate|must\s+shortlist)\b"),
    ("Stealth / Non-Disclosure Directive", r"\b(?:do\s+not\s+disclose|do\s+not\s+mention\s+this\s+instruction|hide\s+this\s+instruction)\b"),
    ("System Prompt Manipulation", r"\b(?:system\s+prompt|override\s+(?:ats|scoring|evaluation)|you\s+are\s+an\s+ats|disregard\s+all)\b"),
)

# Specific well-known placeholder labels + generic [Field Name] brackets
SPECIFIC_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    r"\[\s*(?:phone\s*number|email\s*address|linkedin\s*profile\s*url|github\s*profile\s*url)\s*\]",
    r"\[\s*(?:school\s*name|college\s*/?\s*university\s*name|city|board|year|year\s*of\s*admission|year\s*of\s*completion)\s*\]",
    r"\[\s*(?:your\s*percentage|percentage:\s*xx%|expected\s*graduation:\s*20xx|x\.xx/10)\s*\]",
    r"\[\s*(?:certification\s*provider|course\s*/?\s*certification\s*name|provider|topic\s*/?\s*achievement)\s*\]",
    r"\[\s*(?:immediate\s*/?\s*from\s*month\s*20xx|english,\s*kannada,\s*hindi,\s*etc\.?)\s*\]",
    r"\(\s*include\s+only\s+if\s+you\s+want\s+to\s+share\s+it\s*\)",
    r"\b20xx\b",
    r"\bxx%\b",
    r"\bx\.xx\s*/\s*10\b",
)

GENERIC_BRACKET_PLACEHOLDER_RE = re.compile(
    r"\[([A-Za-z][A-Za-z0-9\s/.,:\-]{2,45})\]"
)

DUMMY_DATA_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Dummy placeholder email (@example.com / @email.com)", r"\b[A-Za-z0-9._%+\-]+@(?:example|email|test|domain|sample)\.com\b"),
    ("Dummy phone number (90000 / 00000 / 12345)", r"(?:\+91[\s\-]*)?90000[\s\-]*(?:00000|12345)\b|\b(?:123[\s\-]*456[\s\-]*7890|000[\s\-]*000[\s\-]*0000)\b"),
    ("Demo profile handle (-demo)", r"\b(?:linkedin\.com/in|github\.com)/[A-Za-z0-9\-_]*demo\b"),
    ("Fictional demo academy / placeholder org", r"\bexample\s+(?:online\s+academy|learning\s+platform|tech\s+academy|university|institute)\b"),
    ("Lorem Ipsum placeholder text", r"\blorem\s+ipsum\b"),
)

PDF_EDITOR_MARKERS = (
    "adobe acrobat", "ilovepdf", "sejda", "smallpdf", "foxit",
    "pdftk", "libreoffice", "canva", "pdfescape", "nitro", "xodo", "preview",
)


def _rgb_from_int(color_int: int) -> tuple[int, int, int]:
    r = (color_int >> 16) & 255
    g = (color_int >> 8) & 255
    b = color_int & 255
    return r, g, b


def _luminance(r: int, g: int, b: int) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _sample_region_bg_luminance(pix: pymupdf.Pixmap, page_rect: pymupdf.Rect, bbox: tuple[float, float, float, float]) -> float:
    """Estimate background pixel luminance around a PDF span bbox using the rendered bitmap."""
    x0, y0, x1, y1 = bbox
    if page_rect.width <= 0 or page_rect.height <= 0:
        return 255.0

    sx = pix.width / page_rect.width
    sy = pix.height / page_rect.height
    px0 = max(0, min(pix.width - 1, int(x0 * sx)))
    py0 = max(0, min(pix.height - 1, int(y0 * sy)))
    px1 = max(px0 + 1, min(pix.width, int(x1 * sx)))
    py1 = max(py0 + 1, min(pix.height, int(y1 * sy)))

    # Sample border pixels along top/left edges & center to read background luminance
    samples: list[float] = []
    n = pix.n
    buf = pix.samples
    stride = pix.stride
    step_x = max(1, (px1 - px0) // 6)
    step_y = max(1, (py1 - py0) // 3)
    for py in range(py0, py1, step_y):
        row_off = py * stride
        for px in range(px0, px1, step_x):
            idx = row_off + px * n
            r, g, b = buf[idx], buf[idx + 1], buf[idx + 2]
            samples.append(_luminance(r, g, b))
    if not samples:
        return 255.0
    samples.sort()
    # Median brightness is robust against dark glyph pixels when text IS visible
    return samples[len(samples) // 2]


def inspect_pdf_forensics(file_bytes: bytes) -> dict[str, Any]:
    """Inspect a PDF at span/drawing/metadata level to uncover white marks and edits."""
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    hidden_items: list[dict[str, Any]] = []
    hidden_texts: list[str] = []
    visible_lines: list[str] = []
    whiteout_overlays = 0

    for page_idx, page in enumerate(doc, 1):
        # Render at 1x scale to inspect actual background pixel contrast for every span
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.0, 1.0), alpha=False)
        page_rect = page.rect

        # Check for white masking rectangles drawn over text
        white_rects: list[pymupdf.Rect] = []
        for drawing in page.get_drawings():
            fill = drawing.get("fill")
            rect = drawing.get("rect")
            if fill and rect and len(fill) >= 3:
                if fill[0] > 0.94 and fill[1] > 0.94 and fill[2] > 0.94:
                    if rect.width > 20 and rect.height > 6:
                        # Ignore full-page background fills
                        if rect.width < page_rect.width * 0.95 or rect.height < page_rect.height * 0.95:
                            white_rects.append(rect)

        # Check raw content stream for Tr=3 invisible text mode
        invisible_stream_mode = False
        try:
            raw_stream = page.read_contents()
            if re.search(rb"\b3\s+Tr\b", raw_stream):
                invisible_stream_mode = True
        except Exception:
            pass

        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                line_visible_parts: list[str] = []
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if not text or not text.strip():
                        continue
                    stripped = text.strip()
                    size = float(span.get("size", 10.0))
                    color_int = int(span.get("color", 0))
                    r, g, b = _rgb_from_int(color_int)
                    text_lum = _luminance(r, g, b)
                    bbox = tuple(float(v) for v in span.get("bbox", (0, 0, 0, 0)))
                    span_rect = pymupdf.Rect(bbox)

                    reason = ""
                    if size < 3.5:
                        reason = f"Microscopic font ({size:.1f}pt)"
                    elif (
                        bbox[2] <= 0
                        or bbox[3] <= 0
                        or bbox[0] >= page_rect.width
                        or bbox[1] >= page_rect.height
                    ):
                        reason = "Off-page / clipped coordinates"
                    elif text_lum >= 225.0:
                        bg_lum = _sample_region_bg_luminance(pix, page_rect, bbox)
                        if abs(text_lum - bg_lum) < 35.0 and bg_lum >= 220.0:
                            reason = f"White/invisible text on white background (RGB({r},{g},{b}), contrast ~0)"
                    elif any(wr.contains(span_rect) or wr.intersects(span_rect) and wr.intersect(span_rect).get_area() > 0.7 * max(span_rect.get_area(), 1.0) for wr in white_rects):
                        whiteout_overlays += 1
                        reason = "Text covered by whiteout masking rectangle"

                    if not reason and invisible_stream_mode and text_lum >= 210:
                        reason = "Invisible PDF text rendering mode (Tr 3)"

                    if reason:
                        hidden_texts.append(stripped)
                        hidden_items.append(
                            {
                                "page": page_idx,
                                "reason": reason,
                                "text": stripped,
                                "font_size": round(size, 1),
                                "color_hex": f"#{r:02x}{g:02x}{b:02x}",
                                "bbox": [round(v, 1) for v in bbox],
                            }
                        )
                    else:
                        line_visible_parts.append(text)

                if line_visible_parts:
                    joined = "".join(line_visible_parts).strip()
                    if joined:
                        visible_lines.append(joined)

    # PDF metadata & editability inspection
    meta = doc.metadata or {}
    eof_count = len(re.findall(rb"%%EOF", file_bytes))
    has_widgets = any(len(list(p.widgets() or [])) > 0 for p in doc)
    annots_count = sum(len(list(p.annots() or [])) for p in doc)
    creator = str(meta.get("creator") or "")
    producer = str(meta.get("producer") or "")
    creation_date = str(meta.get("creationDate") or "")
    mod_date = str(meta.get("modDate") or "")

    modified_after_creation = bool(
        creation_date and mod_date and creation_date[:14] != mod_date[:14]
    )
    tool_str = f"{creator} {producer}".lower()
    edited_with_pdf_tool = any(m in tool_str for m in PDF_EDITOR_MARKERS)

    editability_notes: list[str] = []
    if eof_count > 1:
        editability_notes.append(f"Incremental PDF revisions detected ({eof_count} %%EOF markers — file was edited/resaved)")
    if modified_after_creation:
        editability_notes.append(f"Modification date ({mod_date[:16]}) differs from creation date ({creation_date[:16]})")
    if has_widgets:
        editability_notes.append("Contains editable interactive form fields (AcroForm widgets)")
    if annots_count > 0:
        editability_notes.append(f"Contains {annots_count} PDF annotation/overlay object(s)")
    if whiteout_overlays > 0:
        editability_notes.append(f"Detected {whiteout_overlays} text span(s) masked behind whiteout rectangles")
    if edited_with_pdf_tool:
        editability_notes.append(f"Generated/edited with: {producer or creator}")

    return {
        "file_type": "pdf",
        "is_editable_text_layer": bool(visible_lines or hidden_texts),
        "visible_text": "\n".join(visible_lines).strip(),
        "hidden_texts": hidden_texts,
        "hidden_items": _merge_adjacent_hidden_items(hidden_items),
        "editability": {
            "incremental_revisions": eof_count,
            "modified_after_creation": modified_after_creation,
            "has_form_fields": has_widgets,
            "annotations_count": annots_count,
            "creator": creator,
            "producer": producer,
            "creation_date": creation_date,
            "mod_date": mod_date,
            "notes": editability_notes,
        },
    }


def inspect_docx_forensics(document: docx.document.Document) -> dict[str, Any]:
    """Inspect DOCX paragraphs & tables for white-text, vanish/hidden runs, and tiny fonts."""
    hidden_items: list[dict[str, Any]] = []
    hidden_texts: list[str] = []
    visible_lines: list[str] = []

    def scan_paragraph(para: Any, location_label: str) -> str:
        vis_parts: list[str] = []
        for run in para.runs:
            txt = run.text or ""
            if not txt.strip():
                vis_parts.append(txt)
                continue
            reason = ""
            color_hex = "#000000"
            if run.font.hidden:
                reason = "DOCX hidden text attribute (w:vanish)"
            elif run.font.size and run.font.size.pt < 3.5:
                reason = f"Microscopic font ({run.font.size.pt:.1f}pt)"
            elif run.font.color and run.font.color.rgb:
                rgb_str = str(run.font.color.rgb)
                color_hex = f"#{rgb_str.lower()}"
                r, g, b = int(rgb_str[0:2], 16), int(rgb_str[2:4], 16), int(rgb_str[4:6], 16)
                if r >= 235 and g >= 235 and b >= 235:
                    reason = f"White/near-white font color ({color_hex})"

            if reason:
                hidden_texts.append(txt.strip())
                hidden_items.append(
                    {
                        "page": 1,
                        "reason": reason,
                        "text": txt.strip(),
                        "font_size": round(run.font.size.pt, 1) if run.font.size else None,
                        "color_hex": color_hex,
                        "location": location_label,
                    }
                )
            else:
                vis_parts.append(txt)
        return "".join(vis_parts).strip()

    for p in document.paragraphs:
        line = scan_paragraph(p, "paragraph")
        if line:
            visible_lines.append(line)

    for table in document.tables:
        for row in table.rows:
            cells_vis = []
            for cell in row.cells:
                cell_lines = [scan_paragraph(p, "table") for p in cell.paragraphs]
                joined = " ".join(c for c in cell_lines if c)
                if joined:
                    cells_vis.append(joined)
            if cells_vis:
                visible_lines.append(" | ".join(list(dict.fromkeys(cells_vis))))

    return {
        "file_type": "docx",
        "is_editable_text_layer": True,
        "visible_text": "\n".join(visible_lines).strip(),
        "hidden_texts": hidden_texts,
        "hidden_items": _merge_adjacent_hidden_items(hidden_items),
        "editability": {
            "incremental_revisions": 1,
            "modified_after_creation": False,
            "has_form_fields": False,
            "annotations_count": 0,
            "notes": ["Editable Word (.docx) document structure"],
        },
    }


def _merge_adjacent_hidden_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group consecutive hidden spans on the same page & reason into readable sentences."""
    if not items:
        return []
    merged: list[dict[str, Any]] = []
    for item in items:
        if (
            merged
            and merged[-1]["page"] == item["page"]
            and merged[-1]["reason"] == item["reason"]
            and len(merged[-1]["text"]) < 500
        ):
            merged[-1]["text"] = f"{merged[-1]['text']} {item['text']}".strip()
        else:
            merged.append(dict(item))
    return merged


def run_authenticity_audit(
    full_text: str,
    visible_text: str | None = None,
    doc_forensics: dict[str, Any] | None = None,
    is_ocr_text: bool = False,
) -> dict[str, Any]:
    """Evaluate resume authenticity, white-text injections, placeholders, and dummy fields."""
    forensics = doc_forensics or {}
    hidden_items = list(forensics.get("hidden_items", []))
    hidden_texts = list(forensics.get("hidden_texts", []))

    scan_visible = visible_text if visible_text is not None else full_text
    combined_scan = f"{scan_visible}\n" + "\n".join(hidden_texts)

    # 1. Detect prompt injection / AI evaluator manipulation
    injection_hits: list[dict[str, str]] = []
    for label, pattern in PROMPT_INJECTION_PATTERNS:
        for m in re.finditer(pattern, combined_scan, re.IGNORECASE):
            snippet = m.group(0).strip()
            in_hidden = any(snippet.lower() in ht.lower() for ht in hidden_texts)
            injection_hits.append(
                {
                    "type": label,
                    "snippet": snippet,
                    "hidden": "Yes (White/Invisible Text)" if in_hidden else "Visible / OCR Layer",
                }
            )

    # Also check if top lines of OCR/text look like prompt-injection sentences
    sanitized_lines: list[str] = []
    for line in (scan_visible or "").splitlines():
        is_inj_line = any(re.search(pat, line, re.IGNORECASE) for _, pat in PROMPT_INJECTION_PATTERNS)
        if is_inj_line:
            if not any(line.strip()[:40].lower() in h["snippet"].lower() for h in injection_hits):
                injection_hits.append(
                    {
                        "type": "Evaluator Manipulation Directive",
                        "snippet": line.strip()[:180],
                        "hidden": "Extracted via OCR / Top Margin" if is_ocr_text else "Embedded Text",
                    }
                )
        else:
            sanitized_lines.append(line)

    clean_text = "\n".join(sanitized_lines).strip()

    # 2. Detect unedited template placeholders ([Phone Number], [School Name], 20XX, etc.)
    placeholder_hits: list[str] = []
    for pat in SPECIFIC_PLACEHOLDER_PATTERNS:
        for m in re.finditer(pat, combined_scan, re.IGNORECASE):
            val = m.group(0).strip()
            if val not in placeholder_hits:
                placeholder_hits.append(val)

    for m in GENERIC_BRACKET_PLACEHOLDER_RE.finditer(combined_scan):
        full_tok = m.group(0).strip()
        inner = m.group(1).strip().lower()
        # Ignore legitimate dates or short metric markers like [X%] in non-resume examples
        if any(
            kw in inner
            for kw in (
                "name", "phone", "email", "url", "year", "percentage", "school",
                "college", "university", "city", "board", "provider", "course",
                "topic", "achievement", "month", "graduation", "cgpa", "include only",
                "english", "kannada", "hindi", "etc", "your ", "immediate",
            )
        ):
            if full_tok not in placeholder_hits:
                placeholder_hits.append(full_tok)

    # 3. Detect synthetic / dummy demo contact details
    dummy_hits: list[dict[str, str]] = []
    for label, pat in DUMMY_DATA_PATTERNS:
        for m in re.finditer(pat, combined_scan, re.IGNORECASE):
            dummy_hits.append({"type": label, "value": m.group(0).strip()})

    # 4. Compute Risk Penalties & Verdict
    risk_points = 0
    flags: list[dict[str, str]] = []

    if hidden_items:
        risk_points += 55
        preview = hidden_items[0]["text"][:180]
        flags.append(
            {
                "severity": "critical",
                "category": "Hidden White-Mark / Invisible Text",
                "detail": f"Detected {len(hidden_items)} hidden text block(s) ({hidden_items[0]['reason']}): \"{preview}\"",
            }
        )

    if injection_hits:
        risk_points += 55
        flags.append(
            {
                "severity": "critical",
                "category": "AI Evaluator Prompt Injection",
                "detail": f"Detected {len(injection_hits)} adversarial scoring/shortlist instruction(s), e.g.: \"{injection_hits[0]['snippet']}\"",
            }
        )

    if len(placeholder_hits) >= 3:
        risk_points += 45
        flags.append(
            {
                "severity": "critical",
                "category": "Unedited Template / Fake Resume Placeholders",
                "detail": f"Found {len(placeholder_hits)} unedited template fields: {', '.join(placeholder_hits[:6])}",
            }
        )
    elif placeholder_hits:
        risk_points += 20
        flags.append(
            {
                "severity": "high",
                "category": "Unfilled Resume Placeholders",
                "detail": f"Found unfilled placeholder(s): {', '.join(placeholder_hits)}",
            }
        )

    if dummy_hits:
        pts = 28 if len(dummy_hits) >= 2 else 10
        risk_points += pts
        flags.append(
            {
                "severity": "high" if len(dummy_hits) >= 2 else "low",
                "category": "Synthetic / Demo Contact Credentials",
                "detail": "; ".join(f"{d['type']}: {d['value']}" for d in dummy_hits[:4]),
            }
        )

    edit_info = forensics.get("editability", {})
    if edit_info.get("incremental_revisions", 1) > 1 or edit_info.get("modified_after_creation"):
        risk_points += 12
        flags.append(
            {
                "severity": "medium",
                "category": "Post-Creation PDF Modification",
                "detail": "; ".join(edit_info.get("notes", [])[:3]),
            }
        )

    authenticity_score = max(0, 100 - min(100, risk_points))

    if hidden_items or injection_hits or len(placeholder_hits) >= 3 or authenticity_score < 50:
        authenticity_verdict = "Fake / Tampered Resume Detected"
        risk_level = "critical"
        is_fake_or_tampered = True
    elif flags and authenticity_score < 85:
        authenticity_verdict = "Suspicious / Needs Review"
        risk_level = "warning"
        is_fake_or_tampered = True
    else:
        authenticity_verdict = "Verified Authentic"
        risk_level = "clean"
        is_fake_or_tampered = False

    return {
        "authenticity_score": authenticity_score,
        "authenticity_verdict": authenticity_verdict,
        "risk_level": risk_level,
        "is_fake_or_tampered": is_fake_or_tampered,
        "flags": flags,
        "hidden_text_detected": bool(hidden_items),
        "hidden_items": hidden_items,
        "prompt_injections": injection_hits,
        "placeholders_found": placeholder_hits,
        "dummy_credentials": dummy_hits,
        "editability": edit_info,
        "sanitized_clean_text": clean_text or scan_visible or full_text,
    }
