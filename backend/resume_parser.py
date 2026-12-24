"""Resume parsing engine supporting PDF, DOCX, TXT, and OCR fallback.

Extracts raw text (with PyMuPDF, pypdf fallback, python-docx paragraphs+tables,
and Windows WinRT OCR fallback for scanned PDFs/images) and structures candidate
contact details, summary, technical/soft skills, education, work experience,
total estimated years of experience, and certifications.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import docx
import pymupdf
from pypdf import PdfReader

from backend.ats_auditor import (
    audit_ats_readiness,
    detect_pdf_layout_complexity,
    render_pdf_white_mark_overlay,
)
from backend.fraud_detector import (
    inspect_docx_forensics,
    inspect_pdf_forensics,
    run_authenticity_audit,
)
from backend.skill_extractor import extract_skills

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "objective", "about me", "career objective"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack", "skills & tools"),
    "experience": (
        "experience", "work experience", "professional experience",
        "employment history", "career history", "internships",
    ),
    "education": ("education", "academic background", "qualifications", "academic qualifications"),
    "projects": ("projects", "key projects", "academic projects", "personal projects"),
    "certifications": ("certifications", "licenses", "certificates", "licenses & certifications", "courses"),
    "achievements": ("achievements", "awards", "honors", "publications"),
}

DEGREE_RANK = {
    "unknown": 0,
    "diploma": 1,
    "associate": 2,
    "bachelors": 3,
    "masters": 4,
    "phd": 5,
}

DEGREE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("phd", r"\b(?:ph\.?\s*d|doctorate|doctor\s+of\s+philosophy)\b"),
    ("masters", r"\b(?:m\.?\s*s\.?|m\.?\s*sc\.?|m\.?\s*tech|m\.?\s*e\.?|mca|mba|master(?:'s|\s+of|\s+in)?)\b"),
    ("bachelors", r"\b(?:b\.?\s*s\.?|b\.?\s*sc\.?|b\.?\s*tech|b\.?\s*e\.?|bca|bba|b\.?\s*a\.?|bachelor(?:'s|\s+of|\s+in)?)\b"),
    ("associate", r"\b(?:associate(?:'s)?\s+(?:degree|of|in)|a\.?\s*s\.?|a\.?\s*a\.?)\b"),
    ("diploma", r"\b(?:diploma|post\s+graduate\s+diploma|pgd)\b"),
)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


class ResumeParseError(ValueError):
    """Raised when an uploaded resume is invalid, empty, corrupt, or unsupported."""


def _run_windows_ocr(image_paths: list[Path]) -> str:
    """Run Windows built-in WinRT OCR over one or more rendered image paths."""
    if os.name != "nt" or not image_paths:
        return ""

    paths_ps = ", ".join(f"'{str(p).replace(chr(39), chr(39)*2)}'" for p in image_paths)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult, Windows.Media.Ocr, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]

function Await-WinRT($WinRtTask, $ResultType) {{
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}

$lang = [Windows.Globalization.Language]::new('en-US')
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if (-not $engine) {{
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}}
if (-not $engine) {{
    exit 0
}}

$files = @({paths_ps})
foreach ($filePath in $files) {{
    $fs = [System.IO.File]::OpenRead($filePath)
    $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
    try {{
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        if ($result -and $result.Lines) {{
            foreach ($line in $result.Lines) {{
                Write-Output $line.Text
            }}
        }} elseif ($result -and $result.Text) {{
            Write-Output $result.Text
        }}
    }} finally {{
        $stream.Dispose()
        $fs.Dispose()
    }}
}}
"""
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as script_dir:
            ps_file = Path(script_dir) / "ocr_runner.ps1"
            ps_file.write_text(ps_script, encoding="utf-8")
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
                creationflags=creation_flags,
                check=False,
            )
            return (proc.stdout or "").strip()
    except Exception:
        return ""


def _ocr_pdf_bytes(file_bytes: bytes) -> tuple[str, int]:
    """Render PDF pages with PyMuPDF (clamped to WinRT OCR limits) and extract text via Windows OCR."""
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    page_count = len(doc)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_paths: list[Path] = []
        for idx, page in enumerate(doc):
            max_dim = max(page.rect.width, page.rect.height, 1.0)
            scale = min(2.0, 2100.0 / max_dim)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            img_path = Path(tmp_dir) / f"page_{idx}.png"
            pix.save(str(img_path))
            tmp_paths.append(img_path)
        text = _run_windows_ocr(tmp_paths)
    return text, page_count


def _extract_pdf_text(file_bytes: bytes) -> tuple[str, int, str, bool, dict[str, Any]]:
    """Extract text from PDF bytes using PyMuPDF span forensics, pypdf fallback, and OCR fallback."""
    page_count = 0
    extracted_parts: list[str] = []
    method = "pymupdf"
    forensics: dict[str, Any] = {}

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        page_count = len(doc)
        forensics = inspect_pdf_forensics(file_bytes)
        text = forensics.get("visible_text", "").strip()
        # If visible_text was empty because everything was hidden white text, keep raw for audit
        if not text:
            for page in doc:
                extracted_parts.append(page.get_text("text"))
            text = "\n".join(extracted_parts).strip()
    except Exception as exc:
        text = ""
        # Try pypdf before giving up on the PDF structure
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            page_count = len(reader.pages)
            text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
            method = "pypdf"
        except Exception as pypdf_exc:
            raise ResumeParseError(
                f"Corrupted or unreadable PDF file: {exc}"
            ) from pypdf_exc

    # Secondary text pass via pypdf if PyMuPDF yielded very sparse text
    if len(re.sub(r"\s+", "", text)) < 40 and not forensics.get("hidden_texts"):
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            page_count = page_count or len(reader.pages)
            alt_text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
            if len(re.sub(r"\s+", "", alt_text)) > len(re.sub(r"\s+", "", text)):
                text = alt_text
                method = "pypdf"
        except Exception:
            pass

    # OCR fallback for scanned / image-based PDFs
    ocr_used = False
    if len(re.sub(r"\s+", "", text)) < 40 and not forensics.get("hidden_texts"):
        ocr_text, ocr_pages = _ocr_pdf_bytes(file_bytes)
        page_count = page_count or ocr_pages
        if len(re.sub(r"\s+", "", ocr_text)) >= 20:
            text = ocr_text
            method = "windows-ocr"
            ocr_used = True

    if not text.strip() and not forensics.get("hidden_texts"):
        raise ResumeParseError(
            "No readable text could be extracted from this PDF (it may be empty or unreadable even with OCR)."
        )

    audit = run_authenticity_audit(
        full_text=text,
        visible_text=forensics.get("visible_text") if forensics else text,
        doc_forensics=forensics,
        is_ocr_text=ocr_used,
    )
    return audit["sanitized_clean_text"], page_count, method, ocr_used, audit


def _extract_docx_text(file_bytes: bytes) -> tuple[str, int, str, bool, dict[str, Any]]:
    """Extract paragraphs and table cells from a DOCX resume with white/hidden-run forensics."""
    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ResumeParseError(f"Corrupted or invalid DOCX file: {exc}") from exc

    forensics = inspect_docx_forensics(document)
    text = forensics.get("visible_text", "").strip()
    if not text and not forensics.get("hidden_texts"):
        raise ResumeParseError("The uploaded DOCX file contains no readable text.")

    audit = run_authenticity_audit(
        full_text=text,
        visible_text=text,
        doc_forensics=forensics,
        is_ocr_text=False,
    )
    clean_text = audit["sanitized_clean_text"]
    return clean_text, max(1, len(clean_text) // 2500 + 1), "python-docx", False, audit


def _extract_image_text(file_bytes: bytes, suffix: str) -> tuple[str, int, str, bool, dict[str, Any]]:
    """Extract text from a scanned resume image using Windows WinRT OCR + faint-mark scan."""
    from PIL import Image

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        img_path = Path(tmp_dir) / f"resume{suffix}"
        img_path.write_bytes(file_bytes)
        ocr_text = _run_windows_ocr([img_path])

        # Also boost near-white faint pixels (RGB 232..254) onto high-contrast mask to catch faint image watermarks
        boost_text = ""
        try:
            with Image.open(img_path) as im:
                gray = im.convert("L")
                # Pixels between 220 and 253 become black (0), pure white (254..255) stays white
                masked = gray.point(lambda p: 0 if 215 <= p <= 253 else 255)
                boost_path = Path(tmp_dir) / "boosted.png"
                masked.save(str(boost_path))
                boost_text = _run_windows_ocr([boost_path])
        except Exception:
            boost_text = ""

    if len(re.sub(r"\s+", "", ocr_text)) < 15:
        raise ResumeParseError(
            "Could not extract readable text from this image resume via OCR."
        )

    pseudo_forensics: dict[str, Any] = {
        "file_type": "image",
        "is_editable_text_layer": False,
        "hidden_items": [],
        "hidden_texts": [],
        "editability": {"notes": ["Raster image resume (scanned/screenshot)"]},
    }
    if boost_text and len(boost_text.strip()) > 15:
        # Check if contrast-boost revealed prompt injections not visible normally
        boost_audit = run_authenticity_audit(boost_text, visible_text=boost_text, is_ocr_text=True)
        for inj in boost_audit["prompt_injections"]:
            pseudo_forensics["hidden_texts"].append(inj["snippet"])
            pseudo_forensics["hidden_items"].append(
                {
                    "page": 1,
                    "reason": "Faint near-white watermark revealed via contrast enhancement",
                    "text": inj["snippet"],
                    "font_size": None,
                    "color_hex": "#f5f5f5",
                }
            )

    audit = run_authenticity_audit(
        full_text=ocr_text,
        visible_text=ocr_text,
        doc_forensics=pseudo_forensics,
        is_ocr_text=True,
    )
    return audit["sanitized_clean_text"], 1, "windows-ocr", True, audit


def extract_raw_text(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Validate file bytes/extension and extract sanitized resume text + integrity audit."""
    if not file_bytes or len(file_bytes) < 8:
        raise ResumeParseError("The uploaded file is empty.")

    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ResumeParseError(
            f"Unsupported file format '{suffix or 'unknown'}'. Please upload PDF, DOCX, TXT, PNG, or JPG."
        )

    layout_info: dict[str, Any] = {}
    forensic_overlay_b64 = ""
    if suffix == ".pdf":
        text, pages, method, ocr_used, audit = _extract_pdf_text(file_bytes)
        layout_info = detect_pdf_layout_complexity(file_bytes)
        if audit.get("hidden_items"):
            forensic_overlay_b64 = render_pdf_white_mark_overlay(file_bytes, audit["hidden_items"])
    elif suffix == ".docx":
        text, pages, method, ocr_used, audit = _extract_docx_text(file_bytes)
    elif suffix == ".txt":
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace")
        text = text.strip()
        if not text:
            raise ResumeParseError("The uploaded text file is empty.")
        pages, method, ocr_used = 1, "plain-text", False
        audit = run_authenticity_audit(full_text=text, visible_text=text)
        text = audit["sanitized_clean_text"]
    elif suffix in IMAGE_EXTENSIONS:
        text, pages, method, ocr_used, audit = _extract_image_text(file_bytes, suffix)
    else:
        raise ResumeParseError(f"Unsupported file extension: {suffix}")

    return {
        "raw_text": text,
        "page_count": pages,
        "extraction_method": method,
        "ocr_used": ocr_used,
        "file_size_bytes": len(file_bytes),
        "integrity_audit": audit,
        "layout_info": layout_info,
        "forensic_overlay_b64": forensic_overlay_b64,
    }


def _segment_sections(text: str) -> dict[str, str]:
    """Split resume text into logical sections based on recognized section headers."""
    lines = [line.strip() for line in text.splitlines()]
    sections: dict[str, list[str]] = {"header": []}
    current = "header"

    header_lookup: dict[str, str] = {}
    for sec_key, aliases in SECTION_HEADERS.items():
        for alias in aliases:
            header_lookup[alias] = sec_key

    for line in lines:
        if not line:
            continue
        cleaned = re.sub(r"[:\-|•*#]+", "", line).strip().lower()
        if len(cleaned) <= 40 and cleaned in header_lookup:
            current = header_lookup[cleaned]
            sections.setdefault(current, [])
            continue
        # Also match "Skills: ..." inline prefix
        inline_matched = False
        for alias, sec_key in header_lookup.items():
            if re.match(rf"^{re.escape(alias)}\s*[:\-]\s+.+", line, re.IGNORECASE):
                current = sec_key
                sections.setdefault(current, [])
                remainder = re.sub(rf"^{re.escape(alias)}\s*[:\-]\s*", "", line, flags=re.IGNORECASE)
                sections[current].append(remainder)
                inline_matched = True
                break
        if not inline_matched:
            sections.setdefault(current, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def _extract_contact_info(text: str, header_text: str) -> dict[str, str]:
    """Extract candidate name, email, phone, LinkedIn, GitHub, and location."""
    email_match = re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}", text
    )
    linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+", text, re.I)
    github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9\-_]+", text, re.I)

    # Heuristic candidate name: first clean non-contact line in header
    candidate_name = "Candidate"
    scan_lines = (header_text or text).splitlines()[:8]
    for raw_line in scan_lines:
        line = raw_line.strip(" |•-")
        if not line or len(line) > 55:
            continue
        if any(tok in line.lower() for tok in ("@", "http", "linkedin", "github", "resume", "curriculum", "phone", "email")):
            continue
        if re.search(r"\d{4,}", line):
            continue
        words = line.split()
        if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z.'\-]+$", w) for w in words):
            candidate_name = line
            break

    location_match = re.search(
        r"\b([A-Z][a-zA-Z\s]{2,20},\s*(?:[A-Z]{2}|India|UK|USA|Canada|Germany|Remote|CA|NY|TX|WA|MA|FL|IL|KA|MH|DL|TN))\b",
        header_text or text[:500],
    )

    return {
        "name": candidate_name,
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0).strip() if phone_match else "",
        "linkedin": linkedin_match.group(0) if linkedin_match else "",
        "github": github_match.group(0) if github_match else "",
        "location": location_match.group(1).strip() if location_match else "",
    }


def _extract_education(text: str, education_section: str) -> dict[str, Any]:
    """Extract structured education lines and highest degree level."""
    search_space = education_section or text
    entries: list[dict[str, str]] = []
    highest_level = "unknown"

    for line in search_space.splitlines():
        clean = line.strip(" •-*")
        if not clean:
            continue
        for deg_level, pattern in DEGREE_PATTERNS:
            if re.search(pattern, clean, re.IGNORECASE):
                year_match = re.search(r"\b(19\d{2}|20\d{2})\b", clean)
                entries.append(
                    {
                        "degree_level": deg_level,
                        "detail": clean,
                        "year": year_match.group(1) if year_match else "",
                    }
                )
                if DEGREE_RANK[deg_level] > DEGREE_RANK[highest_level]:
                    highest_level = deg_level
                break

    # Fallback check across full text if education header was non-standard
    if highest_level == "unknown":
        for deg_level, pattern in DEGREE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                highest_level = deg_level
                break

    return {
        "entries": entries[:5],
        "highest_degree_level": highest_level,
    }


def _parse_year_month(token: str) -> float | None:
    """Convert a date token like 'Jan 2021', '03/2021', '2021', or 'Present' to decimal year."""
    tok = token.strip().lower()
    if tok in {"present", "current", "now", "till date", "ongoing"}:
        now = datetime.now()
        return now.year + (now.month - 1) / 12.0

    ym = re.match(r"^(?:([a-z]{3,9})[\s,.-]+)?(19\d{2}|20\d{2})$", tok)
    if ym:
        month_str, year_str = ym.groups()
        month = MONTH_MAP.get(month_str, 6) if month_str else 6
        return int(year_str) + (month - 1) / 12.0

    num = re.match(r"^(0?[1-9]|1[0-2])[/\-](19\d{2}|20\d{2})$", tok)
    if num:
        return int(num.group(2)) + (int(num.group(1)) - 1) / 12.0

    return None


def _estimate_experience_years(text: str, experience_section: str) -> tuple[float, list[str]]:
    """Estimate total non-overlapping years of experience and extract role highlights."""
    scope = experience_section or text

    # 1. Explicit year statements ("5+ years of experience", "3.5 years experience")
    explicit_years: list[float] = []
    for m in re.finditer(
        r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:hands-on\s+|industry\s+|relevant\s+|professional\s+)?experience\b",
        text,
        re.IGNORECASE,
    ):
        val = float(m.group(1))
        if 0 < val <= 40:
            explicit_years.append(val)

    # 2. Date ranges inside experience section (avoid education ranges by scoping to experience_section when present)
    date_tok = r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s,.-]+)?(?:19|20)\d{2}|(?:0?[1-9]|1[0-2])[/\-](?:19|20)\d{2}"
    end_tok = rf"(?:{date_tok}|present|current|now|ongoing|till\s+date)"
    range_rx = re.compile(rf"({date_tok})\s*(?:-|–|—|to)\s*({end_tok})", re.IGNORECASE)

    intervals: list[tuple[float, float]] = []
    search_for_dates = experience_section if experience_section else ""
    for m in range_rx.finditer(search_for_dates):
        start = _parse_year_month(m.group(1))
        end = _parse_year_month(m.group(2))
        if start is not None and end is not None and end >= start and (end - start) <= 25:
            intervals.append((start, end))

    # Merge overlapping date intervals so concurrent roles don't double-count
    merged_years = 0.0
    if intervals:
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged_years += cur_e - cur_s
                cur_s, cur_e = s, e
        merged_years += cur_e - cur_s

    total_years = round(max([merged_years, *explicit_years, 0.0]), 1)

    highlights: list[str] = []
    for line in scope.splitlines():
        clean = line.strip()
        if clean.startswith(("-", "•", "*")) or len(clean.split()) >= 6:
            cleaned_line = clean.lstrip("-•* ").strip()
            if cleaned_line and len(cleaned_line) > 20:
                highlights.append(cleaned_line)

    return total_years, highlights[:12]


def parse_resume_text(raw_text: str, filename: str = "pasted_resume.txt", meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse already-extracted resume text into a rich structured candidate profile."""
    text = (raw_text or "").strip()
    if not text:
        raise ResumeParseError("Resume text is empty.")

    sections = _segment_sections(text)
    contact = _extract_contact_info(text, sections.get("header", ""))
    skills_info = extract_skills(text)
    education_info = _extract_education(text, sections.get("education", ""))
    years_exp, highlights = _estimate_experience_years(text, sections.get("experience", ""))

    cert_lines: list[str] = list(skills_info["certifications"])
    if sections.get("certifications"):
        for line in sections["certifications"].splitlines():
            cleaned = line.strip(" •-*")
            if cleaned and cleaned not in cert_lines and len(cleaned) <= 120:
                cert_lines.append(cleaned)

    info = meta or {}
    audit = info.get("integrity_audit")
    if not audit:
        audit = run_authenticity_audit(full_text=text, visible_text=text)
        text = audit["sanitized_clean_text"]
        sections = _segment_sections(text)
        contact = _extract_contact_info(text, sections.get("header", ""))
        skills_info = extract_skills(text)
        education_info = _extract_education(text, sections.get("education", ""))
        years_exp, highlights = _estimate_experience_years(text, sections.get("experience", ""))

    profile = {
        "filename": filename,
        "extraction_method": info.get("extraction_method", "text"),
        "ocr_used": bool(info.get("ocr_used", False)),
        "page_count": int(info.get("page_count", 1)),
        "file_size_bytes": int(info.get("file_size_bytes", len(text.encode("utf-8")))),
        "word_count": len(text.split()),
        "char_count": len(text),
        "contact": contact,
        "summary": sections.get("summary", ""),
        "technical_skills": skills_info["technical_skills"],
        "soft_skills": skills_info["soft_skills"],
        "categorized_skills": skills_info["categorized"],
        "all_skills": skills_info["all_skills"],
        "certifications": cert_lines[:10],
        "education": education_info["entries"],
        "highest_degree_level": education_info["highest_degree_level"],
        "total_years_experience": years_exp,
        "experience_highlights": highlights,
        "sections": {k: v for k, v in sections.items() if k != "header"},
        "integrity_audit": audit,
        "forensic_overlay_b64": info.get("forensic_overlay_b64", ""),
        "raw_text": text,
    }
    profile["ats_audit"] = audit_ats_readiness(profile, layout_info=info.get("layout_info"))
    return profile


def parse_resume_file(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Full pipeline: validate -> extract text (with OCR fallback) -> structure profile."""
    extracted = extract_raw_text(filename, file_bytes)
    return parse_resume_text(extracted["raw_text"], filename=filename, meta=extracted)
