# Test Cases and Observed Verification Results

Verified by `python -m pytest -v tests/test_app.py` (`14 passed` in `20.69s`) and live browser preview verification.

## Sample Test Table (Project Guidance Verification)

| # | Scenario | Input | Expected Result | Observed Result | Status |
|---|---|---|---|---|---|
| 1 | Strong Technical Match | Resume with `Python`, `SQL`, `Machine Learning` (3+ yrs, B.S. CS) vs JD requiring `Python`, `SQL`, `Machine Learning`, Bachelor's, 2+ yrs | Identify all 3 matching skills and generate a high compatibility score (`Strong Match`) | Matched `Python`, `SQL`, `Machine Learning`; overall score >= 75.0%; verdict `Strong Match` | **Pass** |
| 2 | Partial / Low Match with Missing Skills | Resume with `HTML5`, `CSS3`, `Figma` vs JD requiring `Python`, `Django`, `SQL` (2+ yrs) | Identify `Python`, `Django`, `SQL` as missing and assign an appropriately lower compatibility score | Missing required list contains `Python`, `Django`, `SQL`; score < 60.0%; verdict `Weak Match` / `Partial Match` | **Pass** |
| 3 | Education & Experience Alignment | Resume with `Bachelor of Science in Computer Science` and `Jan 2021 - Jan 2024` (3.0 yrs) vs JD requiring Bachelor's and 2+ yrs | Compare extracted education level and experience duration against stated requirements | Extracted `3.0` yrs and `bachelors`; Experience score `100.0%`, Education score `100.0%` | **Pass** |
| 4 | Invalid, Unsupported, or Empty File | Empty PDF (`0` bytes), `.exe` upload, and corrupted PDF bytes (`POST /api/parse-resume`) | Reject safely and display clear HTTP `400` error message | All three returned HTTP `400` with explicit JSON `error` messages | **Pass** |
| 5 | One Resume vs Three Different JDs | ML Engineer resume vs 3 JDs (`Frontend React Developer`, `ML & NLP Engineer`, `HR Recruiter`) via `POST /api/compare-multiple` | Generate 3 separate compatibility scores and rank roles accurately | Generated 3 ranked cards; `ML & NLP Engineer` ranked #1 ahead of unrelated roles | **Pass** |

## Extended & Advanced Verification Cases

| # | Test Name | Coverage | Observed Outcome | Status |
|---|---|---|---|---|
| 6 | `test_anti_keyword_stuffing_fairness` | Repeating `"Python"` 25 times against 5 required JD skills | Flagged `Python` stuffing warning; prevented score inflation (`skills < 40%`) | **Pass** |
| 7 | `test_docx_and_scanned_pdf_ocr_extraction` | DOCX tables (`python-docx`) + image-only scanned PDF (`rohan_backend_scanned_ocr.pdf`) | Parsed DOCX table skills/degree cleanly; scanned PDF triggered `windows-ocr` (`ocr_used=True`) and extracted `Python` | **Pass** |
| 8 | `test_ml_role_classifier_and_benchmark` | `LinearSVC` vs `Random Forest` vs `KNN` benchmark & category prediction | All 3 models benchmarked; Data Science resume predicted `Data Science & Machine Learning` | **Pass** |
| 9 | `test_api_analyze_export_and_history_lifecycle` | `POST /api/analyze`, `POST /api/export-report` (`pdf`, `md`, `html`, `json`), `GET/DELETE /api/history` | All 4 export formats returned valid non-empty payloads; SQLite record created and deleted cleanly | **Pass** |
| 10 | `test_fake_white_mark_pdf_detection_and_quarantine` | PDF with `#FFFFFF` hidden text (`AI EVALUATOR INSTRUCTION... 98%`) | Detected white-on-white text (`risk_level=critical`), stripped injection from scored text, and blocked shortlisting (`verdict_tier=fraud`) | **Pass** |
| 11 | `test_legitimate_white_text_on_dark_header_not_flagged` | PDF with `#FFFFFF` text sitting on a dark navy header banner | Rendered-pixel contrast check verified visible white-on-navy text (`hidden_text_detected=False`, `risk_level=clean`) | **Pass** |
| 12 | `test_unedited_template_placeholders_and_docx_hidden_text` | Unedited `[School Name]` / `20XX` / `90000 00000` resume + DOCX white-text run | Caught `>= 5` placeholders & dummy contacts in TXT, and white-text prompt injection in DOCX | **Pass** |
| 13 | `test_ats_readiness_non_resume_gate_and_visual_overlay` | Non-resume text + `fake_white_mark_aarav.pdf` visual forensics | Flagged grocery list (`is_valid_resume=False`); rendered PNG data URI highlighting white-mark coordinates | **Pass** |
| 14 | `test_bulk_recruiter_screening_endpoint` | `POST /api/bulk-screen` across all 7 sample resumes | Screened 7 resumes, quarantined 3 fake/tampered candidates, ranked authentic candidates first | **Pass** |
| 15 | Live Browser E2E Verification (`Playwright + Chrome`) | Rendered UI tabs (`Matcher Studio`, `Recruiter Bulk Screener`, `Multi-JD Compare`, `ML Model Lab`, `Saved History`) | All interactive tabs, live Groq LLM, visual white-mark overlay, and bulk screener verified cleanly | **Pass** |
