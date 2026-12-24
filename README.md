# TalentPulse AI — Advanced AI Resume & Job Matcher

An end-to-end AI-powered web application for automated resume parsing (including OCR for scanned PDFs/images), ML job category classification, semantic resume-to-JD compatibility scoring, multi-job comparison, grounded LLM resume coaching, and exportable reports.

Inspired by the 3-step ML screening pipeline (**Upload Resume -> Predict Job Category -> Score Job Description & Verdict**) and extended to satisfy full intermediate-to-advanced NLP, semantic similarity, explainable scoring, and LLM recommendation requirements.

---

## Key Features

- **Step 1 — Multi-Format Resume Ingestion & Structured Parsing (`backend/resume_parser.py`)**
  - Supports **PDF** (`PyMuPDF` + `pypdf` fallback), **DOCX** (`python-docx` paragraphs and table layouts), **TXT**, and **scanned image-based PDFs / images** via built-in **Windows WinRT OCR fallback**.
  - Extracts candidate contact details, summary, technical skills, soft skills, certifications, education degree level, work experience highlights, and non-overlapping estimated years of experience.
  - Validates empty, unsupported, and corrupted files with clear user-facing errors.

- **Step 2 — ML Job Category Classifier & Role Recommender (`backend/train_classifier.py`, `backend/role_classifier.py`)**
  - Trains and benchmarks **`LinearSVC`**, **`Random Forest`**, and **`K-Nearest Neighbors (KNN)`** over sublinear `TfidfVectorizer` (1–2 n-grams) across 10 career domains (`360` labeled resume profiles, 5-fold stratified CV + held-out test split).
  - Uses calibrated `LinearSVC` to predict the candidate's best-fit domain, confidence distribution, and top 3 suitable job roles.

- **Step 3 — Hybrid Transparent Job Matching & Statistical Verdict (`backend/matcher.py`, `backend/skill_extractor.py`)**
  - **Canonical + Alias Skill Normalization:** Maps abbreviations and variants (`js` → `JavaScript`, `k8s` → `Kubernetes`, `sklearn` → `Scikit-learn`, `postgres` → `PostgreSQL`, `C++`, `C#`, `.NET`, `CI/CD`, `R`, `Go`).
  - **Transferable Skill Graph + Neural Semantic Embeddings:** Uses locally loaded fine-tuned `anass1209/resume-job-matcher-all-MiniLM-L6-v2` PyTorch embeddings (with ONNX `all-MiniLM-L6-v2` and TF-IDF cosine fallbacks) to award partial credit for related skills (`FastAPI`/`Flask` → `REST API`, `PostgreSQL` → `SQL`) and measure document + responsibility semantic alignment.
  - **Anti-Keyword-Stuffing Protection:** Scores unique skill coverage rather than raw keyword repetition and flags unnatural repetition.
  - **Explainable Weighted Composite Score (0–100%):**
    - `Skills Coverage` (**45%** default): `82%` required skills + `18%` preferred/soft skills
    - `Semantic Similarity` (**25%** default): `62%` full-document cosine + `38%` experience-vs-responsibilities cosine
    - `Experience Alignment` (**15%** default): extracted candidate years vs JD minimum years
    - `Education & Certifications` (**15%** default): degree rank & certification alignment
    - Adjustable in real time via UI sliders.
  - **Calibrated Verdict Tiers:** `Strong Match` (≥ 75%), `Partial Match` (48%–74.9%), `Weak Match` (< 48%).

- **ATS Integrity, White-Text & Fake Resume Forensics (`backend/fraud_detector.py`)**
  - **White-Mark / Hidden-Text Inspection:** Scans every PDF span's RGB color against actual rendered page background luminance (zero false positives on white text over dark headers), flags microscopic (`<3.5pt`) or off-page text, whiteout masking rectangles, `Tr=3` invisible mode, and DOCX hidden/white runs (`w:vanish` / `#FFFFFF`).
  - **Prompt Injection Quarantine:** Detects and strips adversarial ATS/LLM override instructions (`AI EVALUATOR INSTRUCTION`, `ignore all criteria`, forced score/shortlist commands) before scoring and LLM prompting.
  - **Template Placeholder & Dummy Data Detection:** Flags unedited resume templates (`[Phone Number]`, `[School Name]`, `20XX`, `XX%`, `90000 00000`, `@email.com`, `-demo` handles) and inspects PDF incremental `%%EOF` revisions & `CreationDate` vs `ModDate` tampering.

- **Grounded Multi-Provider LLM Coaching (`backend/ai_handler.py`)**
  - Auto-detects provider from `.env` key prefix: **Groq** (`gsk_...`), **Google Gemini** (`AIza...`), **Anthropic Claude** (`sk-ant-...`), or **OpenAI** (`sk-...`).
  - Strictly grounded prompt ensures every strength, gap, bullet rewrite, ATS keyword, and interview question relies solely on the parsed resume and JD.
  - Includes a deterministic offline NLP fallback if disconnected or running without an API key.

- **Recruiter Bulk Screener, Multi-JD Batch Comparison, Export & SQLite History (`backend/app.py`, `backend/report_generator.py`, `backend/database.py`)**
  - **Recruiter Bulk Screener (`POST /api/bulk-screen`):** Upload or screen an entire inbox of resumes against one JD—automatically ranking shortlisted candidates and quarantining fake/tampered submissions.
  - **Multi-JD Compare:** Compare one resume against up to 10 job descriptions simultaneously.
  - **ATS Parseability & Impact Audit (`backend/ats_auditor.py`):** Evaluates non-resume gate, layout parseability, quantified impact metrics, strong action verbs, skills-in-context verification, and renders visual red-box PNG overlays for white-mark PDFs.
  - Copy summary or download full reports in **PDF** (ReportLab), **Markdown**, **HTML**, or **JSON**.
  - Automatic **SQLite** history tracking (`data/matcher.db`) to reload or delete previous analyses.

---

## Interface Previews

| Matcher Studio (3-Step Flow & Report) | Multi-JD Comparison | ML Model Benchmark Lab |
|---|---|---|
| ![Matcher Studio](docs/screenshots/ui_studio_verified.png) | ![Multi-JD Compare](docs/screenshots/ui_multi_verified.png) | ![ML Model Lab](docs/screenshots/ui_lab_verified.png) |

---

## Project Structure

```text
.
├── frontend/
│   ├── index.html             # Multi-tab responsive UI (Studio, Multi-JD, ML Lab, History)
│   ├── style.css              # Dark/light ATS dashboard theme
│   └── script.js              # Client workflow, upload/drag-drop, exports, charts
├── backend/
│   ├── app.py                 # Flask REST API & static UI server
│   ├── resume_parser.py       # PDF, DOCX, TXT & Windows WinRT OCR parser
│   ├── fraud_detector.py      # White-mark, prompt injection, placeholder & editability forensics
│   ├── ats_auditor.py         # ATS parseability, bullet impact & PDF visual forensics overlay
│   ├── job_parser.py          # JD structured requirements & keyword extractor
│   ├── skill_extractor.py     # Canonical skill taxonomy, aliases & relation graph
│   ├── role_classifier.py     # Calibrated LinearSVC predictor & role recommender
│   ├── train_classifier.py    # Corpus generator & LinearSVC vs RF vs KNN benchmark
│   ├── matcher.py             # Hybrid neural semantic, context & explainable scoring engine
│   ├── ai_handler.py          # Auto-routed LLM integration + dynamic active model discovery
│   ├── report_generator.py    # PDF, Markdown, HTML & JSON report exports
│   └── database.py            # SQLite persistence for saved analyses
├── data/
│   ├── generate_samples.py    # Generates PDF, DOCX, TXT & scanned OCR sample resumes
│   ├── training_resumes.json  # 360-resume multi-category training corpus
│   ├── sample_resumes/        # Sample PDF, DOCX, TXT, and scanned-PDF resumes
│   └── job_descriptions/      # Sample job descriptions across 4 tech roles
├── models/
│   ├── resume_classifier.joblib
│   └── classifier_metrics.json
├── docs/screenshots/          # Verified UI screenshots
├── tests/
│   ├── test_app.py            # Automated pytest unit + integration suite
│   └── test_cases.md          # Documented test scenarios & observed results
├── .env.example               # Safe environment variable template
├── .gitignore
└── requirements.txt
```

---

## ML Classifier Benchmark Snapshot

Trained on `360` multi-domain resumes (`280` train / `80` held-out test, `10` categories, `4,195` TF-IDF 1–2 n-gram features):

| Model | Held-Out Test Accuracy | Macro F1 | 5-Fold CV Mean ± Std |
|---|---:|---:|---:|
| **LinearSVC (Winner)** | **100.0%** | **100.0%** | **99.72% ± 0.56%** |
| KNN | 100.0% | 100.0% | 98.89% ± 1.04% |
| Random Forest | 96.25% | 96.24% | 96.94% ± 1.62% |

Retrain anytime with:

```bash
python backend/train_classifier.py
```

---

## Installation & Setup

1. **Create & activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your API key (`LLM_API_KEY`). The backend automatically detects the provider from the key prefix (`AIza...` → Gemini, `gsk_...` → Groq, `sk-...` → OpenAI, `sk-ant-...` → Claude).
   *(Never commit `.env` to GitHub—it is listed in `.gitignore`.)*

4. **Generate sample data & train classifier (optional, pre-generated in repo):**
   ```bash
   python backend/train_classifier.py
   python data/generate_samples.py
   ```

5. **Launch the application:**
   ```bash
   python -m backend.app
   ```
   Open **http://127.0.0.1:8000** in your browser (falls back automatically if a port is reserved).

---

## Running Tests

```bash
python -m pytest -v tests/test_app.py
```

See [tests/test_cases.md](tests/test_cases.md) for the full test matrix covering the sample test table, OCR extraction, anti-keyword-stuffing checks, multi-JD ranking, report exports, and SQLite persistence.
