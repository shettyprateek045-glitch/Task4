"""Curated skill taxonomy, canonical alias resolution, and NLP skill extraction.

Handles exact matching, abbreviation/synonym normalization (e.g., js -> JavaScript,
k8s -> Kubernetes), punctuation-safe matching (C++, C#, .NET, Node.js, CI/CD),
ambiguous short-token disambiguation (R, Go), and cross-skill transferability.
"""

from __future__ import annotations

import re
from typing import Any

# Categorized canonical technical skills
TECHNICAL_SKILL_TAXONOMY: dict[str, tuple[str, ...]] = {
    "Programming Languages": (
        "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "Go", "Rust",
        "SQL", "R", "Kotlin", "Swift", "Dart", "PHP", "Ruby", "Scala", "Bash", "MATLAB",
    ),
    "AI, ML & Data Science": (
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision", "LLMs",
        "RAG", "Generative AI", "Prompt Engineering", "PyTorch", "TensorFlow",
        "Keras", "Scikit-learn", "Hugging Face", "Transformers", "LangChain",
        "XGBoost", "LightGBM", "Feature Engineering", "Statistical Modeling",
        "A/B Testing", "MLOps", "MLflow", "Sentence Transformers", "TF-IDF",
        "LinearSVC", "Random Forest", "KNN", "OpenCV",
    ),
    "Frontend & UI": (
        "HTML5", "CSS3", "React", "Next.js", "Vue.js", "Angular", "Tailwind CSS",
        "Bootstrap", "Redux", "Webpack", "Vite", "Responsive Design",
        "Web Accessibility", "Figma", "CSS Grid", "Storybook",
    ),
    "Backend & APIs": (
        "FastAPI", "Flask", "Django", "Node.js", "Express", "Spring Boot",
        ".NET", "REST API", "GraphQL", "Microservices", "WebSockets",
        "Celery", "Kafka", "RabbitMQ", "OAuth2", "JWT", "SQLAlchemy",
        "Pydantic", "AsyncIO", "System Design", "gRPC",
    ),
    "Databases & Data Engineering": (
        "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "Snowflake",
        "BigQuery", "Apache Spark", "Airflow", "dbt", "ETL", "Data Warehousing",
        "Elasticsearch", "ChromaDB", "Vector Databases", "Oracle SQL",
    ),
    "Data Analytics & BI": (
        "Pandas", "NumPy", "SciPy", "Matplotlib", "Seaborn", "Power BI",
        "Tableau", "Looker", "Microsoft Excel", "Data Visualization",
        "KPI Reporting", "Forecasting", "Data Cleaning", "Cohort Analysis",
        "Statistical Analysis",
    ),
    "Cloud & DevOps": (
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "CI/CD",
        "GitHub Actions", "Jenkins", "GitLab CI", "Linux", "Ansible", "Helm",
        "Prometheus", "Grafana", "Nginx", "Infrastructure as Code", "Monitoring",
        "ArgoCD", "Vault",
    ),
    "Security & Mobile": (
        "Cybersecurity", "Network Security", "SIEM", "Splunk", "Penetration Testing",
        "OWASP Top 10", "Vulnerability Assessment", "Incident Response", "IAM",
        "SOC 2", "ISO 27001", "Wireshark", "Burp Suite", "Nmap",
        "Android", "iOS", "Flutter", "React Native", "Firebase",
        "Jetpack Compose", "SwiftUI",
    ),
    "Tools, Testing & Practices": (
        "Git", "Pytest", "Jest", "Playwright", "Selenium", "Postman",
        "Jira", "Confluence", "OCR", "PyMuPDF", "pdfplumber", "python-docx",
    ),
}

SOFT_SKILLS: tuple[str, ...] = (
    "Communication", "Leadership", "Teamwork", "Collaboration",
    "Problem Solving", "Stakeholder Management", "Agile", "Scrum",
    "Project Management", "Product Management", "Mentorship",
    "Critical Thinking", "Time Management", "Technical Documentation",
    "Presentation Skills", "Adaptability", "Conflict Resolution",
    "Negotiation", "Attention to Detail", "Analytical Thinking",
    "Talent Acquisition", "Full-Cycle Recruiting", "Employee Relations",
    "Candidate Screening", "Onboarding", "User Research", "Sprint Planning",
    "Product Roadmap", "Prioritization", "Risk Management",
)

CERTIFICATION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("AWS Certified Solutions Architect", r"\baws\s+certified\s+solutions\s+architect\b"),
    ("AWS Certified Cloud Practitioner", r"\baws\s+certified\s+cloud\s+practitioner\b"),
    ("AWS Certified Machine Learning", r"\baws\s+certified\s+machine\s+learning\b"),
    ("AWS Certified Developer", r"\baws\s+certified\s+developer\b"),
    ("Google Cloud Certified", r"\bgoogle\s+cloud\s+certified\b"),
    ("Google Data Analytics Certificate", r"\bgoogle\s+data\s+analytics\b"),
    ("Microsoft Certified: Azure", r"\bmicrosoft\s+certified[:\s-]+azure\b|\baz-(?:900|104|204|305)\b"),
    ("Microsoft Certified: Power BI Data Analyst", r"\bpower\s+bi\s+data\s+analyst\b|\bpl-300\b"),
    ("TensorFlow Developer Certificate", r"\btensorflow\s+developer\b"),
    ("Certified Kubernetes Administrator (CKA)", r"\bcertified\s+kubernetes\s+administrator\b|\bcka\b"),
    ("HashiCorp Terraform Associate", r"\bterraform\s+associate\b"),
    ("CompTIA Security+", r"\bcomptia\s+security\+"),
    ("Certified Ethical Hacker (CEH)", r"\bcertified\s+ethical\s+hacker\b|\bceh\b"),
    ("CISSP", r"\bcissp\b"),
    ("PMP (Project Management Professional)", r"\bpmp\b|\bproject\s+management\s+professional\b"),
    ("Certified Scrum Product Owner (CSPO)", r"\bcspo\b|\bcertified\s+scrum\s+product\s+owner\b"),
    ("Certified ScrumMaster (CSM)", r"\bcsm\b|\bcertified\s+scrum\s*master\b"),
    ("SHRM-CP / SHRM-SCP", r"\bshrm-(?:cp|scp)\b"),
    ("PHR / SPHR", r"\b(?:sphr|phr)\b"),
    ("Meta Front-End / Full-Stack Certificate", r"\bmeta\s+(?:front-?end|full-?stack|react\s+native)\b"),
    ("DeepLearning.AI Specialization", r"\bdeeplearning\.ai\b"),
)

# Canonical -> aliases (lowercase)
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python", "python3", "python 3"),
    "JavaScript": ("javascript", "js", "ecmascript", "es6", "es2020"),
    "TypeScript": ("typescript", "ts"),
    "C++": ("c++", "cpp"),
    "C#": ("c#", "csharp", "c-sharp"),
    "Go": ("golang",),
    "SQL": ("sql", "t-sql", "pl/sql", "structured query language"),
    "HTML5": ("html5", "html"),
    "CSS3": ("css3", "css", "scss", "sass"),
    "React": ("react", "reactjs", "react.js"),
    "Next.js": ("next.js", "nextjs"),
    "Vue.js": ("vue.js", "vuejs", "vue"),
    "Angular": ("angular", "angularjs"),
    "Tailwind CSS": ("tailwind css", "tailwindcss", "tailwind"),
    "Node.js": ("node.js", "nodejs", "node js"),
    "Express": ("express.js", "expressjs", "express js"),
    ".NET": (".net", "dotnet", "asp.net", "asp.net core"),
    "REST API": ("rest api", "rest apis", "restful api", "restful apis", "restful services", "rest"),
    "GraphQL": ("graphql",),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "dl", "neural networks"),
    "NLP": ("nlp", "natural language processing", "text mining"),
    "Computer Vision": ("computer vision", "image processing"),
    "LLMs": ("llm", "llms", "large language model", "large language models"),
    "RAG": ("rag", "retrieval augmented generation", "retrieval-augmented generation"),
    "Generative AI": ("generative ai", "genai", "gen ai"),
    "Scikit-learn": ("scikit-learn", "scikitlearn", "scikit learn", "sklearn"),
    "TensorFlow": ("tensorflow", "tensor flow"),
    "PyTorch": ("pytorch", "torch"),
    "Hugging Face": ("hugging face", "huggingface"),
    "LangChain": ("langchain", "langgraph"),
    "Sentence Transformers": ("sentence transformers", "sentence-transformers", "sbert"),
    "TF-IDF": ("tf-idf", "tfidf", "tfidfvectorizer"),
    "LinearSVC": ("linearsvc", "linear svc", "support vector machine", "svm"),
    "Random Forest": ("random forest", "randomforest"),
    "KNN": ("knn", "k-nearest neighbors", "k nearest neighbors"),
    "PostgreSQL": ("postgresql", "postgres"),
    "MySQL": ("mysql",),
    "SQLite": ("sqlite", "sqlite3"),
    "MongoDB": ("mongodb", "mongo"),
    "Microsoft Excel": ("microsoft excel", "ms excel", "excel", "vlookup", "pivot tables"),
    "Power BI": ("power bi", "powerbi"),
    "Data Visualization": ("data visualization", "data viz", "dashboarding"),
    "AWS": ("aws", "amazon web services", "ec2", "s3", "lambda"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "Azure": ("azure", "microsoft azure"),
    "Docker": ("docker", "containerization", "dockerfile", "docker compose"),
    "Kubernetes": ("kubernetes", "k8s", "eks", "gke"),
    "CI/CD": ("ci/cd", "cicd", "continuous integration", "continuous delivery", "continuous deployment"),
    "Infrastructure as Code": ("infrastructure as code", "iac"),
    "GitHub Actions": ("github actions",),
    "Web Accessibility": ("web accessibility", "wcag", "a11y", "aria"),
    "Agile": ("agile", "agile methodology", "agile delivery"),
    "Scrum": ("scrum", "scrum master"),
    "Problem Solving": ("problem solving", "problem-solving", "troubleshooting"),
    "Communication": ("communication", "written communication", "verbal communication"),
    "Collaboration": ("collaboration", "cross-functional collaboration"),
    "Technical Documentation": ("technical documentation", "documentation", "technical writing"),
    "Full-Cycle Recruiting": ("full-cycle recruiting", "full cycle recruiting", "end-to-end recruiting"),
    "Applicant Tracking Systems": ("applicant tracking system", "applicant tracking systems", "ats"),
    "PyMuPDF": ("pymupdf", "fitz"),
    "python-docx": ("python-docx", "docx"),
    "pdfplumber": ("pdfplumber",),
    "OCR": ("ocr", "optical character recognition", "tesseract"),
    "Vector Databases": ("vector database", "vector databases", "chromadb", "pinecone", "faiss"),
}

# Related / transferable skill graph for semantic partial-credit matching
SKILL_RELATIONS: dict[str, tuple[str, ...]] = {
    "SQL": ("PostgreSQL", "MySQL", "SQLite", "BigQuery", "Snowflake", "Oracle SQL"),
    "PostgreSQL": ("SQL", "MySQL", "SQLite", "SQLAlchemy"),
    "MySQL": ("SQL", "PostgreSQL", "SQLite"),
    "SQLite": ("SQL", "PostgreSQL", "MySQL"),
    "Flask": ("FastAPI", "Django", "Python", "REST API"),
    "FastAPI": ("Flask", "Django", "Python", "REST API", "Pydantic", "AsyncIO"),
    "Django": ("Flask", "FastAPI", "Python", "REST API", "SQLAlchemy"),
    "PyTorch": ("TensorFlow", "Keras", "Deep Learning", "Transformers"),
    "TensorFlow": ("PyTorch", "Keras", "Deep Learning"),
    "Scikit-learn": ("Machine Learning", "XGBoost", "LightGBM", "TF-IDF", "LinearSVC", "Random Forest", "KNN"),
    "Machine Learning": ("Scikit-learn", "Deep Learning", "PyTorch", "TensorFlow", "XGBoost", "NLP"),
    "Deep Learning": ("PyTorch", "TensorFlow", "Keras", "Machine Learning", "Transformers"),
    "NLP": ("Transformers", "Hugging Face", "LLMs", "TF-IDF", "Sentence Transformers", "RAG"),
    "LLMs": ("Generative AI", "RAG", "Prompt Engineering", "LangChain", "Hugging Face", "Transformers"),
    "RAG": ("LLMs", "Vector Databases", "ChromaDB", "LangChain", "Sentence Transformers"),
    "Sentence Transformers": ("Transformers", "Hugging Face", "NLP", "Vector Databases"),
    "React": ("Next.js", "JavaScript", "TypeScript", "Redux", "Vue.js"),
    "Next.js": ("React", "TypeScript", "JavaScript"),
    "JavaScript": ("TypeScript", "React", "Node.js", "Vue.js", "Angular"),
    "TypeScript": ("JavaScript", "React", "Next.js", "Angular", "Node.js"),
    "Node.js": ("Express", "JavaScript", "TypeScript", "REST API"),
    "Express": ("Node.js", "REST API"),
    "Power BI": ("Tableau", "Looker", "Data Visualization", "KPI Reporting", "Microsoft Excel"),
    "Tableau": ("Power BI", "Looker", "Data Visualization", "KPI Reporting"),
    "Pandas": ("NumPy", "Data Cleaning", "Python", "ETL", "Data Visualization"),
    "Docker": ("Kubernetes", "CI/CD", "Linux", "AWS"),
    "Kubernetes": ("Docker", "Helm", "Terraform", "CI/CD", "ArgoCD"),
    "AWS": ("GCP", "Azure", "Terraform", "Docker", "Kubernetes"),
    "GCP": ("AWS", "Azure", "BigQuery"),
    "Azure": ("AWS", "GCP"),
    "GitHub Actions": ("CI/CD", "Jenkins", "GitLab CI", "Git"),
    "CI/CD": ("GitHub Actions", "Jenkins", "GitLab CI", "Docker"),
    "Pytest": ("Jest", "Playwright", "Python"),
    "Playwright": ("Selenium", "Jest", "Pytest"),
    "PyMuPDF": ("pdfplumber", "OCR", "python-docx"),
    "pdfplumber": ("PyMuPDF", "OCR", "python-docx"),
}


def _build_lookup_structures() -> tuple[
    dict[str, str],
    dict[str, list[re.Pattern[str]]],
    dict[str, str],
]:
    """Compile canonical skill maps and regex patterns once at import time."""
    skill_to_category: dict[str, str] = {}
    all_canonicals: list[str] = []

    for cat, skills in TECHNICAL_SKILL_TAXONOMY.items():
        for skill in skills:
            skill_to_category[skill] = cat
            all_canonicals.append(skill)

    for soft in SOFT_SKILLS:
        skill_to_category[soft] = "Soft Skills"
        all_canonicals.append(soft)

    alias_to_canonical: dict[str, str] = {}
    patterns: dict[str, list[re.Pattern[str]]] = {}

    for canonical in all_canonicals:
        aliases = set(SKILL_ALIASES.get(canonical, ()))
        aliases.add(canonical.lower())
        compiled: list[re.Pattern[str]] = []

        for alias in aliases:
            alias_to_canonical[alias] = canonical

            # Disambiguate ultra-short tokens like "R" and "Go"
            if canonical == "R" and alias == "r":
                compiled.append(
                    re.compile(
                        r"(?:(?<=[\s,;/|(])R(?=[\s,;/|)])|\bR\s+(?:programming|language|studio)\b|\bRStudio\b)"
                    )
                )
                continue
            if canonical == "Go" and alias == "go":
                compiled.append(
                    re.compile(
                        r"(?:(?<=[\s,;/|(])Go(?=[\s,;/|)])|\bGo\s+(?:programming|language|lang)\b|\bGolang\b)",
                        re.IGNORECASE,
                    )
                )
                continue

            escaped = re.escape(alias)
            # Use non-word lookarounds so C++, C#, .NET, Node.js, CI/CD match reliably
            pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)
            compiled.append(pat)

        patterns[canonical] = compiled

    return skill_to_category, patterns, alias_to_canonical


SKILL_TO_CATEGORY, _SKILL_PATTERNS, ALIAS_TO_CANONICAL = _build_lookup_structures()
CERT_REGEXES = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in CERTIFICATION_PATTERNS]


def normalize_skill_name(raw: str) -> str:
    """Normalize a skill string to its canonical taxonomy name when known."""
    cleaned = re.sub(r"\s+", " ", (raw or "").strip())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[lower]
    return cleaned


def extract_skills(text: str) -> dict[str, Any]:
    """Extract technical skills, soft skills, certifications, and categorized groupings."""
    source = text or ""
    if not source.strip():
        return {
            "technical_skills": [],
            "soft_skills": [],
            "certifications": [],
            "categorized": {},
            "all_skills": [],
        }

    technical_found: list[str] = []
    soft_found: list[str] = []
    categorized: dict[str, list[str]] = {}

    for canonical, regex_list in _SKILL_PATTERNS.items():
        if any(rx.search(source) for rx in regex_list):
            cat = SKILL_TO_CATEGORY[canonical]
            if cat == "Soft Skills":
                soft_found.append(canonical)
            else:
                technical_found.append(canonical)
                categorized.setdefault(cat, []).append(canonical)

    # Also detect certifications cleanly
    certs_found: list[str] = []
    for cert_name, rx in CERT_REGEXES:
        if rx.search(source):
            certs_found.append(cert_name)

    return {
        "technical_skills": technical_found,
        "soft_skills": soft_found,
        "certifications": certs_found,
        "categorized": categorized,
        "all_skills": technical_found + soft_found,
    }


def find_related_skills(target_skill: str, candidate_skills: list[str]) -> list[str]:
    """Return candidate skills that are semantically/architecturally related to target_skill."""
    canonical_target = normalize_skill_name(target_skill)
    candidate_canon = {normalize_skill_name(s) for s in candidate_skills}
    related_pool = set(SKILL_RELATIONS.get(canonical_target, ()))

    # Bidirectional check
    for k, vals in SKILL_RELATIONS.items():
        if canonical_target in vals:
            related_pool.add(k)

    matches = sorted(candidate_canon.intersection(related_pool))
    return matches
