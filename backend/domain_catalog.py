"""Shared domain catalog, stop words, and model path constants (zero heavy dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "training_resumes.json"
MODELS_DIR = BASE_DIR / "models"
ARTIFACT_PATH = MODELS_DIR / "resume_classifier.joblib"
METRICS_PATH = MODELS_DIR / "classifier_metrics.json"
WEIGHTS_JSON_PATH = MODELS_DIR / "classifier_weights.json"


@dataclass(frozen=True)
class CategoryBlueprint:
    """Domain blueprint used for ML category training and role recommendations."""

    name: str
    titles: tuple[str, ...]
    core_skills: tuple[str, ...]
    secondary_skills: tuple[str, ...]
    tools: tuple[str, ...]
    degrees: tuple[str, ...]
    certifications: tuple[str, ...]
    responsibilities: tuple[str, ...]
    outcomes: tuple[str, ...]


# Standard English stop words (matches scikit-learn's ENGLISH_STOP_WORDS without requiring sklearn)
ENGLISH_STOP_WORDS: frozenset[str] = frozenset({
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all",
    "almost", "alone", "along", "already", "also", "although", "always", "am", "among",
    "amongst", "amoungst", "amount", "an", "and", "another", "any", "anyhow", "anyone",
    "anything", "anyway", "anywhere", "are", "around", "as", "at", "back", "be",
    "became", "because", "become", "becomes", "becoming", "been", "before",
    "beforehand", "behind", "being", "below", "beside", "besides", "between",
    "beyond", "bill", "both", "bottom", "but", "by", "call", "can", "cannot", "cant",
    "co", "con", "could", "couldnt", "cry", "de", "describe", "detail", "do", "done",
    "down", "due", "during", "each", "eg", "eight", "either", "eleven", "else",
    "elsewhere", "empty", "enough", "etc", "even", "ever", "every", "everyone",
    "everything", "everywhere", "except", "few", "fifteen", "fifty", "fill", "find",
    "fire", "first", "five", "for", "former", "formerly", "forty", "found", "four",
    "from", "front", "full", "further", "get", "give", "go", "had", "has", "hasnt",
    "have", "he", "hence", "her", "here", "hereafter", "hereby", "herein", "hereupon",
    "hers", "herself", "him", "himself", "his", "how", "however", "hundred", "i", "ie",
    "if", "in", "inc", "indeed", "interest", "into", "is", "it", "its", "itself",
    "keep", "last", "latter", "latterly", "least", "less", "ltd", "made", "many",
    "may", "me", "meanwhile", "might", "mill", "mine", "more", "moreover", "most",
    "mostly", "move", "much", "must", "my", "myself", "name", "namely", "neither",
    "never", "nevertheless", "next", "nine", "no", "nobody", "none", "noone", "nor",
    "not", "nothing", "now", "nowhere", "of", "off", "often", "on", "once", "one",
    "only", "onto", "or", "other", "others", "otherwise", "our", "ours", "ourselves",
    "out", "over", "own", "part", "per", "perhaps", "please", "put", "rather", "re",
    "same", "see", "seem", "seemed", "seeming", "seems", "serious", "several", "she",
    "should", "show", "side", "since", "sincere", "six", "sixty", "so", "some",
    "somehow", "someone", "something", "sometime", "sometimes", "somewhere", "still",
    "such", "system", "take", "ten", "than", "that", "the", "their", "them",
    "themselves", "then", "thence", "there", "thereafter", "thereby", "therefore",
    "therein", "thereupon", "these", "they", "thick", "thin", "third", "this",
    "those", "though", "three", "through", "throughout", "thru", "thus", "to",
    "together", "too", "top", "toward", "towards", "twelve", "twenty", "two", "un",
    "under", "until", "up", "upon", "us", "very", "via", "was", "we", "well", "were",
    "what", "whatever", "when", "whence", "whenever", "where", "whereafter", "whereas",
    "whereby", "wherein", "whereupon", "wherever", "whether", "which", "while",
    "whither", "who", "whoever", "whole", "whom", "whose", "why", "will", "with",
    "within", "without", "would", "yet", "you", "your", "yours", "yourself",
    "yourselves",
})

CATEGORY_BLUEPRINTS: tuple[CategoryBlueprint, ...] = (
    CategoryBlueprint(
        name="Data Science & Machine Learning",
        titles=(
            "Machine Learning Engineer",
            "Data Scientist",
            "Applied AI Scientist",
            "NLP Engineer",
            "Deep Learning Specialist",
        ),
        core_skills=(
            "Python", "Machine Learning", "Deep Learning", "Scikit-learn",
            "PyTorch", "TensorFlow", "NLP", "Feature Engineering",
            "Statistical Modeling", "Model Evaluation",
        ),
        secondary_skills=(
            "Transformers", "Hugging Face", "RAG", "LLM Fine-tuning",
            "SQL", "Pandas", "NumPy", "XGBoost", "LightGBM", "A/B Testing",
        ),
        tools=("MLflow", "Weights & Biases", "Jupyter", "Docker", "AWS SageMaker", "FastAPI"),
        degrees=(
            "M.S. in Data Science",
            "B.Tech in Computer Science and AI",
            "M.Tech in Machine Learning",
            "B.S. in Statistics",
        ),
        certifications=(
            "AWS Certified Machine Learning - Specialty",
            "TensorFlow Developer Certificate",
            "DeepLearning.AI NLP Specialization",
        ),
        responsibilities=(
            "built end-to-end supervised classification and ranking pipelines on noisy tabular and text corpora",
            "trained transformer embeddings and semantic search indexes to improve retrieval precision",
            "engineered reproducible feature stores and cross-validation harnesses for churn prediction",
            "deployed low-latency model inference microservices with drift monitoring and shadow testing",
            "tuned hyperparameter sweeps and calibrated decision thresholds for imbalanced fraud detection",
        ),
        outcomes=(
            "improved macro F1 score by 14% over baseline heuristics",
            "reduced inference latency from 240ms to 42ms p95",
            "increased conversion lift by 9.4% across production cohorts",
            "cut false positive alerts by 31% in automated screening",
        ),
    ),
    CategoryBlueprint(
        name="Backend Python Engineering",
        titles=(
            "Python Backend Developer",
            "Backend Software Engineer",
            "API & Microservices Engineer",
            "Django / FastAPI Developer",
            "Senior Python Engineer",
        ),
        core_skills=(
            "Python", "FastAPI", "Flask", "Django", "REST API",
            "PostgreSQL", "SQL", "Redis", "Microservices", "System Design",
        ),
        secondary_skills=(
            "SQLAlchemy", "Celery", "RabbitMQ", "Kafka", "GraphQL",
            "OAuth2", "JWT", "Pytest", "AsyncIO", "Docker",
        ),
        tools=("Git", "Postman", "Nginx", "Gunicorn", "Linux", "GitHub Actions"),
        degrees=(
            "B.Tech in Computer Science",
            "B.E. in Software Engineering",
            "MCA in Computer Applications",
            "B.S. in Computer Engineering",
        ),
        certifications=(
            "AWS Certified Developer - Associate",
            "Python Institute PCPP1",
            "PostgreSQL Certified Associate",
        ),
        responsibilities=(
            "architected scalable REST and async event-driven APIs serving multi-tenant SaaS workloads",
            "optimized relational database schemas, composite indexes, and N+1 ORM queries in PostgreSQL",
            "implemented role-based access control, rate limiting, and JWT authentication middleware",
            "built asynchronous background job queues with Celery and Redis for document ingestion",
            "maintained comprehensive pytest integration test suites and OpenAPI specifications",
        ),
        outcomes=(
            "reduced p99 endpoint latency by 58% under peak load",
            "supported 12,000+ requests per minute with 99.95% uptime",
            "cut database CPU utilization by 41% via query tuning",
            "accelerated CI regression suite runtime from 18 to 4 minutes",
        ),
    ),
    CategoryBlueprint(
        name="Frontend & UI Engineering",
        titles=(
            "Frontend Developer",
            "UI Engineer",
            "React & TypeScript Developer",
            "Web Interface Engineer",
            "Design Systems Developer",
        ),
        core_skills=(
            "HTML5", "CSS3", "JavaScript", "TypeScript", "React",
            "Next.js", "Responsive Design", "Web Accessibility", "State Management", "REST Integration",
        ),
        secondary_skills=(
            "Tailwind CSS", "Redux", "Vue.js", "GraphQL", "Webpack",
            "Vite", "Jest", "Playwright", "Figma", "CSS Grid",
        ),
        tools=("Chrome DevTools", "Storybook", "ESLint", "Prettier", "npm", "Vercel"),
        degrees=(
            "B.S. in Computer Science",
            "B.Tech in Information Technology",
            "B.Des in Interaction Design & Computing",
            "BCA in Computer Applications",
        ),
        certifications=(
            "Meta Front-End Developer Certificate",
            "W3C Web Accessibility Specialist",
            "Google UX Design Certificate",
        ),
        responsibilities=(
            "built accessible, responsive single-page applications and reusable component libraries in React",
            "translated high-fidelity Figma design tokens into semantic HTML, CSS Grid, and Flexbox layouts",
            "eliminated render bottlenecks with code splitting, memoization, and virtualized lists",
            "authored cross-browser Playwright end-to-end tests and component visual regression checks",
            "collaborated with product designers to craft micro-interactions and keyboard navigation",
        ),
        outcomes=(
            "improved Lighthouse performance score from 64 to 97",
            "reduced JavaScript bundle footprint by 38% across core routes",
            "achieved WCAG 2.1 AA compliance across customer workflows",
            "increased task completion rate by 22% after dashboard redesign",
        ),
    ),
    CategoryBlueprint(
        name="Full Stack Web Development",
        titles=(
            "Full Stack Developer",
            "Full Stack Engineer",
            "Software Engineer (Full Stack)",
            "MERN / Python Full Stack Developer",
            "Product Software Engineer",
        ),
        core_skills=(
            "JavaScript", "TypeScript", "Python", "React", "Node.js",
            "Express", "Flask", "SQL", "PostgreSQL", "REST API",
        ),
        secondary_skills=(
            "MongoDB", "Docker", "Tailwind CSS", "Next.js", "Redis",
            "GraphQL", "Pytest", "Jest", "Git", "CI/CD",
        ),
        tools=("VS Code", "Postman", "GitHub Actions", "AWS", "Nginx", "Prisma"),
        degrees=(
            "B.Tech in Computer Science & Engineering",
            "B.S. in Software Engineering",
            "M.S. in Computer Science",
            "MCA in Software Systems",
        ),
        certifications=(
            "AWS Certified Cloud Practitioner",
            "Meta Full-Stack Engineer Certificate",
            "MongoDB Associate Developer",
        ),
        responsibilities=(
            "delivered end-to-end customer-facing web portals from React frontends to Python and Node backends",
            "designed relational and document schemas, migration scripts, and transactional API endpoints",
            "integrated Stripe billing webhooks, OAuth sign-in, and real-time notification feeds",
            "containerized full-stack services with Docker Compose for parity across dev and staging",
            "owned feature delivery from technical RFCs and UI mocks through production telemetry",
        ),
        outcomes=(
            "launched 4 major client portals ahead of quarterly roadmap milestones",
            "cut onboarding drop-off by 27% through unified validation and inline feedback",
            "reduced production defect rate by 35% with full-stack automated checks",
            "scaled multi-tenant workspace engine to 15,000 active weekly users",
        ),
    ),
    CategoryBlueprint(
        name="Data Analytics & BI",
        titles=(
            "Data Analyst",
            "Business Intelligence Analyst",
            "Product Analytics Specialist",
            "SQL & Tableau Analyst",
            "Quantitative Operations Analyst",
        ),
        core_skills=(
            "SQL", "Excel", "Python", "Pandas", "Data Visualization",
            "Power BI", "Tableau", "Statistical Analysis", "ETL", "KPI Reporting",
        ),
        secondary_skills=(
            "BigQuery", "Snowflake", "dbt", "Looker", "A/B Testing",
            "Data Cleaning", "Forecasting", "Cohort Analysis", "NumPy", "Matplotlib",
        ),
        tools=("Microsoft Excel", "Google Sheets", "Jupyter", "DBeaver", "Jira", "Airflow"),
        degrees=(
            "B.S. in Applied Mathematics & Analytics",
            "B.Com / B.Sc in Business Analytics",
            "M.S. in Business Intelligence",
            "B.Tech in Information Technology",
        ),
        certifications=(
            "Microsoft Certified: Power BI Data Analyst Associate",
            "Google Data Analytics Professional Certificate",
            "Tableau Desktop Specialist",
        ),
        responsibilities=(
            "authored complex SQL window functions and CTE queries across Snowflake and BigQuery warehouses",
            "designed executive Power BI and Tableau dashboards tracking retention, funnel velocity, and margin",
            "automated weekly Excel and Python Pandas reconciliation pipelines eliminating manual spreadsheet work",
            "partnered with finance and growth teams on cohort segmentation, pricing experiments, and churn root cause",
            "standardized metric definitions in dbt semantic layers and audited upstream data quality anomalies",
        ),
        outcomes=(
            "saved 14 hours per week by automating recurring executive reporting",
            "uncovered $420K in annual billing leakage through cohort reconciliation",
            "improved forecast accuracy within 3.2% variance across regional markets",
            "drove 16% retention lift from funnel friction insights",
        ),
    ),
    CategoryBlueprint(
        name="DevOps & Cloud Engineering",
        titles=(
            "DevOps Engineer",
            "Site Reliability Engineer",
            "Cloud Infrastructure Engineer",
            "Platform Engineer",
            "Kubernetes & CI/CD Specialist",
        ),
        core_skills=(
            "AWS", "Docker", "Kubernetes", "Terraform", "CI/CD",
            "Linux", "GitHub Actions", "Jenkins", "Infrastructure as Code", "Monitoring",
        ),
        secondary_skills=(
            "Azure", "GCP", "Ansible", "Helm", "Prometheus",
            "Grafana", "Bash", "Python", "Networking", "IAM",
        ),
        tools=("kubectl", "ArgoCD", "Datadog", "CloudWatch", "Nginx", "Vault"),
        degrees=(
            "B.E. in Computer Science",
            "B.Tech in Cloud & Information Systems",
            "B.S. in Network Engineering",
            "M.S. in Distributed Systems",
        ),
        certifications=(
            "AWS Certified Solutions Architect - Associate",
            "Certified Kubernetes Administrator (CKA)",
            "HashiCorp Certified: Terraform Associate",
        ),
        responsibilities=(
            "provisioned multi-region AWS VPC, EKS clusters, and IAM policies using modular Terraform",
            "built zero-downtime blue-green CI/CD pipelines with GitHub Actions, Docker, and ArgoCD",
            "instrumented Prometheus, Grafana, and OpenTelemetry alerts reducing mean time to recovery",
            "hardened Linux host baselines, automated secrets rotation in Vault, and enforced container scanning",
            "optimized cloud compute autoscaling and spot instance policies to trim infrastructure spend",
        ),
        outcomes=(
            "reduced cloud infrastructure costs by 32% without sacrificing SLA",
            "improved deployment frequency from bi-weekly to multiple daily releases",
            "cut mean time to resolution (MTTR) from 48 minutes to 9 minutes",
            "achieved 99.99% availability across production Kubernetes workloads",
        ),
    ),
    CategoryBlueprint(
        name="Human Resources & Talent Acquisition",
        titles=(
            "Technical Recruiter",
            "HR Generalist",
            "Talent Acquisition Specialist",
            "People Operations Manager",
            "HR Business Partner",
        ),
        core_skills=(
            "Talent Acquisition", "Full-Cycle Recruiting", "Applicant Tracking Systems",
            "Candidate Screening", "Interview Coordination", "Employee Relations",
            "Onboarding", "HR Policies", "Performance Management", "Compensation Benchmarking",
        ),
        secondary_skills=(
            "LinkedIn Recruiter", "Boolean Search", "Employer Branding", "HRIS",
            "Workday", "Greenhouse", "Lever", "Diversity & Inclusion", "Conflict Resolution", "Labor Law Compliance",
        ),
        tools=("Greenhouse", "Workday", "BambooHR", "LinkedIn Recruiter", "Excel", "Slack"),
        degrees=(
            "MBA in Human Resource Management",
            "B.A. in Human Resources & Organizational Psychology",
            "B.B.A. in People & Operations Management",
            "M.S. in Industrial-Organizational Psychology",
        ),
        certifications=(
            "SHRM Certified Professional (SHRM-CP)",
            "PHR - Professional in Human Resources",
            "LinkedIn Certified Professional - Recruiter",
        ),
        responsibilities=(
            "managed end-to-end technical and corporate recruitment pipelines from intake to offer negotiation",
            "screened hundreds of resumes in Greenhouse and Lever using structured competency rubrics",
            "partnered with engineering and product hiring managers to calibrate scorecards and reduce bias",
            "led new-hire onboarding orientation, employee engagement surveys, and HR policy compliance audits",
            "utilized Boolean sourcing and talent market mapping to build diverse passive candidate pipelines",
        ),
        outcomes=(
            "reduced average time-to-fill from 52 days to 29 days across 40+ hires",
            "achieved 91% offer acceptance rate and 94% 12-month retention",
            "cut agency recruiting spend by $110K annually through direct sourcing",
            "boosted candidate experience NPS from 62 to 86",
        ),
    ),
    CategoryBlueprint(
        name="Cybersecurity & Network Security",
        titles=(
            "Cybersecurity Analyst",
            "SOC Analyst",
            "Information Security Engineer",
            "Penetration Tester",
            "Application Security Specialist",
        ),
        core_skills=(
            "Cybersecurity", "Network Security", "SIEM", "Vulnerability Assessment",
            "Incident Response", "Penetration Testing", "OWASP Top 10", "Firewalls", "Threat Intelligence", "Risk Management",
        ),
        secondary_skills=(
            "Splunk", "Wireshark", "Nmap", "Burp Suite", "Metasploit",
            "Python", "Linux", "IAM", "ISO 27001", "SOC 2",
        ),
        tools=("Splunk", "CrowdStrike", "Nessus", "Qualys", "Kali Linux", "Snort"),
        degrees=(
            "B.S. in Cybersecurity",
            "B.Tech in Information Security",
            "M.S. in Information Assurance",
            "B.E. in Computer Networks",
        ),
        certifications=(
            "CompTIA Security+",
            "Certified Ethical Hacker (CEH)",
            "CISSP Associate",
        ),
        responsibilities=(
            "monitored SIEM alerts in Splunk and triaged phishing, malware, and lateral movement incidents",
            "executed web application penetration tests against OWASP Top 10 vulnerabilities using Burp Suite",
            "conducted Nessus vulnerability scans and coordinated patch remediation SLAs with platform teams",
            "authored Python automation scripts to enrich IOC threat feeds and block malicious firewall rules",
            "supported ISO 27001 and SOC 2 compliance readiness audits and least-privilege IAM reviews",
        ),
        outcomes=(
            "reduced incident containment time by 47% through automated SOAR playbooks",
            "remediated 100% of critical CVEs within 72-hour SLA windows",
            "identified and patched 18 high-severity API authorization flaws pre-launch",
            "passed annual SOC 2 Type II security audit with zero major findings",
        ),
    ),
    CategoryBlueprint(
        name="Mobile App Development",
        titles=(
            "Mobile App Developer",
            "Android Engineer",
            "iOS Developer",
            "Flutter / React Native Engineer",
            "Cross-Platform Mobile Developer",
        ),
        core_skills=(
            "Android", "iOS", "Kotlin", "Swift", "Flutter",
            "React Native", "Mobile UI", "REST API", "SQLite", "Firebase",
        ),
        secondary_skills=(
            "Dart", "Jetpack Compose", "SwiftUI", "Push Notifications", "Offline Sync",
            "App Store Deployment", "Play Store", "Unit Testing", "Git", "GraphQL",
        ),
        tools=("Android Studio", "Xcode", "Firebase Crashlytics", "Fastlane", "Figma", "Postman"),
        degrees=(
            "B.Tech in Computer Science",
            "B.S. in Mobile & Web Computing",
            "MCA in Application Development",
            "B.E. in Information Technology",
        ),
        certifications=(
            "Google Associate Android Developer",
            "Meta React Native Specialization",
            "Apple App Development with Swift Certified",
        ),
        responsibilities=(
            "developed offline-first Android and iOS applications in Kotlin, Swift, and Flutter",
            "integrated Firebase Cloud Messaging, biometric authentication, and encrypted local SQLite storage",
            "profiled frame drops, memory leaks, and battery drain across low-end mobile devices",
            "automated beta distribution and release pipelines via Fastlane and GitHub Actions",
            "collaborated with backend engineers on paginated API contracts and optimistic UI updates",
        ),
        outcomes=(
            "maintained 99.7% crash-free user sessions across 250K+ downloads",
            "improved app cold-start time by 44% and earned 4.8-star Play Store rating",
            "reduced mobile release cycle overhead from 3 days to 2 hours",
            "increased daily active engagement by 29% with responsive animations",
        ),
    ),
    CategoryBlueprint(
        name="Product & Project Management",
        titles=(
            "Product Manager",
            "Technical Project Manager",
            "Agile Scrum Master",
            "Associate Product Manager",
            "Program Manager",
        ),
        core_skills=(
            "Product Management", "Product Roadmap", "Agile", "Scrum",
            "Stakeholder Management", "User Research", "PRDs", "Sprint Planning", "Prioritization", "Go-To-Market",
        ),
        secondary_skills=(
            "Jira", "Confluence", "A/B Testing", "SQL", "Wireframing",
            "Figma", "KPI Metrics", "Risk Mitigation", "OKRs", "Customer Discovery",
        ),
        tools=("Jira", "Confluence", "Linear", "Notion", "Miro", "Amplitude"),
        degrees=(
            "MBA in Technology & Product Management",
            "B.S. in Engineering Management",
            "B.Tech in Computer Science & Business Systems",
            "M.S. in Product Innovation",
        ),
        certifications=(
            "Certified Scrum Product Owner (CSPO)",
            "Project Management Professional (PMP)",
            "Pragmatic Institute Certified Product Manager",
        ),
        responsibilities=(
            "defined quarterly product roadmaps, OKRs, and crisp PRDs translating user pain points into specs",
            "facilitated Agile Scrum ceremonies, backlog grooming, and cross-functional dependency tracking in Jira",
            "conducted 50+ customer discovery interviews and synthesized insights into prioritized feature bets",
            "partnered with engineering, design, and marketing to execute phased launches and post-release metrics",
            "tracked activation, retention, and funnel conversion metrics in Amplitude and SQL dashboards",
        ),
        outcomes=(
            "increased self-serve trial-to-paid conversion by 19% over two quarters",
            "delivered 95% of committed sprint milestones on schedule across 4 squads",
            "drove 34% growth in enterprise feature adoption post-launch",
            "reduced scope-creep rework by 28% with clearer acceptance criteria",
        ),
    ),
)
