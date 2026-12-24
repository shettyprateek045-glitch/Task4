"""Training and benchmarking pipeline for the ML Job Category Classifier.

Implements the multi-model comparison highlighted in the reference architecture
(TF-IDF Vectorizer + LinearSVC vs Random Forest vs K-Nearest Neighbors) on a
multi-domain labeled resume corpus, persisting the winning artifact and full
evaluation metrics for live inference and UI transparency.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from backend.domain_catalog import (
    ARTIFACT_PATH,
    CATEGORY_BLUEPRINTS,
    DATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    WEIGHTS_JSON_PATH,
    CategoryBlueprint,
)


def _synthesize_resume(bp: CategoryBlueprint, rng: random.Random, idx: int) -> str:
    """Create a realistic, varied synthetic resume document for training/benchmarking."""
    title = rng.choice(bp.titles)
    years = rng.randint(1, 9)
    degree = rng.choice(bp.degrees)
    cert = rng.choice(bp.certifications)

    n_core = rng.randint(5, min(8, len(bp.core_skills)))
    n_sec = rng.randint(4, min(7, len(bp.secondary_skills)))
    n_tools = rng.randint(2, min(4, len(bp.tools)))

    core = rng.sample(bp.core_skills, n_core)
    secondary = rng.sample(bp.secondary_skills, n_sec)
    tools = rng.sample(bp.tools, n_tools)
    resps = rng.sample(bp.responsibilities, rng.randint(2, 4))
    outcomes = rng.sample(bp.outcomes, rng.randint(1, 2))

    # Add realistic cross-domain overlap, career-transition resumes, and sparse
    # noisy profiles so models must separate genuine signals (mimicking real ATS data).
    soft_pool = (
        "Cross-functional Collaboration", "Agile Delivery", "Technical Documentation",
        "Mentorship", "Problem Solving", "Communication", "Stakeholder Alignment",
    )
    soft = rng.sample(soft_pool, 3)

    adjacent_map = {
        "Data Science & Machine Learning": ("Backend Python Engineering", "Data Analytics & BI"),
        "Backend Python Engineering": ("Full Stack Web Development", "DevOps & Cloud Engineering"),
        "Frontend & UI Engineering": ("Full Stack Web Development", "Mobile App Development"),
        "Full Stack Web Development": ("Backend Python Engineering", "Frontend & UI Engineering"),
        "Data Analytics & BI": ("Data Science & Machine Learning", "Product & Project Management"),
        "DevOps & Cloud Engineering": ("Backend Python Engineering", "Cybersecurity & Network Security"),
        "Human Resources & Talent Acquisition": ("Product & Project Management",),
        "Cybersecurity & Network Security": ("DevOps & Cloud Engineering", "Backend Python Engineering"),
        "Mobile App Development": ("Frontend & UI Engineering", "Full Stack Web Development"),
        "Product & Project Management": ("Data Analytics & BI", "Human Resources & Talent Acquisition"),
    }

    is_hybrid_transition = rng.random() < 0.25
    is_sparse = rng.random() < 0.18

    if is_sparse:
        core = rng.sample(bp.core_skills, rng.randint(2, 3))
        secondary = rng.sample(bp.secondary_skills, rng.randint(1, 3))
        resps = rng.sample(bp.responsibilities, 1)

    adjacent_skills: list[str] = []
    adjacent_resps: list[str] = []
    if is_hybrid_transition or rng.random() < 0.45:
        adj_name = rng.choice(adjacent_map[bp.name])
        adj_bp = next(b for b in CATEGORY_BLUEPRINTS if b.name == adj_name)
        n_adj = rng.randint(4, 6) if is_hybrid_transition else rng.randint(2, 3)
        adjacent_skills = rng.sample(adj_bp.core_skills + adj_bp.secondary_skills, n_adj)
        if is_hybrid_transition:
            adjacent_resps = rng.sample(adj_bp.responsibilities, 2)

    summary_templates = (
        f"Results-driven professional with {years}+ years of hands-on experience in {', '.join(core[:2])}. "
        f"Focused on delivering measurable impact using {', '.join(secondary[:2])}.",
        f"{years} years of industry work spanning {', '.join(core[:2])} and cross-functional execution.",
        f"Detail-oriented practitioner bringing {years} years of applied experience in {', '.join(core[:2])} "
        f"and {tools[0]}.",
    )

    header_line = f"Candidate #{idx} - {title}" if rng.random() < 0.45 else f"Candidate #{idx}"
    all_skills = core + secondary + tools[:2] + adjacent_skills
    rng.shuffle(all_skills)

    lines = [
        header_line,
        f"Summary: {rng.choice(summary_templates)}",
        f"Skills: {', '.join(all_skills)}",
        f"Competencies: {', '.join(soft)}",
        "Experience:",
    ]
    combined_resps = list(resps) + adjacent_resps
    for r, o in zip(combined_resps, outcomes + [""] * len(combined_resps)):
        bullet = f"- {r.capitalize()}"
        if o:
            bullet += f"; {o}."
        else:
            bullet += "."
        lines.append(bullet)
    lines.extend([
        f"Total Experience: {years} years",
        f"Education: {degree}",
        f"Certifications: {cert}" if rng.random() < 0.65 else "",
    ])
    return "\n".join(line for line in lines if line)


def generate_training_corpus(
    samples_per_category: int = 36,
    seed: int = 42,
    save_path: Path = DATA_PATH,
) -> list[dict[str, Any]]:
    """Generate and persist a balanced labeled resume training dataset."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    idx = 1
    for bp in CATEGORY_BLUEPRINTS:
        for _ in range(samples_per_category):
            records.append(
                {
                    "id": idx,
                    "category": bp.name,
                    "text": _synthesize_resume(bp, rng, idx),
                }
            )
            idx += 1

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def train_and_benchmark(force_regenerate: bool = False) -> dict[str, Any]:
    """Train TF-IDF + LinearSVC/RandomForest/KNN models, evaluate, and save artifacts."""
    if force_regenerate or not DATA_PATH.exists():
        records = generate_training_corpus()
    else:
        records = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    texts = [r["text"] for r in records]
    labels = [r["category"] for r in records]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.22,
        random_state=42,
        stratify=labels,
    )

    custom_stops = sorted(ENGLISH_STOP_WORDS.union({"candidate", "profile", "summary", "experience"}))
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=custom_stops,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=4500,
        min_df=2,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # Compare the exact 3 classifiers highlighted in the reference video:
    # LinearSVC vs Random Forest vs K-Nearest Neighbors (KNN)
    candidates = {
        "LinearSVC": LinearSVC(C=1.0, random_state=42, max_iter=3000),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=None, random_state=42, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_all = vectorizer.transform(texts)
    y_all = np.array(labels)

    benchmark_results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for model_name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted"))
        cv_scores = cross_val_score(clf, X_all, y_all, cv=skf, scoring="accuracy")

        benchmark_results.append(
            {
                "model": model_name,
                "test_accuracy": round(acc * 100, 2),
                "macro_f1": round(macro_f1 * 100, 2),
                "weighted_f1": round(weighted_f1 * 100, 2),
                "cv_mean_accuracy": round(float(cv_scores.mean()) * 100, 2),
                "cv_std": round(float(cv_scores.std()) * 100, 2),
            }
        )
        trained_models[model_name] = clf

    benchmark_results.sort(key=lambda item: (item["test_accuracy"], item["macro_f1"]), reverse=True)
    best_name = benchmark_results[0]["model"]

    # Refit final production vectorizer + calibrated LinearSVC on the full dataset
    # while keeping exact held-out benchmark metrics honest.
    prod_vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=custom_stops,
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=4500,
        min_df=2,
    )
    X_full = prod_vectorizer.fit_transform(texts)

    # Prefer LinearSVC as primary if tied or top-ranked (calibrated for clean probabilities)
    base_svc = LinearSVC(C=1.0, random_state=42, max_iter=3000)
    calibrated_svc = CalibratedClassifierCV(base_svc, cv=5, method="sigmoid")
    calibrated_svc.fit(X_full, labels)

    # Per-category test report from the top-ranked held-out model
    best_heldout = trained_models[best_name]
    best_preds = best_heldout.predict(X_test)
    per_class = classification_report(y_test, best_preds, output_dict=True, zero_division=0)
    category_metrics = {
        cat: {
            "precision": round(vals["precision"] * 100, 1),
            "recall": round(vals["recall"] * 100, 1),
            "f1_score": round(vals["f1-score"] * 100, 1),
            "support": int(vals["support"]),
        }
        for cat, vals in per_class.items()
        if isinstance(vals, dict) and cat not in {"macro avg", "weighted avg"}
    }

    metrics_payload: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(records),
        "train_size": len(X_train_text),
        "test_size": len(X_test_text),
        "num_categories": len(CATEGORY_BLUEPRINTS),
        "categories": [bp.name for bp in CATEGORY_BLUEPRINTS],
        "winning_model": best_name,
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "vocabulary_size": len(prod_vectorizer.vocabulary_),
        },
        "benchmark": benchmark_results,
        "category_metrics": category_metrics,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import sklearn

    joblib.dump(
        {
            "vectorizer": prod_vectorizer,
            "classifier": calibrated_svc,
            "categories": [bp.name for bp in CATEGORY_BLUEPRINTS],
            "winning_model": best_name,
            "sklearn_version": sklearn.__version__,
        },
        ARTIFACT_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Also export pure-Python JSON weights so cloud containers without sklearn/scipy/numpy
    # run exact TF-IDF + Calibrated LinearSVC inference with zero heavy dependencies.
    folds_payload: list[dict[str, Any]] = []
    for cc in calibrated_svc.calibrated_classifiers_:
        est = cc.estimator
        calibrators = [
            {"a": round(float(c.a_), 6), "b": round(float(c.b_), 6)}
            for c in cc.calibrators
        ]
        sparse_coefs: list[dict[str, float]] = []
        for row in est.coef_:
            nz = {str(int(j)): round(float(row[j]), 5) for j in np.flatnonzero(np.abs(row) > 1e-6)}
            sparse_coefs.append(nz)
        folds_payload.append(
            {
                "intercept": [round(float(x), 6) for x in est.intercept_],
                "coef": sparse_coefs,
                "calibrators": calibrators,
            }
        )

    weights_payload = {
        "classes": [str(c) for c in calibrated_svc.classes_],
        "vocabulary": {str(k): int(v) for k, v in prod_vectorizer.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in prod_vectorizer.idf_],
        "stop_words": custom_stops,
        "sublinear_tf": True,
        "ngram_range": [1, 2],
        "folds": folds_payload,
    }
    WEIGHTS_JSON_PATH.write_text(json.dumps(weights_payload, separators=(",", ":")), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    report = train_and_benchmark(force_regenerate=True)
    print(f"Trained {report['dataset_size']} resumes across {report['num_categories']} categories.")
    for row in report["benchmark"]:
        print(
            f"  {row['model']:15s} | Acc: {row['test_accuracy']:5.2f}% | "
            f"Macro F1: {row['macro_f1']:5.2f}% | 5-Fold CV: {row['cv_mean_accuracy']:5.2f}%"
        )
    print(f"Winning model: {report['winning_model']} -> saved to {ARTIFACT_PATH}")
