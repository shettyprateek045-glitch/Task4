"""ML Job Category Classifier and Role Recommender.

Loads the trained TF-IDF + Calibrated LinearSVC artifact (auto-training if missing)
to predict the candidate's primary job category, confidence distribution, and
recommended suitable job roles based on both ML classification and extracted skills.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.train_classifier import (
    ARTIFACT_PATH,
    CATEGORY_BLUEPRINTS,
    METRICS_PATH,
    train_and_benchmark,
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"artifact": None, "metrics": None}

# Map category names to concrete job title recommendations
_ROLE_TITLES: dict[str, list[str]] = {
    bp.name: list(bp.titles) for bp in CATEGORY_BLUEPRINTS
}


def _ensure_loaded() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the persisted classifier artifact and benchmark metrics (retraining cleanly on version mismatch)."""
    with _LOCK:
        if _CACHE["artifact"] is None or _CACHE["metrics"] is None:
            artifact = None
            metrics = None
            if ARTIFACT_PATH.exists() and METRICS_PATH.exists():
                try:
                    import sklearn

                    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                    loaded = joblib.load(ARTIFACT_PATH)
                    saved_ver = loaded.get("sklearn_version") if isinstance(loaded, dict) else None
                    if saved_ver and saved_ver != sklearn.__version__:
                        raise ValueError("sklearn version changed; retraining cleanly")
                    artifact = loaded
                except Exception:
                    artifact = None
                    metrics = None
            if artifact is None or metrics is None:
                metrics = train_and_benchmark(force_regenerate=False)
                artifact = joblib.load(ARTIFACT_PATH)
            _CACHE["artifact"] = artifact
            _CACHE["metrics"] = metrics
        return _CACHE["artifact"], _CACHE["metrics"]


def get_classifier_metrics() -> dict[str, Any]:
    """Return the saved model comparison benchmark metrics (LinearSVC vs RF vs KNN)."""
    _, metrics = _ensure_loaded()
    return metrics


def retrain_classifier() -> dict[str, Any]:
    """Force re-training and reload the in-memory cache."""
    metrics = train_and_benchmark(force_regenerate=True)
    with _LOCK:
        _CACHE["artifact"] = joblib.load(ARTIFACT_PATH)
        _CACHE["metrics"] = metrics
    return metrics


def predict_job_category(
    resume_text: str,
    extracted_skills: list[str] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Predict the best-fitting job category and top recommended roles for a resume."""
    clean_text = (resume_text or "").strip()
    if not clean_text or len(clean_text.split()) < 4:
        return {
            "predicted_category": "Insufficient Text",
            "confidence": 0.0,
            "top_categories": [],
            "recommended_roles": [],
            "model_name": "Calibrated LinearSVC (TF-IDF)",
        }

    artifact, metrics = _ensure_loaded()
    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]
    classes = list(classifier.classes_)

    enriched_text = clean_text
    if extracted_skills:
        enriched_text = f"{clean_text}\nSkills: {' '.join(extracted_skills)}"

    vec = vectorizer.transform([enriched_text])
    probs = classifier.predict_proba(vec)[0]

    ranked_indices = np.argsort(probs)[::-1]
    top_categories = []
    for idx in ranked_indices[: max(top_k, 3)]:
        cat = str(classes[idx])
        prob = round(float(probs[idx]) * 100, 1)
        top_categories.append(
            {
                "category": cat,
                "confidence": prob,
                "suggested_titles": _ROLE_TITLES.get(cat, [])[:3],
            }
        )

    best = top_categories[0]
    recommended_roles: list[dict[str, Any]] = []
    skill_set = {s.lower() for s in (extracted_skills or [])}

    for rank_item in top_categories[:top_k]:
        cat = rank_item["category"]
        bp = next((b for b in CATEGORY_BLUEPRINTS if b.name == cat), None)
        matching_domain_skills: list[str] = []
        if bp and skill_set:
            domain_pool = list(bp.core_skills) + list(bp.secondary_skills) + list(bp.tools)
            matching_domain_skills = [
                s for s in domain_pool if s.lower() in skill_set
            ][:6]
        recommended_roles.append(
            {
                "category": cat,
                "fit_score": rank_item["confidence"],
                "titles": _ROLE_TITLES.get(cat, [cat])[:3],
                "matching_domain_skills": matching_domain_skills,
            }
        )

    return {
        "predicted_category": best["category"],
        "confidence": best["confidence"],
        "top_categories": top_categories,
        "recommended_roles": recommended_roles,
        "model_name": f"{metrics.get('winning_model', 'LinearSVC')} (TF-IDF)",
        "benchmark_accuracy": metrics.get("benchmark", [{}])[0].get("test_accuracy"),
    }
