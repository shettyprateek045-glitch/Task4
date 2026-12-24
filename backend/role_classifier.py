"""ML Job Category Classifier and Role Recommender.

Loads the trained TF-IDF + Calibrated LinearSVC model—preferring local sklearn/joblib
when available and falling back seamlessly to pure-Python inference over
`models/classifier_weights.json` (zero numpy/scipy/sklearn dependencies required).
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from typing import Any

from backend.domain_catalog import (
    ARTIFACT_PATH,
    CATEGORY_BLUEPRINTS,
    METRICS_PATH,
    WEIGHTS_JSON_PATH,
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"mode": None, "artifact": None, "weights": None, "metrics": None}

_ROLE_TITLES: dict[str, list[str]] = {
    bp.name: list(bp.titles) for bp in CATEGORY_BLUEPRINTS
}
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _pure_python_predict_proba(text: str, weights: dict[str, Any]) -> tuple[list[str], list[float]]:
    """Exact pure-Python implementation of TfidfVectorizer(sublinear_tf, 1-2 ngrams) + Calibrated LinearSVC."""
    vocab: dict[str, int] = weights["vocabulary"]
    idf: list[float] = weights["idf"]
    stop_words = set(weights.get("stop_words", []))
    classes: list[str] = weights["classes"]
    folds: list[dict[str, Any]] = weights["folds"]

    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in stop_words]
    ngrams: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        ngrams.append(f"{tokens[i]} {tokens[i + 1]}")

    counts = Counter(ngrams)
    tfidf_vec: dict[int, float] = {}
    sq_norm = 0.0
    for term, cnt in counts.items():
        idx = vocab.get(term)
        if idx is None:
            continue
        tf = 1.0 + math.log(cnt) if weights.get("sublinear_tf", True) else float(cnt)
        val = tf * idf[idx]
        tfidf_vec[idx] = val
        sq_norm += val * val

    n_classes = len(classes)
    if sq_norm == 0.0:
        return classes, [1.0 / n_classes] * n_classes

    inv_norm = 1.0 / math.sqrt(sq_norm)
    normed_vec = {str(idx): val * inv_norm for idx, val in tfidf_vec.items()}

    avg_probs = [0.0] * n_classes
    for fold in folds:
        fold_probs: list[float] = []
        intercepts = fold["intercept"]
        coefs = fold["coef"]
        calibrators = fold["calibrators"]
        for c_idx in range(n_classes):
            score = float(intercepts[c_idx])
            row_coef = coefs[c_idx]
            for idx_str, val in normed_vec.items():
                w = row_coef.get(idx_str)
                if w is not None:
                    score += w * val
            a = calibrators[c_idx]["a"]
            b = calibrators[c_idx]["b"]
            # Sigmoid calibration: p = 1 / (1 + exp(a * decision + b))
            exponent = max(-60.0, min(60.0, a * score + b))
            p = 1.0 / (1.0 + math.exp(exponent))
            fold_probs.append(p)
        total = sum(fold_probs) or 1.0
        for c_idx in range(n_classes):
            avg_probs[c_idx] += (fold_probs[c_idx] / total) / len(folds)

    return classes, avg_probs


def _ensure_loaded() -> tuple[str, Any, dict[str, Any]]:
    """Load sklearn artifact when available, else pure-Python JSON weights."""
    with _LOCK:
        if _CACHE["mode"] is not None:
            model_obj = _CACHE["artifact"] if _CACHE["mode"] == "sklearn" else _CACHE["weights"]
            return _CACHE["mode"], model_obj, _CACHE["metrics"]

        metrics: dict[str, Any] | None = None
        if METRICS_PATH.exists():
            try:
                metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            except Exception:
                metrics = None

        # Try local scikit-learn artifact first
        try:
            import joblib
            import sklearn

            if ARTIFACT_PATH.exists() and metrics is not None:
                loaded = joblib.load(ARTIFACT_PATH)
                saved_ver = loaded.get("sklearn_version") if isinstance(loaded, dict) else None
                if not saved_ver or saved_ver == sklearn.__version__:
                    _CACHE["mode"] = "sklearn"
                    _CACHE["artifact"] = loaded
                    _CACHE["metrics"] = metrics
                    return "sklearn", loaded, metrics
        except Exception:
            pass

        # Pure-Python JSON weights fallback (cloud / zero-sklearn environments)
        if WEIGHTS_JSON_PATH.exists() and metrics is not None:
            weights = json.loads(WEIGHTS_JSON_PATH.read_text(encoding="utf-8"))
            _CACHE["mode"] = "pure_python"
            _CACHE["weights"] = weights
            _CACHE["metrics"] = metrics
            return "pure_python", weights, metrics

        # Last resort: full retrain if sklearn is installed locally
        import joblib
        from backend.train_classifier import train_and_benchmark

        metrics = train_and_benchmark(force_regenerate=False)
        loaded = joblib.load(ARTIFACT_PATH)
        _CACHE["mode"] = "sklearn"
        _CACHE["artifact"] = loaded
        _CACHE["metrics"] = metrics
        return "sklearn", loaded, metrics


def get_classifier_metrics() -> dict[str, Any]:
    """Return the saved model comparison benchmark metrics (LinearSVC vs RF vs KNN)."""
    _, _, metrics = _ensure_loaded()
    return metrics


def retrain_classifier() -> dict[str, Any]:
    """Force re-training when sklearn is installed, else return saved benchmark metrics."""
    try:
        import joblib
        from backend.train_classifier import train_and_benchmark

        metrics = train_and_benchmark(force_regenerate=True)
        loaded = joblib.load(ARTIFACT_PATH)
        with _LOCK:
            _CACHE["mode"] = "sklearn"
            _CACHE["artifact"] = loaded
            _CACHE["metrics"] = metrics
        return metrics
    except ImportError:
        return get_classifier_metrics()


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

    mode, model_obj, metrics = _ensure_loaded()

    enriched_text = clean_text
    if extracted_skills:
        enriched_text = f"{clean_text}\nSkills: {' '.join(extracted_skills)}"

    if mode == "sklearn":
        vectorizer = model_obj["vectorizer"]
        classifier = model_obj["classifier"]
        classes = [str(c) for c in classifier.classes_]
        vec = vectorizer.transform([enriched_text])
        probs = [float(p) for p in classifier.predict_proba(vec)[0]]
    else:
        classes, probs = _pure_python_predict_proba(enriched_text, model_obj)

    ranked_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top_categories = []
    for idx in ranked_indices[: max(top_k, 3)]:
        cat = classes[idx]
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
