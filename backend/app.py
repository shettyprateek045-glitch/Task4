"""Flask web application server for the AI Resume and Job Matcher.

Serves the frontend UI and provides REST endpoints for resume parsing (with OCR),
ML job category prediction, hybrid semantic JD matching, multi-JD batch comparison,
grounded LLM coaching, SQLite history, model benchmarks, and report exports.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
_VENDOR_LIB = BASE_DIR / "lib"
if _VENDOR_LIB.exists() and str(_VENDOR_LIB) not in sys.path:
    sys.path.insert(0, str(_VENDOR_LIB))

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

from backend.ai_handler import detect_provider_config, generate_ai_insights
from backend.database import (
    delete_analysis,
    get_analysis_by_id,
    init_db,
    list_analyses,
    save_analysis,
)
from backend.job_parser import JobParseError, parse_job_description
from backend.matcher import _SEMANTIC_ENGINE, compute_match
from backend.report_generator import (
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
    generate_pdf_report,
)
from backend.resume_parser import ResumeParseError, parse_resume_file, parse_resume_text
from backend.role_classifier import (
    get_classifier_metrics,
    predict_job_category,
    retrain_classifier,
)

BASE_DIR_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR_ROOT / "frontend"
SAMPLE_RESUMES_DIR = BASE_DIR_ROOT / "data" / "sample_resumes"
SAMPLE_JOBS_DIR = BASE_DIR_ROOT / "data" / "job_descriptions"

load_dotenv(BASE_DIR_ROOT / ".env", override=False)


def create_app() -> Flask:
    """Application factory creating and configuring the Flask server."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit
    CORS(app)
    init_db()

    @app.errorhandler(413)
    def handle_too_large(_err: Any) -> tuple[Response, int]:
        return jsonify({"error": "Uploaded file exceeds the 12 MB size limit."}), 413

    @app.get("/")
    def index() -> Response:
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @app.get("/api/health")
    def health() -> Response:
        llm_cfg = detect_provider_config()
        metrics = get_classifier_metrics()
        sample_resumes = (
            sorted(p.name for p in SAMPLE_RESUMES_DIR.iterdir() if p.is_file())
            if SAMPLE_RESUMES_DIR.exists()
            else []
        )
        sample_jobs = (
            sorted(p.name for p in SAMPLE_JOBS_DIR.iterdir() if p.is_file())
            if SAMPLE_JOBS_DIR.exists()
            else []
        )
        return jsonify(
            {
                "status": "ok",
                "semantic_backend": _SEMANTIC_ENGINE.get_backend_name(),
                "classifier_model": metrics.get("winning_model", "LinearSVC"),
                "classifier_accuracy": metrics.get("benchmark", [{}])[0].get("test_accuracy"),
                "llm": {
                    "configured": llm_cfg["has_key"],
                    "provider": llm_cfg["provider"],
                    "model": llm_cfg["model"],
                },
                "samples": {
                    "resumes": sample_resumes,
                    "jobs": sample_jobs,
                },
            }
        )

    @app.get("/api/samples")
    def get_samples() -> Response:
        resumes: list[dict[str, str]] = []
        if SAMPLE_RESUMES_DIR.exists():
            for p in sorted(SAMPLE_RESUMES_DIR.iterdir()):
                if p.is_file():
                    resumes.append({"filename": p.name, "type": p.suffix.lstrip(".").upper()})

        jobs: list[dict[str, str]] = []
        if SAMPLE_JOBS_DIR.exists():
            for p in sorted(SAMPLE_JOBS_DIR.iterdir()):
                if p.is_file():
                    content = p.read_text(encoding="utf-8", errors="replace")
                    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), p.stem)
                    jobs.append(
                        {
                            "filename": p.name,
                            "title": first_line[:80],
                            "content": content,
                        }
                    )
        return jsonify({"resumes": resumes, "jobs": jobs})

    @app.post("/api/samples/resume/<path:filename>")
    def load_sample_resume(filename: str) -> tuple[Response, int] | Response:
        safe_name = Path(filename).name
        target = SAMPLE_RESUMES_DIR / safe_name
        if not target.exists() or not target.is_file():
            return jsonify({"error": f"Sample resume '{safe_name}' not found."}), 404
        try:
            profile = parse_resume_file(safe_name, target.read_bytes())
            role_pred = predict_job_category(profile["raw_text"], profile["all_skills"])
            return jsonify({"resume": profile, "role_prediction": role_pred})
        except ResumeParseError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/model-benchmark")
    def model_benchmark() -> Response:
        return jsonify(get_classifier_metrics())

    @app.post("/api/model-benchmark/retrain")
    def model_retrain() -> Response:
        return jsonify(retrain_classifier())

    @app.post("/api/parse-resume")
    def api_parse_resume() -> tuple[Response, int] | Response:
        try:
            if "file" in request.files:
                uploaded = request.files["file"]
                filename = uploaded.filename or "resume"
                file_bytes = uploaded.read()
                profile = parse_resume_file(filename, file_bytes)
            else:
                body = request.get_json(silent=True) or {}
                raw_text = str(body.get("resume_text", "")).strip()
                filename = str(body.get("filename", "pasted_resume.txt")).strip() or "pasted_resume.txt"
                profile = parse_resume_text(raw_text, filename=filename)

            role_pred = predict_job_category(profile["raw_text"], profile["all_skills"])
            return jsonify({"resume": profile, "role_prediction": role_pred})
        except ResumeParseError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Unexpected resume parsing error: {exc}"}), 500

    def _resolve_resume_from_request() -> dict[str, Any]:
        """Accept uploaded file, pre-parsed profile JSON, or raw resume text."""
        if "file" in request.files:
            uploaded = request.files["file"]
            return parse_resume_file(uploaded.filename or "resume", uploaded.read())

        body = request.get_json(silent=True) or {}
        if isinstance(body.get("resume_profile"), dict) and body["resume_profile"].get("raw_text"):
            return body["resume_profile"]

        raw_text = str(body.get("resume_text") or request.form.get("resume_text") or "").strip()
        filename = str(body.get("filename") or request.form.get("filename") or "pasted_resume.txt")
        if raw_text:
            return parse_resume_text(raw_text, filename=filename)

        sample_name = str(body.get("sample_resume") or request.form.get("sample_resume") or "").strip()
        if sample_name:
            target = SAMPLE_RESUMES_DIR / Path(sample_name).name
            if not target.exists():
                raise ResumeParseError(f"Sample resume '{sample_name}' not found.")
            return parse_resume_file(target.name, target.read_bytes())

        raise ResumeParseError("No resume provided. Please upload a PDF/DOCX file or paste resume text.")

    @app.post("/api/analyze")
    def api_analyze() -> tuple[Response, int] | Response:
        try:
            resume_profile = _resolve_resume_from_request()
            body = request.get_json(silent=True) or {}
            jd_text = str(body.get("job_description") or request.form.get("job_description") or "").strip()
            jd_title = str(body.get("job_title") or request.form.get("job_title") or "").strip() or None
            weights = body.get("weights") if isinstance(body.get("weights"), dict) else None
            skip_llm = bool(body.get("skip_llm", False))
            api_key = body.get("api_key")
            provider = body.get("provider")
            model = body.get("model")

            job_profile = parse_job_description(jd_text, title_override=jd_title)
            role_prediction = predict_job_category(
                resume_profile["raw_text"], resume_profile.get("all_skills", [])
            )
            match_result = compute_match(resume_profile, job_profile, weights=weights)
            ai_insights = generate_ai_insights(
                resume_profile,
                job_profile,
                match_result,
                api_key_override=api_key,
                provider_override=provider,
                model_override=model,
                skip_llm=skip_llm,
            )

            result = {
                "resume": resume_profile,
                "job": job_profile,
                "role_prediction": role_prediction,
                "match": match_result,
                "ai_insights": ai_insights,
            }
            history_id = save_analysis(result, mode="single")
            result["history_id"] = history_id
            return jsonify(result)
        except (ResumeParseError, JobParseError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Analysis failed: {exc}"}), 500

    @app.post("/api/compare-multiple")
    def api_compare_multiple() -> tuple[Response, int] | Response:
        try:
            resume_profile = _resolve_resume_from_request()
            body = request.get_json(silent=True) or {}
            jobs_input = body.get("jobs") or []
            if not isinstance(jobs_input, list) or not jobs_input:
                raise JobParseError("Provide at least one job description in 'jobs' list.")
            if len(jobs_input) > 10:
                raise JobParseError("Batch comparison supports up to 10 job descriptions at once.")

            weights = body.get("weights") if isinstance(body.get("weights"), dict) else None
            skip_llm = bool(body.get("skip_llm", False))
            role_prediction = predict_job_category(
                resume_profile["raw_text"], resume_profile.get("all_skills", [])
            )

            comparisons: list[dict[str, Any]] = []
            parsed_jobs: list[dict[str, Any]] = []
            for idx, item in enumerate(jobs_input, 1):
                if isinstance(item, str):
                    desc = item
                    title = None
                elif isinstance(item, dict):
                    desc = str(item.get("description", ""))
                    title = str(item.get("title", "")).strip() or None
                else:
                    continue
                jp = parse_job_description(desc, title_override=title or None)
                match_res = compute_match(resume_profile, jp, weights=weights)
                match_res["job_index"] = idx
                comparisons.append(match_res)
                parsed_jobs.append(jp)

            if not comparisons:
                raise JobParseError("No valid job descriptions supplied.")

            # Rank from highest compatibility score to lowest
            paired = sorted(
                zip(comparisons, parsed_jobs),
                key=lambda pair: pair[0]["overall_score"],
                reverse=True,
            )
            ranked_comparisons = [p[0] for p in paired]
            top_job_profile = paired[0][1]
            top_match = ranked_comparisons[0]

            # Generate grounded AI coaching for the best-fitting job
            top_ai = generate_ai_insights(
                resume_profile,
                top_job_profile,
                top_match,
                api_key_override=body.get("api_key"),
                provider_override=body.get("provider"),
                model_override=body.get("model"),
                skip_llm=skip_llm,
            )

            payload = {
                "resume": resume_profile,
                "role_prediction": role_prediction,
                "comparisons": ranked_comparisons,
                "top_job_ai_insights": top_ai,
            }
            history_id = save_analysis(payload, mode="multi")
            payload["history_id"] = history_id
            return jsonify(payload)
        except (ResumeParseError, JobParseError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Multi-JD comparison failed: {exc}"}), 500

    @app.post("/api/bulk-screen")
    def api_bulk_screen() -> tuple[Response, int] | Response:
        """Recruiter Bulk Screening: rank many candidate resumes against 1 target JD."""
        try:
            body = request.get_json(silent=True) or {}
            jd_text = str(body.get("job_description") or request.form.get("job_description") or "").strip()
            jd_title = str(body.get("job_title") or request.form.get("job_title") or "").strip() or None
            job_profile = parse_job_description(jd_text, title_override=jd_title)

            candidate_profiles: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []

            # 1. Uploaded files via multipart/form-data
            for f in request.files.getlist("files"):
                fname = f.filename or "resume"
                try:
                    candidate_profiles.append(parse_resume_file(fname, f.read()))
                except ResumeParseError as exc:
                    errors.append({"filename": fname, "error": str(exc)})

            # 2. Optional bundled sample resumes
            include_samples = bool(body.get("include_samples")) or (
                str(request.form.get("include_samples", "")).lower() == "true"
            )
            sample_names = body.get("sample_filenames") or []
            if include_samples and SAMPLE_RESUMES_DIR.exists():
                sample_names = [p.name for p in sorted(SAMPLE_RESUMES_DIR.iterdir()) if p.is_file()]

            for sname in sample_names:
                safe = Path(str(sname)).name
                target = SAMPLE_RESUMES_DIR / safe
                if target.exists() and target.is_file():
                    try:
                        candidate_profiles.append(parse_resume_file(safe, target.read_bytes()))
                    except ResumeParseError as exc:
                        errors.append({"filename": safe, "error": str(exc)})

            if not candidate_profiles and not errors:
                raise ResumeParseError("Please upload one or more resumes or choose 'Screen All Sample Resumes'.")

            screened: list[dict[str, Any]] = []
            for prof in candidate_profiles:
                role_pred = predict_job_category(prof["raw_text"], prof.get("all_skills", []))
                match_res = compute_match(prof, job_profile)
                integrity = prof.get("integrity_audit") or {}
                ats_audit = prof.get("ats_audit") or {}

                # Priority bucket: authentic candidates sorted by score first; tampered quarantined after
                is_quarantined = bool(match_res.get("shortlist_blocked"))
                if is_quarantined:
                    bucket = "Quarantined (Fake / Tampered)"
                elif match_res["overall_score"] >= 75.0:
                    bucket = "Shortlisted"
                elif match_res["overall_score"] >= 48.0:
                    bucket = "Review Queue"
                else:
                    bucket = "Low Fit"

                screened.append(
                    {
                        "filename": prof["filename"],
                        "candidate_name": prof.get("contact", {}).get("name", "Candidate"),
                        "predicted_category": role_pred.get("predicted_category", "General"),
                        "years_experience": prof.get("total_years_experience", 0.0),
                        "highest_degree": prof.get("highest_degree_level", "unknown"),
                        "overall_score": match_res["overall_score"],
                        "verdict": match_res["verdict"],
                        "verdict_tier": match_res["verdict_tier"],
                        "bucket": bucket,
                        "shortlist_blocked": is_quarantined,
                        "authenticity_score": integrity.get("authenticity_score", 100),
                        "authenticity_verdict": integrity.get("authenticity_verdict", "Verified Authentic"),
                        "ats_readiness_score": ats_audit.get("ats_readiness_score", 100),
                        "matched_skills": match_res["skills_breakdown"]["matched_required"],
                        "missing_skills": match_res["skills_breakdown"]["missing_required"],
                        "flags": integrity.get("flags", []),
                        "resume_profile": prof,
                        "role_prediction": role_pred,
                        "match": match_res,
                    }
                )

            # Sort authentic candidates first (highest score), then quarantined/tampered candidates
            screened.sort(key=lambda c: (not c["shortlist_blocked"], c["overall_score"]), reverse=True)

            shortlisted_count = sum(1 for c in screened if c["bucket"] == "Shortlisted")
            quarantined_count = sum(1 for c in screened if c["shortlist_blocked"])
            review_count = len(screened) - shortlisted_count - quarantined_count

            return jsonify(
                {
                    "job": job_profile,
                    "summary": {
                        "total_screened": len(screened),
                        "shortlisted": shortlisted_count,
                        "review_or_low": review_count,
                        "quarantined_fake": quarantined_count,
                        "parse_errors": len(errors),
                        "estimated_minutes_saved": len(screened) * 2,
                    },
                    "candidates": screened,
                    "errors": errors,
                }
            )
        except (ResumeParseError, JobParseError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": f"Bulk screening failed: {exc}"}), 500

    @app.post("/api/export-report")
    def api_export_report() -> tuple[Response, int] | Response:
        body = request.get_json(silent=True) or {}
        report = body.get("report")
        fmt = str(body.get("format", "md")).strip().lower()
        if not isinstance(report, dict) or not report.get("match"):
            return jsonify({"error": "Invalid analysis payload provided for export."}), 400

        safe_title = "".join(
            c if c.isalnum() or c in ("-", "_") else "_"
            for c in str(report.get("match", {}).get("job_title", "match_report"))
        ).strip("_")[:40] or "match_report"

        if fmt == "md":
            content = generate_markdown_report(report)
            return Response(
                content,
                mimetype="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_title}_report.md"'},
            )
        if fmt == "html":
            content = generate_html_report(report)
            return Response(
                content,
                mimetype="text/html; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_title}_report.html"'},
            )
        if fmt == "json":
            content = generate_json_report(report)
            return Response(
                content,
                mimetype="application/json; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_title}_report.json"'},
            )
        if fmt == "pdf":
            pdf_bytes = generate_pdf_report(report)
            return Response(
                pdf_bytes,
                mimetype="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{safe_title}_report.pdf"'},
            )
        return jsonify({"error": f"Unsupported export format '{fmt}'."}), 400

    @app.get("/api/history")
    def api_history_list() -> Response:
        return jsonify({"items": list_analyses(limit=30)})

    @app.get("/api/history/<int:analysis_id>")
    def api_history_get(analysis_id: int) -> tuple[Response, int] | Response:
        item = get_analysis_by_id(analysis_id)
        if not item:
            return jsonify({"error": "Analysis record not found."}), 404
        return jsonify(item)

    @app.delete("/api/history/<int:analysis_id>")
    def api_history_delete(analysis_id: int) -> tuple[Response, int] | Response:
        deleted = delete_analysis(analysis_id)
        if not deleted:
            return jsonify({"error": "Analysis record not found."}), 404
        return jsonify({"deleted": True, "id": analysis_id})

    return app


app = create_app()

if __name__ == "__main__":
    import socket

    catalyst_port = os.getenv("X_ZOHO_CATALYST_LISTEN_PORT", "").strip()
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    if catalyst_port:
        bind_host = "0.0.0.0"
        chosen_port = int(catalyst_port)
        print(f"Starting TalentPulse AI (Catalyst AppSail) on {bind_host}:{chosen_port}", flush=True)
        from waitress import serve

        serve(app, host=bind_host, port=chosen_port)
    else:
        preferred_port = int(os.getenv("PORT", "8000"))
        bind_host = os.getenv("HOST", "127.0.0.1")
        chosen_port = preferred_port
        for candidate in (preferred_port, 8000, 8080, 5050, 5055):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                try:
                    sock.bind((bind_host, candidate))
                    chosen_port = candidate
                    break
                except OSError:
                    continue

        print(f"Starting TalentPulse AI at http://{bind_host}:{chosen_port}", flush=True)
        app.run(host=bind_host, port=chosen_port, debug=debug, threaded=True)
