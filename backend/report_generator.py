"""Exportable matching report generators (Markdown, HTML, JSON, and ReportLab PDF)."""

from __future__ import annotations

import html
import io
import json
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_markdown_report(analysis: dict[str, Any]) -> str:
    """Render a clean, shareable Markdown matching report."""
    resume = analysis.get("resume", {})
    contact = resume.get("contact", {})
    role_pred = analysis.get("role_prediction", {})
    match = analysis.get("match", {})
    sb = match.get("skills_breakdown", {})
    ai = analysis.get("ai_insights", {})
    exp = match.get("experience_alignment", {})
    edu = match.get("education_alignment", {})
    sub = match.get("sub_scores", {})
    sem = match.get("semantic_details", {})
    integrity = resume.get("integrity_audit") or {}

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    related_str = (
        ", ".join(
            f"{r['required_skill']} (via {', '.join(r['candidate_related'])})"
            for r in sb.get("related_required", [])
        )
        or "None"
    )
    lines = [
        f"# AI Resume & Job Match Report — {match.get('job_title', 'Target Role')}",
        "",
        f"- **Generated:** {now_str}",
        f"- **Candidate:** {contact.get('name', 'Candidate')} ({resume.get('filename', 'resume')})",
        f"- **Predicted Role Category:** {role_pred.get('predicted_category', 'N/A')} ({role_pred.get('confidence', 0)}% confidence)",
        f"- **Overall Compatibility Score:** **{match.get('overall_score', 0)}% — {match.get('verdict', 'N/A')}**",
        f"- **ATS Integrity & Authenticity:** **{integrity.get('authenticity_verdict', 'Verified Authentic')}** ({integrity.get('authenticity_score', 100)}/100)",
        "",
        "## Score Breakdown",
        "| Criterion | Weight | Score | Details |",
        "|---|---:|---:|---|",
        f"| Skills Coverage | {match.get('weights', {}).get('skills', 45)}% | {sub.get('skills', 0)}% | {len(sb.get('matched_required', []))} exact, {len(sb.get('related_required', []))} transferable, {len(sb.get('missing_required', []))} missing |",
        f"| Semantic Similarity | {match.get('weights', {}).get('semantic', 25)}% | {sub.get('semantic', 0)}% | {sem.get('backend', 'NLP')} (cosine {sem.get('blended_cosine', 0)}) |",
        f"| Experience Alignment | {match.get('weights', {}).get('experience', 15)}% | {sub.get('experience', 0)}% | {exp.get('status', '')} |",
        f"| Education & Certs | {match.get('weights', {}).get('education', 15)}% | {sub.get('education', 0)}% | {edu.get('status', '')} |",
        "",
        "## Skill Gap Analysis",
        f"- **Matched Required Skills:** {', '.join(sb.get('matched_required', [])) or 'None'}",
        f"- **Transferable / Related Skills:** {related_str}",
        f"- **Missing Required Skills:** {', '.join(sb.get('missing_required', [])) or 'None'}",
        f"- **Missing Preferred Skills:** {', '.join(sb.get('missing_preferred', [])) or 'None'}",
        "",
        "## Executive Summary & Strengths",
        ai.get("executive_summary", ""),
        "",
        "### Key Strengths",
    ]
    for s in ai.get("candidate_strengths", []):
        lines.append(f"- {s}")

    lines.extend(["", "### Skill Gaps & Priority Recommendations"])
    for g in ai.get("skill_gaps_analysis", []):
        lines.append(f"- {g}")

    lines.extend(["", "### Resume Improvement Suggestions"])
    for idx, item in enumerate(ai.get("resume_improvement_suggestions", []), 1):
        if isinstance(item, dict):
            lines.append(f"{idx}. **{item.get('area', 'Recommendation')}:** {item.get('suggestion', '')}")
            if item.get("example_rewrite"):
                lines.append(f"   - *Suggested Bullet:* `{item['example_rewrite']}`")
        else:
            lines.append(f"{idx}. {item}")

    if integrity.get("flags") or integrity.get("hidden_items"):
        lines.extend(["", "## ATS Integrity & Fraud Forensics"])
        for flag in integrity.get("flags", []):
            lines.append(f"- **[{flag.get('severity', 'flag').upper()}] {flag.get('category')}:** {flag.get('detail')}")
        for item in integrity.get("hidden_items", []):
            lines.append(f"- **Hidden Text (Page {item.get('page')}, {item.get('reason')}):** `{item.get('text')}`")

    if ai.get("ats_keywords_to_add"):
        lines.extend(["", f"**Recommended ATS Keywords:** {', '.join(ai['ats_keywords_to_add'])}"])

    if ai.get("interview_prep_questions"):
        lines.extend(["", "### Interview Preparation Focus"])
        for q in ai["interview_prep_questions"]:
            lines.append(f"- {q}")

    return "\n".join(lines)


def generate_html_report(analysis: dict[str, Any]) -> str:
    """Render a standalone styled HTML matching report."""
    resume = analysis.get("resume", {})
    contact = resume.get("contact", {})
    match = analysis.get("match", {})
    sb = match.get("skills_breakdown", {})
    ai = analysis.get("ai_insights", {})
    sub = match.get("sub_scores", {})
    role_pred = analysis.get("role_prediction", {})

    verdict = match.get("verdict", "Partial Match")
    verdict_color = "#dc2626" if "Fake" in verdict or "Weak" in verdict else ("#10b981" if "Strong" in verdict else "#f59e0b")
    integrity = resume.get("integrity_audit") or {}

    def esc(val: Any) -> str:
        return html.escape(str(val or ""))

    def pills(items: list[str], bg: str, fg: str) -> str:
        if not items:
            return '<span style="color:#64748b;font-size:13px;">None detected</span>'
        return "".join(
            f'<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:{bg};color:{fg};font-size:12px;font-weight:600;margin:3px;">{esc(i)}</span>'
            for i in items
        )

    strengths_li = "".join(f"<li>{esc(s)}</li>" for s in ai.get("candidate_strengths", []))
    gaps_li = "".join(f"<li>{esc(g)}</li>" for g in ai.get("skill_gaps_analysis", []))
    suggestions_li = ""
    for item in ai.get("resume_improvement_suggestions", []):
        if isinstance(item, dict):
            rw = f"<div style='margin-top:4px;color:#0f766e;font-style:italic;'>Suggested rewrite: {esc(item.get('example_rewrite'))}</div>" if item.get("example_rewrite") else ""
            suggestions_li += f"<li><strong>{esc(item.get('area', 'Tip'))}:</strong> {esc(item.get('suggestion', ''))}{rw}</li>"
        else:
            suggestions_li += f"<li>{esc(item)}</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Resume Match Report — {esc(match.get('job_title'))}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:32px; }}
  .wrap {{ max-width:900px; margin:0 auto; background:#ffffff; border-radius:16px; box-shadow:0 8px 30px rgba(15,23,42,.08); padding:32px; }}
  .header {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #e2e8f0; padding-bottom:20px; margin-bottom:24px; }}
  .badge {{ padding:8px 16px; border-radius:999px; font-weight:700; color:#fff; background:{verdict_color}; }}
  .grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin:20px 0; }}
  .card {{ background:#f1f5f9; padding:14px; border-radius:10px; }}
  .card .num {{ font-size:24px; font-weight:700; color:#0f172a; }}
  h2 {{ font-size:18px; margin-top:24px; border-left:4px solid #4f46e5; padding-left:10px; }}
  ul {{ line-height:1.65; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div style="font-size:12px;text-transform:uppercase;color:#64748b;letter-spacing:.08em;">AI Resume & Job Matcher Report</div>
      <h1 style="margin:6px 0 4px;">{esc(match.get('job_title'))}</h1>
      <div style="color:#475569;font-size:14px;">Candidate: <strong>{esc(contact.get('name', 'Candidate'))}</strong> · File: {esc(resume.get('filename'))} · Predicted Role: {esc(role_pred.get('predicted_category'))}</div>
    </div>
    <div style="text-align:right;">
      <div style="font-size:36px;font-weight:800;">{esc(match.get('overall_score'))}%</div>
      <span class="badge">{esc(verdict)}</span>
    </div>
  </div>
  <div class="grid">
    <div class="card"><div style="font-size:12px;color:#475569;">Skills Match</div><div class="num">{esc(sub.get('skills'))}%</div></div>
    <div class="card"><div style="font-size:12px;color:#475569;">Semantic Fit</div><div class="num">{esc(sub.get('semantic'))}%</div></div>
    <div class="card"><div style="font-size:12px;color:#475569;">Experience</div><div class="num">{esc(sub.get('experience'))}%</div></div>
    <div class="card"><div style="font-size:12px;color:#475569;">Education</div><div class="num">{esc(sub.get('education'))}%</div></div>
  </div>
  <h2>Executive Assessment</h2>
  <p style="line-height:1.6;">{esc(ai.get('executive_summary'))}</p>
  {f"<h2>ATS Authenticity & Integrity Audit ({esc(integrity.get('authenticity_score', 100))}/100 — {esc(integrity.get('authenticity_verdict', 'Verified'))})</h2><ul>" + "".join(f"<li><strong>{esc(fl.get('category'))}:</strong> {esc(fl.get('detail'))}</li>" for fl in integrity.get('flags', [])) + "</ul>" if integrity.get("flags") else ""}
  <h2>Skills Breakdown</h2>
  <p><strong>Matched Required:</strong><br>{pills(sb.get('matched_required', []), '#dcfce7', '#166534')}</p>
  <p><strong>Missing Required:</strong><br>{pills(sb.get('missing_required', []), '#fee2e2', '#991b1b')}</p>
  <p><strong>Missing Preferred:</strong><br>{pills(sb.get('missing_preferred', []), '#fef3c7', '#92400e')}</p>
  <h2>Candidate Strengths</h2>
  <ul>{strengths_li}</ul>
  <h2>Skill Gaps</h2>
  <ul>{gaps_li}</ul>
  <h2>Actionable Resume Improvements</h2>
  <ul>{suggestions_li}</ul>
</div>
</body>
</html>"""


def generate_pdf_report(analysis: dict[str, Any]) -> bytes:
    """Render a professional multi-section PDF report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1e1b4b"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#312e81"), spaceBefore=12, spaceAfter=5
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1e293b")
    )

    resume = analysis.get("resume", {})
    contact = resume.get("contact", {})
    role_pred = analysis.get("role_prediction", {})
    match = analysis.get("match", {})
    sb = match.get("skills_breakdown", {})
    sub = match.get("sub_scores", {})
    ai = analysis.get("ai_insights", {})

    def clean(val: Any) -> str:
        return html.escape(str(val or ""))

    story: list[Any] = [
        Paragraph("AI Resume & Job Compatibility Report", title_style),
        Paragraph(
            f"<b>Target Role:</b> {clean(match.get('job_title'))} &nbsp;|&nbsp; "
            f"<b>Candidate:</b> {clean(contact.get('name', 'Candidate'))} ({clean(resume.get('filename'))})",
            body_style,
        ),
        Paragraph(
            f"<b>ML Predicted Category:</b> {clean(role_pred.get('predicted_category'))} ({clean(role_pred.get('confidence'))}% confidence) &nbsp;|&nbsp; "
            f"<b>Overall Match:</b> {clean(match.get('overall_score'))}% — {clean(match.get('verdict'))}",
            body_style,
        ),
        Spacer(1, 10),
    ]

    table_data = [
        ["Criterion", "Weight", "Score", "Summary"],
        ["Skills Coverage", f"{match.get('weights', {}).get('skills', 45)}%", f"{sub.get('skills', 0)}%", f"{len(sb.get('matched_required', []))} matched, {len(sb.get('missing_required', []))} missing"],
        ["Semantic Similarity", f"{match.get('weights', {}).get('semantic', 25)}%", f"{sub.get('semantic', 0)}%", clean(match.get("semantic_details", {}).get("backend", "Semantic Model"))],
        ["Experience Alignment", f"{match.get('weights', {}).get('experience', 15)}%", f"{sub.get('experience', 0)}%", clean(match.get("experience_alignment", {}).get("status", ""))],
        ["Education & Certs", f"{match.get('weights', {}).get('education', 15)}%", f"{sub.get('education', 0)}%", clean(match.get("education_alignment", {}).get("status", ""))],
    ]
    tbl = Table(table_data, colWidths=[1.4 * inch, 0.7 * inch, 0.7 * inch, 4.3 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)

    story.append(Paragraph("Executive Assessment", h2_style))
    story.append(Paragraph(clean(ai.get("executive_summary", "")), body_style))

    integrity = resume.get("integrity_audit") or {}
    if integrity.get("flags"):
        story.append(
            Paragraph(
                f"ATS Integrity &amp; Forensics ({clean(integrity.get('authenticity_score', 100))}/100 — {clean(integrity.get('authenticity_verdict'))})",
                h2_style,
            )
        )
        for fl in integrity.get("flags", []):
            story.append(Paragraph(f"• <b>{clean(fl.get('category'))}:</b> {clean(fl.get('detail'))}", body_style))

    story.append(Paragraph("Skills Breakdown", h2_style))
    story.append(Paragraph(f"<b>Matched Required Skills:</b> {clean(', '.join(sb.get('matched_required', [])) or 'None')}", body_style))
    if sb.get("related_required"):
        rel_txt = "; ".join(f"{r['required_skill']} (via {', '.join(r['candidate_related'])})" for r in sb["related_required"])
        story.append(Paragraph(f"<b>Related/Transferable Skills:</b> {clean(rel_txt)}", body_style))
    story.append(Paragraph(f"<b>Missing Required Skills:</b> {clean(', '.join(sb.get('missing_required', [])) or 'None')}", body_style))
    if sb.get("missing_preferred"):
        story.append(Paragraph(f"<b>Missing Preferred Skills:</b> {clean(', '.join(sb.get('missing_preferred', [])))}", body_style))

    story.append(Paragraph("Candidate Strengths", h2_style))
    for s in ai.get("candidate_strengths", []):
        story.append(Paragraph(f"• {clean(s)}", body_style))

    story.append(Paragraph("Actionable Resume Improvements", h2_style))
    for item in ai.get("resume_improvement_suggestions", []):
        if isinstance(item, dict):
            story.append(Paragraph(f"• <b>{clean(item.get('area', 'Recommendation'))}:</b> {clean(item.get('suggestion', ''))}", body_style))
            if item.get("example_rewrite"):
                story.append(Paragraph(f"&nbsp;&nbsp;<i>Suggested Rewrite:</i> {clean(item.get('example_rewrite'))}", body_style))
        else:
            story.append(Paragraph(f"• {clean(item)}", body_style))

    if ai.get("interview_prep_questions"):
        story.append(Paragraph("Interview Preparation Focus", h2_style))
        for q in ai["interview_prep_questions"]:
            story.append(Paragraph(f"• {clean(q)}", body_style))

    doc.build(story)
    return buffer.getvalue()


def generate_json_report(analysis: dict[str, Any]) -> str:
    """Serialize the complete analysis report cleanly."""
    return json.dumps(analysis, indent=2)
