/* TalentPulse AI Frontend Controller */
const state = {
  resumeProfile: null,
  rolePrediction: null,
  currentAnalysis: null,
  samples: { resumes: [], jobs: [] },
  bulkResults: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(message, type = "error") {
  const banner = $("toastBanner");
  banner.textContent = message;
  banner.className = `toast ${type === "success" ? "success" : ""}`;
  banner.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => banner.classList.add("hidden"), 5500);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }
  if (!resp.ok) {
    throw new Error(`Server error (${resp.status})`);
  }
  return resp;
}

// Theme & Tabs
function initNavigation() {
  $("themeToggleBtn").addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      switchTab(target);
    });
  });
}

function switchTab(tabName) {
  $("toastBanner").classList.add("hidden");
  document.querySelectorAll(".nav-tab").forEach((b) => {
    const isActive = b.dataset.tab === tabName;
    b.classList.toggle("active", isActive);
    b.setAttribute("aria-selected", String(isActive));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (tabName === "lab") loadModelBenchmark();
  if (tabName === "history") loadHistory();
}

// Health & Samples
async function loadHealthAndSamples() {
  try {
    const [health, samples] = await Promise.all([
      apiFetch("/api/health"),
      apiFetch("/api/samples"),
    ]);

    const semShort = health.semantic_backend.includes("resume-job-matcher")
      ? "MiniLM Resume-Job"
      : health.semantic_backend.split(" ")[0];
    $("healthSemanticBadge").textContent = `Semantic: ${semShort}`;
    $("healthSemanticBadge").title = health.semantic_backend;
    $("healthLlmBadge").textContent = health.llm.configured
      ? `LLM: ${health.llm.provider.toUpperCase()} (${health.llm.model})`
      : "LLM: Offline NLP Fallback";

    state.samples = samples;

    const resumeSel = $("sampleResumeSelect");
    samples.resumes.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.filename;
      opt.textContent = `${r.filename} (${r.type})`;
      resumeSel.appendChild(opt);
    });

    const jdSel = $("sampleJdSelect");
    const bulkJdSel = $("bulkSampleJdSelect");
    samples.jobs.forEach((j) => {
      const opt = document.createElement("option");
      opt.value = j.filename;
      opt.textContent = j.title;
      jdSel.appendChild(opt);
      bulkJdSel.appendChild(opt.cloneNode(true));
    });
    if (samples.jobs.length && !$("bulkJdInput").value.trim()) {
      const preferred = samples.jobs.find((j) => j.filename.includes("02_")) || samples.jobs[0];
      $("bulkJdInput").value = preferred.content;
      bulkJdSel.value = preferred.filename;
    }
  } catch (err) {
    showToast(`Failed to connect to backend: ${err.message}`);
  }
}

// Step 1 & 2: Resume Upload & Role Prediction
function updatePipelineSteps(stepNum) {
  const s1 = $("pipeStep1");
  const s2 = $("pipeStep2");
  const s3 = $("pipeStep3");
  [s1, s2, s3].forEach((el) => el.classList.remove("active", "done"));

  if (stepNum === 1) {
    s1.classList.add("active");
  } else if (stepNum === 2) {
    s1.classList.add("done");
    s2.classList.add("done");
    s3.classList.add("active");
  } else if (stepNum >= 3) {
    s1.classList.add("done");
    s2.classList.add("done");
    s3.classList.add("done");
  }
}

function renderParsedResume(resume, rolePrediction) {
  state.resumeProfile = resume;
  state.rolePrediction = rolePrediction;

  $("uploadedFileCard").classList.remove("hidden");
  $("extractedProfileBox").classList.remove("hidden");
  $("rolePredictionCard").classList.remove("hidden");

  $("fileMethodBadge").textContent = resume.ocr_used ? "OCR" : resume.extraction_method;
  $("uploadedFileName").textContent = resume.filename;
  $("uploadedFileMeta").textContent = `${resume.word_count} words · ${resume.page_count} page(s) · ${Math.max(1, Math.round(resume.file_size_bytes / 1024))} KB`;

  renderIntegrityPanel(resume.integrity_audit, resume.forensic_overlay_b64, resume.ats_audit);

  const contact = resume.contact || {};
  $("candidateMetaGrid").innerHTML = `
    <div class="kv-item"><div class="kv-k">Name</div><div class="kv-v">${escapeHtml(contact.name || "Not detected")}</div></div>
    <div class="kv-item"><div class="kv-k">Experience</div><div class="kv-v">${escapeHtml(resume.total_years_experience)} yrs</div></div>
    <div class="kv-item"><div class="kv-k">Highest Degree</div><div class="kv-v">${escapeHtml((resume.highest_degree_level || "unknown").toUpperCase())}</div></div>
    <div class="kv-item"><div class="kv-k">Email</div><div class="kv-v">${escapeHtml(contact.email || "—")}</div></div>
  `;

  const techSkills = resume.technical_skills || [];
  $("techSkillCount").textContent = techSkills.length;
  $("candidateTechSkills").innerHTML = techSkills.length
    ? techSkills.map((s) => `<span class="pill">${escapeHtml(s)}</span>`).join("")
    : `<span class="muted-label">No canonical technical skills detected</span>`;

  const softAndCerts = [...(resume.soft_skills || []), ...(resume.certifications || [])];
  $("candidateSoftCerts").innerHTML = softAndCerts.length
    ? softAndCerts.map((s) => `<span class="pill cyan">${escapeHtml(s)}</span>`).join("")
    : `<span class="muted-label">None extracted</span>`;

  // Role Prediction Card
  $("predictedCategoryTitle").textContent = rolePrediction.predicted_category || "—";
  $("predictedConfidence").textContent = `${rolePrediction.confidence ?? 0}%`;
  $("classifierModelTag").textContent = rolePrediction.model_name || "LinearSVC";

  const rolesHtml = (rolePrediction.recommended_roles || [])
    .map(
      (r) => `
      <div class="role-item">
        <div class="role-item-head">
          <span>${escapeHtml(r.category)}</span>
          <span class="text-cyan">${escapeHtml(r.fit_score)}%</span>
        </div>
        <div class="role-titles">Roles: ${escapeHtml((r.titles || []).join(" · "))}</div>
      </div>`
    )
    .join("");
  $("recommendedRolesList").innerHTML = rolesHtml;

  $("multiActiveResumeLabel").textContent = `${contact.name || "Candidate"} (${resume.filename} — ${rolePrediction.predicted_category})`;
  updatePipelineSteps(2);
}

function renderIntegrityPanel(audit, overlayB64 = "", atsAudit = null) {
  const card = $("integrityStep1Card");
  const badge = $("integrityVerdictBadge");
  const scoreEl = $("integrityScoreText");
  const summaryEl = $("integritySummaryLine");
  const flagsEl = $("integrityFlagsList");
  const revealBox = $("hiddenTextRevealBox");
  const hiddenItemsEl = $("hiddenTextItems");
  const overlayWrap = $("forensicOverlayWrap");
  const overlayImg = $("forensicOverlayImg");
  const editLine = $("editabilityMetaLine");
  const quickStrip = $("atsQuickStrip");

  const info = audit || { authenticity_score: 100, authenticity_verdict: "Verified Authentic", risk_level: "clean", flags: [], hidden_items: [] };
  const lvl = info.risk_level || "clean";

  card.className = `integrity-card ${lvl}`;
  badge.className = `integrity-badge ${lvl}`;
  badge.textContent = info.authenticity_verdict || "Verified Authentic";
  scoreEl.textContent = `Authenticity: ${info.authenticity_score ?? 100}/100`;

  const flags = info.flags || [];
  if (flags.length) {
    summaryEl.textContent = `Detected ${flags.length} integrity/authenticity issue(s). Hidden or injected instructions were quarantined before scoring:`;
    flagsEl.innerHTML = flags
      .map((f) => `<li><strong>[${escapeHtml((f.severity || "flag").toUpperCase())}] ${escapeHtml(f.category)}:</strong> ${escapeHtml(f.detail)}</li>`)
      .join("");
    flagsEl.classList.remove("hidden");
  } else {
    summaryEl.textContent = "Clean document: visible text contrast verified, zero prompt injections, and no fake template placeholders.";
    flagsEl.innerHTML = "";
    flagsEl.classList.add("hidden");
  }

  const hiddenItems = info.hidden_items || [];
  if (hiddenItems.length) {
    hiddenItemsEl.innerHTML = hiddenItems
      .map(
        (h) => `
        <div class="hidden-item-row">
          <div>Page ${escapeHtml(h.page)} · <strong>${escapeHtml(h.reason)}</strong> (${escapeHtml(h.color_hex || "")}${h.font_size ? `, ${h.font_size}pt` : ""})</div>
          <div class="hidden-item-code">${escapeHtml(h.text)}</div>
        </div>`
      )
      .join("");
    revealBox.classList.remove("hidden");
    if (overlayB64) {
      overlayImg.src = overlayB64;
      overlayWrap.classList.remove("hidden");
    } else {
      overlayWrap.classList.add("hidden");
    }
  } else {
    hiddenItemsEl.innerHTML = "";
    revealBox.classList.add("hidden");
    overlayWrap.classList.add("hidden");
  }

  const editInfo = info.editability || {};
  const editNotes = editInfo.notes || [];
  editLine.textContent = editNotes.length
    ? `Document Editability Audit: ${editNotes.join(" · ")}`
    : "Document Editability Audit: Standard single-revision structure";

  if (atsAudit) {
    const imp = atsAudit.impact_metrics || {};
    quickStrip.innerHTML = `
      <span class="pill ${atsAudit.is_valid_resume ? "green" : "red"}">${atsAudit.is_valid_resume ? "Valid Resume" : "Non-Resume Warning"}</span>
      <span class="pill cyan">ATS Readiness: ${escapeHtml(atsAudit.ats_readiness_score)}/100</span>
      <span class="pill">Quantified Bullets: ${escapeHtml(imp.quantified_pct ?? 0)}%</span>
      <span class="pill">Skills in Context: ${escapeHtml(imp.skills_in_context_count ?? 0)}/${escapeHtml(imp.total_technical_skills ?? 0)}</span>
    `;
  } else {
    quickStrip.innerHTML = "";
  }
}

function clearResume() {
  state.resumeProfile = null;
  state.rolePrediction = null;
  $("resumeFileInput").value = "";
  $("resumeTextInput").value = "";
  $("sampleResumeSelect").value = "";
  $("uploadedFileCard").classList.add("hidden");
  $("extractedProfileBox").classList.add("hidden");
  $("rolePredictionCard").classList.add("hidden");
  $("multiActiveResumeLabel").textContent = "None loaded yet — upload or pick a sample in Matcher Studio.";
  updatePipelineSteps(1);
}

async function handleResumeFileUpload(file) {
  if (!file) return;
  $("resumeLoading").classList.remove("hidden");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const data = await apiFetch("/api/parse-resume", { method: "POST", body: fd });
    renderParsedResume(data.resume, data.role_prediction);
    showToast(`Parsed "${file.name}" (${data.resume.extraction_method})`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    $("resumeLoading").classList.add("hidden");
  }
}

function initResumeHandlers() {
  const dropZone = $("dropZone");
  const fileInput = $("resumeFileInput");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files?.length) handleResumeFileUpload(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length) handleResumeFileUpload(e.target.files[0]);
  });

  $("replaceResumeBtn").addEventListener("click", () => fileInput.click());
  $("removeResumeBtn").addEventListener("click", clearResume);

  $("togglePasteResumeBtn").addEventListener("click", () => {
    $("pasteResumeBox").classList.toggle("hidden");
  });

  $("parsePastedBtn").addEventListener("click", async () => {
    const text = $("resumeTextInput").value.trim();
    if (!text) return showToast("Please paste resume text first.");
    $("resumeLoading").classList.remove("hidden");
    try {
      const data = await apiFetch("/api/parse-resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resume_text: text, filename: "pasted_resume.txt" }),
      });
      renderParsedResume(data.resume, data.role_prediction);
      showToast("Pasted resume parsed & classified.", "success");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("resumeLoading").classList.add("hidden");
    }
  });

  $("sampleResumeSelect").addEventListener("change", async (e) => {
    const fname = e.target.value;
    if (!fname) return;
    $("resumeLoading").classList.remove("hidden");
    try {
      const data = await apiFetch(`/api/samples/resume/${encodeURIComponent(fname)}`, { method: "POST" });
      renderParsedResume(data.resume, data.role_prediction);
      showToast(`Loaded sample resume: ${fname}`, "success");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("resumeLoading").classList.add("hidden");
    }
  });

  $("sampleJdSelect").addEventListener("change", (e) => {
    const fname = e.target.value;
    if (!fname) return;
    const found = state.samples.jobs.find((j) => j.filename === fname);
    if (found) {
      $("jobDescInput").value = found.content;
      $("jobTitleInput").value = found.title;
    }
  });

  [["wSkills", "wSkillsVal"], ["wSemantic", "wSemanticVal"], ["wExp", "wExpVal"], ["wEdu", "wEduVal"]].forEach(
    ([sliderId, labelId]) => {
      $(sliderId).addEventListener("input", (e) => {
        $(labelId).textContent = e.target.value;
      });
    }
  );
}

// Step 3: Run Full Compatibility Analysis
async function runAnalysis() {
  if (!state.resumeProfile) {
    const pasted = $("resumeTextInput").value.trim();
    if (!pasted) {
      return showToast("Step 1 incomplete: Please upload a resume or load a sample resume first.");
    }
  }
  const jdText = $("jobDescInput").value.trim();
  if (!jdText) {
    return showToast("Step 3 incomplete: Please paste a job description or pick a sample JD.");
  }

  $("analyzeBtn").disabled = true;
  $("analyzeBtnText").textContent = "Analyzing…";
  $("resultsEmptyState").classList.add("hidden");
  $("resultsDashboard").classList.add("hidden");
  $("resultsLoadingState").classList.remove("hidden");

  try {
    const payload = {
      resume_profile: state.resumeProfile,
      resume_text: state.resumeProfile ? undefined : $("resumeTextInput").value.trim(),
      job_description: jdText,
      job_title: $("jobTitleInput").value.trim() || undefined,
      skip_llm: $("skipLlmToggle").checked,
      weights: {
        skills: Number($("wSkills").value),
        semantic: Number($("wSemantic").value),
        experience: Number($("wExp").value),
        education: Number($("wEdu").value),
      },
    };
    const result = await apiFetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderAnalysisResults(result);
  } catch (err) {
    showToast(err.message);
    $("resultsEmptyState").classList.remove("hidden");
  } finally {
    $("resultsLoadingState").classList.add("hidden");
    $("analyzeBtn").disabled = false;
    $("analyzeBtnText").textContent = "Analyze Compatibility & Generate AI Report";
  }
}

function renderPills(containerId, items, cssClass) {
  const el = $(containerId);
  if (!items || !items.length) {
    el.innerHTML = `<span class="muted-label">None</span>`;
    return;
  }
  el.innerHTML = items.map((i) => `<span class="pill ${cssClass}">${escapeHtml(i)}</span>`).join("");
}

function renderAnalysisResults(data) {
  state.currentAnalysis = data;
  if (data.resume && data.role_prediction) {
    renderParsedResume(data.resume, data.role_prediction);
  }
  updatePipelineSteps(3);

  const match = data.match;
  const sub = match.sub_scores;
  const sb = match.skills_breakdown;
  const ai = data.ai_insights || {};
  const score = Number(match.overall_score || 0);

  $("resultsEmptyState").classList.add("hidden");
  $("resultsDashboard").classList.remove("hidden");

  // Gauge animation
  const circumference = 2 * Math.PI * 50;
  const offset = circumference * (1 - Math.max(0, Math.min(100, score)) / 100);
  const fg = $("gaugeProgress");
  fg.style.strokeDashoffset = offset.toFixed(2);
  fg.style.stroke =
    match.verdict_tier === "strong"
      ? "#10b981"
      : match.verdict_tier === "partial"
        ? "#f59e0b"
        : "#ef4444";

  $("overallScoreNum").textContent = `${score}%`;
  const vPill = $("verdictPill");
  vPill.textContent = match.verdict;
  vPill.className = `verdict-pill ${match.verdict_tier}`;

  $("aiSourcePill").textContent = ai.source === "llm" ? `${ai.provider.toUpperCase()} AI` : "Offline NLP";
  $("resultJobTitle").textContent = match.job_title;

  const fraudAlertEl = $("resultIntegrityAlert");
  const integrity = data.resume?.integrity_audit || {};
  if (match.shortlist_blocked || integrity.is_fake_or_tampered) {
    fraudAlertEl.textContent = `🚨 ${integrity.authenticity_verdict} (${integrity.authenticity_score}/100) — Clean visible content scored ${score}% (${match.clean_verdict}), but ${match.shortlist_blocked ? "shortlisting is blocked due to tampering/fake indicators." : "manual review is recommended."}`;
    fraudAlertEl.classList.remove("hidden");
  } else {
    fraudAlertEl.textContent = "";
    fraudAlertEl.classList.add("hidden");
  }

  $("executiveSummaryText").textContent = ai.executive_summary || "";
  $("atsHealthNote").textContent = `ATS Check: ${match.ats_health?.anti_stuffing_note || ""}`;

  // Sub-scores
  const pillars = [
    { label: `Skills Coverage (${match.weights.skills}%)`, score: sub.skills },
    {
      label: `Semantic Fit (${match.weights.semantic}%) · cos ${match.semantic_details.blended_cosine}`,
      score: sub.semantic,
    },
    { label: `Experience (${match.weights.experience}%)`, score: sub.experience },
    { label: `Education & Certs (${match.weights.education}%)`, score: sub.education },
  ];
  $("subScoresGrid").innerHTML = pillars
    .map(
      (p) => `
      <div class="subscore-item">
        <div class="subscore-head"><span>${escapeHtml(p.label)}</span><span>${escapeHtml(p.score)}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, p.score)}%"></div></div>
      </div>`
    )
    .join("");

  $("expAlignmentText").textContent = match.experience_alignment.status;
  $("eduAlignmentText").textContent = match.education_alignment.status;

  renderPills("matchedRequiredPills", sb.matched_required, "green");
  renderPills("missingRequiredPills", sb.missing_required, "red");
  const relatedLabels = (sb.related_required || []).map(
    (r) => `${r.required_skill} (via ${r.candidate_related.join(", ")})`
  );
  renderPills("relatedRequiredPills", relatedLabels, "cyan");
  renderPills("missingPrefPills", [...(sb.missing_preferred || []), ...(sb.missing_soft || [])], "amber");
  renderPills("atsKeywordPills", ai.ats_keywords_to_add || sb.missing_keywords, "");

  const verifiedCtx = sb.verified_in_context || [];
  const listedOnly = sb.skills_only_listed || [];
  const ctxHtml = [
    ...verifiedCtx.map((s) => `<span class="pill green">${escapeHtml(s)} · Verified in Work/Projects</span>`),
    ...listedOnly.map((s) => `<span class="pill amber">${escapeHtml(s)} · Skills List Only</span>`),
  ].join("");
  $("contextVerifiedPills").innerHTML = ctxHtml || `<span class="muted-label">No matched required skills to cross-verify</span>`;

  // Render ATS Readiness & Impact Card + Highlighted Resume View
  const atsAudit = data.resume?.ats_audit || {};
  const imp = atsAudit.impact_metrics || {};
  $("atsReadinessBadge").textContent = `ATS Readiness: ${atsAudit.ats_readiness_score ?? 100}/100`;
  $("impactStatsRow").innerHTML = `
    <div class="stat-tile"><div class="muted-label">ATS Parseability</div><div class="val">${escapeHtml(atsAudit.ats_readiness_score ?? 100)}/100</div></div>
    <div class="stat-tile"><div class="muted-label">Quantified Bullets</div><div class="val">${escapeHtml(imp.quantified_pct ?? 0)}%</div></div>
    <div class="stat-tile"><div class="muted-label">Strong Action Verbs</div><div class="val">${escapeHtml(imp.strong_action_verbs_pct ?? 0)}%</div></div>
    <div class="stat-tile"><div class="muted-label">Skills in Context</div><div class="val">${escapeHtml(imp.skills_in_context_pct ?? 0)}%</div></div>
  `;
  $("atsChecksGrid").innerHTML = (atsAudit.checks || [])
    .map(
      (c) => `
      <div class="ats-check-item">
        <div class="ats-check-head"><span>${escapeHtml(c.name)}</span><span class="status-dot ${escapeHtml(c.status)}">${escapeHtml(c.status)}</span></div>
        <div class="muted-desc" style="font-size:11.5px;">${escapeHtml(c.detail)}</div>
      </div>`
    )
    .join("");
  $("highlightedResumeView").innerHTML = highlightResumeHtml(
    data.resume?.raw_text || "",
    sb.matched_required || [],
    data.resume?.integrity_audit?.placeholders_found || []
  );

  $("aiModelUsedTag").textContent = ai.fallback_reason
    ? `${ai.provider || "local"} · ${ai.model || ""} (${ai.fallback_reason})`
    : `${ai.provider || "local"} · ${ai.model || ""}`;
  $("strengthsList").innerHTML = (ai.candidate_strengths || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  $("gapsList").innerHTML = (ai.skill_gaps_analysis || []).map((g) => `<li>${escapeHtml(g)}</li>`).join("");

  $("suggestionsList").innerHTML = (ai.resume_improvement_suggestions || [])
    .map((item) => {
      if (typeof item === "string") return `<div class="suggestion-card">${escapeHtml(item)}</div>`;
      return `
        <div class="suggestion-card">
          <div class="suggestion-area">${escapeHtml(item.area || "Recommendation")}</div>
          <div>${escapeHtml(item.suggestion || "")}</div>
          ${item.example_rewrite ? `<div class="rewrite-box">Suggested bullet: "${escapeHtml(item.example_rewrite)}"</div>` : ""}
        </div>`;
    })
    .join("");

  $("interviewQuestionsList").innerHTML = (ai.interview_prep_questions || [])
    .map((q) => `<li>${escapeHtml(q)}</li>`)
    .join("");
}

// Report Exports & Copy
function initExportButtons() {
  $("copyReportBtn").addEventListener("click", async () => {
    if (!state.currentAnalysis) return;
    const d = state.currentAnalysis;
    const m = d.match;
    const sb = m.skills_breakdown;
    const text = [
      `Role: ${m.job_title}`,
      `Score: ${m.overall_score}% (${m.verdict})`,
      `Predicted Category: ${d.role_prediction?.predicted_category || "N/A"}`,
      `Matched Skills: ${sb.matched_required.join(", ") || "None"}`,
      `Missing Required Skills: ${sb.missing_required.join(", ") || "None"}`,
      `Summary: ${d.ai_insights?.executive_summary || ""}`,
    ].join("\n");
    try {
      await navigator.clipboard.writeText(text);
      showToast("Summary copied to clipboard!", "success");
    } catch {
      showToast("Clipboard copy blocked by browser permissions.");
    }
  });

  document.querySelectorAll(".export-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.currentAnalysis) return;
      const fmt = btn.dataset.format;
      try {
        const resp = await fetch("/api/export-report", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ report: state.currentAnalysis, format: fmt }),
        });
        if (!resp.ok) throw new Error("Export failed");
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `resume_match_report.${fmt}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        showToast(err.message);
      }
    });
  });
}

// Quick Demo
async function runQuickDemo() {
  if (!state.samples.resumes.length || !state.samples.jobs.length) {
    return showToast("No sample files found yet.");
  }
  try {
    const firstResume = state.samples.resumes[0].filename;
    const firstJob = state.samples.jobs[0];
    const parsed = await apiFetch(`/api/samples/resume/${encodeURIComponent(firstResume)}`, { method: "POST" });
    renderParsedResume(parsed.resume, parsed.role_prediction);
    $("sampleResumeSelect").value = firstResume;
    $("sampleJdSelect").value = firstJob.filename;
    $("jobDescInput").value = firstJob.content;
    $("jobTitleInput").value = firstJob.title;
    await runAnalysis();
  } catch (err) {
    showToast(err.message);
  }
}

// Multi-JD Comparison Tab
function addMultiJdSlot(title = "", description = "") {
  const container = $("multiJdInputsList");
  const idx = container.children.length + 1;
  const card = document.createElement("div");
  card.className = "multi-jd-card";
  card.innerHTML = `
    <div class="multi-jd-card-head">
      <strong>Job #${idx}</strong>
      <button class="btn-danger-ghost btn-sm remove-multi-jd" type="button">Remove</button>
    </div>
    <input type="text" class="text-input multi-jd-title" placeholder="Job Title (optional)" value="${escapeHtml(title)}" style="margin-bottom:8px;" />
    <textarea rows="5" class="multi-jd-desc" placeholder="Paste job description…">${escapeHtml(description)}</textarea>
  `;
  card.querySelector(".remove-multi-jd").addEventListener("click", () => {
    card.remove();
  });
  container.appendChild(card);
}

function initMultiCompare() {
  addMultiJdSlot();
  addMultiJdSlot();
  addMultiJdSlot();

  $("addMultiJdBtn").addEventListener("click", () => addMultiJdSlot());

  $("loadThreeSampleJdsBtn").addEventListener("click", () => {
    const jobs = state.samples.jobs.slice(0, 3);
    if (!jobs.length) return showToast("No sample job descriptions found.");
    $("multiJdInputsList").innerHTML = "";
    jobs.forEach((j) => addMultiJdSlot(j.title, j.content));
    showToast(`Loaded ${jobs.length} sample job descriptions.`, "success");
  });

  $("runMultiCompareBtn").addEventListener("click", async () => {
    if (!state.resumeProfile) {
      return showToast("Please upload or load a resume in Matcher Studio first.");
    }
    const jobs = [];
    document.querySelectorAll(".multi-jd-card").forEach((card) => {
      const title = card.querySelector(".multi-jd-title").value.trim();
      const desc = card.querySelector(".multi-jd-desc").value.trim();
      if (desc) jobs.push({ title, description: desc });
    });
    if (!jobs.length) return showToast("Please enter at least one job description.");

    $("runMultiCompareBtn").disabled = true;
    $("runMultiCompareBtn").textContent = "Comparing…";
    try {
      const data = await apiFetch("/api/compare-multiple", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          resume_profile: state.resumeProfile,
          jobs,
          skip_llm: $("skipLlmToggle").checked,
        }),
      });
      renderMultiResults(data);
    } catch (err) {
      showToast(err.message);
    } finally {
      $("runMultiCompareBtn").disabled = false;
      $("runMultiCompareBtn").textContent = "Run Multi-JD Comparison";
    }
  });
}

function renderMultiResults(data) {
  $("multiResultsWrap").classList.remove("hidden");
  $("multiComparisonCards").innerHTML = (data.comparisons || [])
    .map(
      (m, idx) => `
      <div class="rank-card ${idx === 0 ? "top-rank" : ""}">
        <div class="card-head" style="margin-bottom:8px;">
          <span class="muted-tag">Rank #${idx + 1}</span>
          <span class="verdict-pill ${m.verdict_tier}">${escapeHtml(m.overall_score)}% · ${escapeHtml(m.verdict)}</span>
        </div>
        <h3 style="margin-bottom:8px;">${escapeHtml(m.job_title)}</h3>
        <div class="muted-label">Skills ${m.sub_scores.skills}% · Semantic ${m.sub_scores.semantic}% · Exp ${m.sub_scores.experience}%</div>
        <div class="subhead-sm text-green">Matched (${m.skills_breakdown.matched_required.length}) · Transferable (${m.skills_breakdown.related_required.length})</div>
        <div class="pill-wrap">${m.skills_breakdown.matched_required.slice(0, 6).map((s) => `<span class="pill green">${escapeHtml(s)}</span>`).join("") || "<span class='muted-label'>None</span>"}</div>
        <div class="subhead-sm text-red">Missing Required (${m.skills_breakdown.missing_required.length})</div>
        <div class="pill-wrap">${m.skills_breakdown.missing_required.slice(0, 6).map((s) => `<span class="pill red">${escapeHtml(s)}</span>`).join("") || "<span class='muted-label'>None</span>"}</div>
      </div>`
    )
    .join("");

  const topAi = data.top_job_ai_insights || {};
  $("multiTopExecSummary").textContent = topAi.executive_summary || "";
  $("multiTopSuggestions").innerHTML = (topAi.resume_improvement_suggestions || [])
    .map((item) =>
      typeof item === "string"
        ? `<div class="suggestion-card">${escapeHtml(item)}</div>`
        : `<div class="suggestion-card"><div class="suggestion-area">${escapeHtml(item.area)}</div><div>${escapeHtml(item.suggestion)}</div></div>`
    )
    .join("");
}

// ML Model Lab Tab
async function loadModelBenchmark() {
  try {
    const metrics = await apiFetch("/api/model-benchmark");
    $("labSummaryStats").innerHTML = `
      <div class="stat-tile"><div class="muted-label">Winning Model</div><div class="val">${escapeHtml(metrics.winning_model)}</div></div>
      <div class="stat-tile"><div class="muted-label">Corpus Size</div><div class="val">${escapeHtml(metrics.dataset_size)}</div></div>
      <div class="stat-tile"><div class="muted-label">Categories</div><div class="val">${escapeHtml(metrics.num_categories)}</div></div>
      <div class="stat-tile"><div class="muted-label">TF-IDF Vocab</div><div class="val">${escapeHtml(metrics.vectorizer?.vocabulary_size || 0)}</div></div>
    `;

    $("benchmarkTableBody").innerHTML = (metrics.benchmark || [])
      .map(
        (r, idx) => `
        <tr>
          <td><strong>${escapeHtml(r.model)}</strong> ${idx === 0 ? '<span class="pill green">Winner</span>' : ""}</td>
          <td>${escapeHtml(r.test_accuracy)}%</td>
          <td>${escapeHtml(r.macro_f1)}%</td>
          <td>${escapeHtml(r.weighted_f1)}%</td>
          <td>${escapeHtml(r.cv_mean_accuracy)}% ± ${escapeHtml(r.cv_std)}%</td>
        </tr>`
      )
      .join("");

    const catEntries = Object.entries(metrics.category_metrics || {});
    $("categoryMetricsBody").innerHTML = catEntries
      .map(
        ([cat, vals]) => `
        <tr>
          <td>${escapeHtml(cat)}</td>
          <td>${escapeHtml(vals.precision)}%</td>
          <td>${escapeHtml(vals.recall)}%</td>
          <td><strong>${escapeHtml(vals.f1_score)}%</strong></td>
          <td>${escapeHtml(vals.support)}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    showToast(`Failed to load model metrics: ${err.message}`);
  }
}

// History Tab
async function loadHistory() {
  try {
    const data = await apiFetch("/api/history");
    const tbody = $("historyTableBody");
    if (!data.items?.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);">No saved analyses yet. Run a match in Matcher Studio to save automatically.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.items
      .map(
        (row) => `
        <tr>
          <td>${escapeHtml(row.created_at.slice(0, 19).replace("T", " "))}</td>
          <td>${escapeHtml(row.candidate_name)}</td>
          <td>${escapeHtml(row.predicted_category)}</td>
          <td>${escapeHtml(row.job_title)}</td>
          <td><strong>${escapeHtml(row.overall_score)}%</strong></td>
          <td>${escapeHtml(row.verdict)}</td>
          <td>
            <button class="btn-ghost btn-sm view-history-btn" data-id="${row.id}" type="button">Load</button>
            <button class="btn-danger-ghost btn-sm del-history-btn" data-id="${row.id}" type="button">Delete</button>
          </td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll(".view-history-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          const item = await apiFetch(`/api/history/${b.dataset.id}`);
          if (item.mode === "multi" || item.comparisons) {
            renderParsedResume(item.resume, item.role_prediction);
            renderMultiResults(item);
            switchTab("multi");
          } else {
            renderAnalysisResults(item);
            switchTab("studio");
          }
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    tbody.querySelectorAll(".del-history-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await apiFetch(`/api/history/${b.dataset.id}`, { method: "DELETE" });
          loadHistory();
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  } catch (err) {
    showToast(err.message);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initResumeHandlers();
  initExportButtons();
  initMultiCompare();
  initBulkScreener();
  loadHealthAndSamples();

  $("analyzeBtn").addEventListener("click", runAnalysis);
  $("quickDemoBtn").addEventListener("click", runQuickDemo);
  $("refreshHistoryBtn").addEventListener("click", loadHistory);
  $("retrainModelBtn").addEventListener("click", async () => {
    $("retrainModelBtn").disabled = true;
    $("retrainModelBtn").textContent = "Retraining…";
    try {
      await apiFetch("/api/model-benchmark/retrain", { method: "POST" });
      await loadModelBenchmark();
      showToast("Classifier retrained & benchmarked.", "success");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("retrainModelBtn").disabled = false;
      $("retrainModelBtn").textContent = "Retrain & Benchmark";
    }
  });
});

function highlightResumeHtml(rawText, matchedSkills, placeholders) {
  let html = escapeHtml(rawText || "");
  const sortedSkills = [...new Set(matchedSkills || [])].sort((a, b) => b.length - a.length);
  sortedSkills.forEach((skill) => {
    if (!skill) return;
    const escaped = skill.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const rx = new RegExp(`(?<![A-Za-z0-9_])${escaped}(?![A-Za-z0-9_])`, "gi");
    html = html.replace(rx, (m) => `<mark class="kw-match">${m}</mark>`);
  });
  const sortedPh = [...new Set(placeholders || [])].sort((a, b) => b.length - a.length);
  sortedPh.forEach((ph) => {
    if (!ph) return;
    const escaped = escapeHtml(ph).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const rx = new RegExp(escaped, "gi");
    html = html.replace(rx, (m) => `<mark class="kw-placeholder">${m}</mark>`);
  });
  return html;
}

// Recruiter Bulk Screening Tab
function initBulkScreener() {
  const dropZone = $("bulkDropZone");
  const fileInput = $("bulkFilesInput");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    const count = fileInput.files?.length || 0;
    $("bulkSelectedCount").textContent = `${count} file(s) selected for batch screening`;
  });

  $("bulkSampleJdSelect").addEventListener("change", (e) => {
    const found = state.samples.jobs.find((j) => j.filename === e.target.value);
    if (found) $("bulkJdInput").value = found.content;
  });

  $("runBulkScreenBtn").addEventListener("click", async () => {
    const files = fileInput.files;
    if (!files || !files.length) {
      return showToast("Select one or more resume files, or click 'Screen All 7 Sample Resumes'.");
    }
    const jd = $("bulkJdInput").value.trim();
    if (!jd) return showToast("Please paste a target Job Description first.");

    const fd = new FormData();
    fd.append("job_description", jd);
    Array.from(files).forEach((f) => fd.append("files", f));
    await executeBulkScreen({ method: "POST", body: fd });
  });

  $("screenAllSamplesBtn").addEventListener("click", async () => {
    const jd = $("bulkJdInput").value.trim();
    if (!jd) return showToast("Please paste or select a target Job Description first.");
    await executeBulkScreen({
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_description: jd, include_samples: true }),
    });
  });
}

async function executeBulkScreen(fetchOptions) {
  $("runBulkScreenBtn").disabled = true;
  $("screenAllSamplesBtn").disabled = true;
  try {
    const data = await apiFetch("/api/bulk-screen", fetchOptions);
    state.bulkResults = data;
    renderBulkResults(data);
    showToast(`Screened ${data.summary.total_screened} candidates.`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    $("runBulkScreenBtn").disabled = false;
    $("screenAllSamplesBtn").disabled = false;
  }
}

function renderBulkResults(data) {
  $("bulkResultsWrap").classList.remove("hidden");
  const s = data.summary || {};
  $("bulkKpiRow").innerHTML = `
    <div class="stat-tile"><div class="muted-label">Total Screened</div><div class="val">${escapeHtml(s.total_screened)}</div></div>
    <div class="stat-tile"><div class="muted-label">Shortlisted</div><div class="val" style="color:var(--green)">${escapeHtml(s.shortlisted)}</div></div>
    <div class="stat-tile"><div class="muted-label">Review / Low Fit</div><div class="val" style="color:var(--amber)">${escapeHtml(s.review_or_low)}</div></div>
    <div class="stat-tile"><div class="muted-label">Quarantined (Fake)</div><div class="val" style="color:var(--red)">${escapeHtml(s.quarantined_fake)}</div></div>
  `;

  const tbody = $("bulkLeaderboardBody");
  tbody.innerHTML = (data.candidates || [])
    .map((c, idx) => {
      const bucketCls = c.shortlist_blocked
        ? "red"
        : c.bucket === "Shortlisted"
          ? "green"
          : "amber";
      return `
        <tr>
          <td><strong>#${idx + 1}</strong></td>
          <td><strong>${escapeHtml(c.candidate_name)}</strong><br><span class="muted-label">${escapeHtml(c.filename)}</span></td>
          <td>${escapeHtml(c.predicted_category)}</td>
          <td><strong>${escapeHtml(c.overall_score)}%</strong></td>
          <td><span class="pill ${c.authenticity_score < 50 ? "red" : "green"}">${escapeHtml(c.authenticity_score)}/100</span></td>
          <td>${escapeHtml(c.ats_readiness_score)}/100</td>
          <td><span class="pill ${bucketCls}">${escapeHtml(c.bucket)}</span></td>
          <td><button class="btn-ghost btn-sm inspect-bulk-btn" data-idx="${idx}" type="button">Inspect</button></td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".inspect-bulk-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const cand = data.candidates[Number(btn.dataset.idx)];
      if (!cand) return;
      renderParsedResume(cand.resume_profile, cand.role_prediction);
      $("jobDescInput").value = data.job?.raw_text || $("bulkJdInput").value;
      $("jobTitleInput").value = data.job?.title || "";
      switchTab("studio");
      await runAnalysis();
    });
  });
}
