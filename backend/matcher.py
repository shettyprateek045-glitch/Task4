"""Hybrid Semantic & Explainable Resume-Job Matching Engine.

Combines:
1. Canonical + alias + transferable skill graph matching (anti-keyword-stuffing).
2. Dense neural semantic similarity using the locally cached fine-tuned
   `anass1209/resume-job-matcher-all-MiniLM-L6-v2` weights (pure PyTorch +
   safetensors + tokenizers, with ONNX all-MiniLM-L6-v2 and TF-IDF fallbacks).
3. Quantitative experience years & degree-level alignment.
4. Transparent weighted score breakdown and statistically calibrated verdicts
   (Strong Match, Partial Match, Weak Match).
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from backend.domain_catalog import ENGLISH_STOP_WORDS
from backend.resume_parser import DEGREE_RANK
from backend.skill_extractor import find_related_skills, normalize_skill_name

DEFAULT_WEIGHTS = {
    "skills": 0.45,
    "semantic": 0.25,
    "experience": 0.15,
    "education": 0.15,
}

# Statistically calibrated thresholds inspired by ATS score distributions
VERDICT_THRESHOLDS = {
    "strong": 75.0,
    "partial": 48.0,
}


def _build_pytorch_minilm(snapshot_dir: Path) -> Any:
    """Lazy-build the 6-layer MiniLM BERT embedder (requires torch, safetensors, tokenizers)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from tokenizers import Tokenizer

    class _BertSelfAttention(nn.Module):
        def __init__(self, hidden_size: int, num_heads: int) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.query = nn.Linear(hidden_size, hidden_size)
            self.key = nn.Linear(hidden_size, hidden_size)
            self.value = nn.Linear(hidden_size, hidden_size)

        def forward(self, hidden: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, dim = hidden.shape
            q = self.query(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.key(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.value(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores + attn_bias
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v)
            return ctx.transpose(1, 2).contiguous().view(bsz, seq_len, dim)

    class _BertLayer(nn.Module):
        def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float) -> None:
            super().__init__()
            self.attention_self = _BertSelfAttention(hidden_size, num_heads)
            self.attention_out_dense = nn.Linear(hidden_size, hidden_size)
            self.attention_out_ln = nn.LayerNorm(hidden_size, eps=eps)
            self.inter_dense = nn.Linear(hidden_size, intermediate_size)
            self.out_dense = nn.Linear(intermediate_size, hidden_size)
            self.out_ln = nn.LayerNorm(hidden_size, eps=eps)

        def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
            attn_out = self.attention_self(x, attn_bias)
            x = self.attention_out_ln(x + self.attention_out_dense(attn_out))
            ff = F.gelu(self.inter_dense(x))
            x = self.out_ln(x + self.out_dense(ff))
            return x

    class _MiniLMEmbedder(nn.Module):
        def __init__(self, snap_dir: Path) -> None:
            super().__init__()
            cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
            hidden = int(cfg["hidden_size"])
            heads = int(cfg["num_attention_heads"])
            inter = int(cfg["intermediate_size"])
            layers = int(cfg["num_hidden_layers"])
            eps = float(cfg.get("layer_norm_eps", 1e-12))
            vocab = int(cfg["vocab_size"])
            max_pos = int(cfg["max_position_embeddings"])
            type_vocab = int(cfg.get("type_vocab_size", 2))

            self.word_embeddings = nn.Embedding(vocab, hidden)
            self.position_embeddings = nn.Embedding(max_pos, hidden)
            self.token_type_embeddings = nn.Embedding(type_vocab, hidden)
            self.emb_ln = nn.LayerNorm(hidden, eps=eps)
            self.layers = nn.ModuleList(
                [_BertLayer(hidden, heads, inter, eps) for _ in range(layers)]
            )
            self._load_safetensors(snap_dir / "model.safetensors")
            self.eval()
            self.tokenizer = Tokenizer.from_file(str(snap_dir / "tokenizer.json"))
            self.tokenizer.enable_truncation(max_length=512)
            self.tokenizer.enable_padding(length=None)

        def _load_safetensors(self, path: Path) -> None:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                sd = {
                    "word_embeddings.weight": f.get_tensor("embeddings.word_embeddings.weight"),
                    "position_embeddings.weight": f.get_tensor("embeddings.position_embeddings.weight"),
                    "token_type_embeddings.weight": f.get_tensor("embeddings.token_type_embeddings.weight"),
                    "emb_ln.weight": f.get_tensor("embeddings.LayerNorm.weight"),
                    "emb_ln.bias": f.get_tensor("embeddings.LayerNorm.bias"),
                }
                for i in range(len(self.layers)):
                    p = f"encoder.layer.{i}"
                    lp = f"layers.{i}"
                    sd[f"{lp}.attention_self.query.weight"] = f.get_tensor(f"{p}.attention.self.query.weight")
                    sd[f"{lp}.attention_self.query.bias"] = f.get_tensor(f"{p}.attention.self.query.bias")
                    sd[f"{lp}.attention_self.key.weight"] = f.get_tensor(f"{p}.attention.self.key.weight")
                    sd[f"{lp}.attention_self.key.bias"] = f.get_tensor(f"{p}.attention.self.key.bias")
                    sd[f"{lp}.attention_self.value.weight"] = f.get_tensor(f"{p}.attention.self.value.weight")
                    sd[f"{lp}.attention_self.value.bias"] = f.get_tensor(f"{p}.attention.self.value.bias")
                    sd[f"{lp}.attention_out_dense.weight"] = f.get_tensor(f"{p}.attention.output.dense.weight")
                    sd[f"{lp}.attention_out_dense.bias"] = f.get_tensor(f"{p}.attention.output.dense.bias")
                    sd[f"{lp}.attention_out_ln.weight"] = f.get_tensor(f"{p}.attention.output.LayerNorm.weight")
                    sd[f"{lp}.attention_out_ln.bias"] = f.get_tensor(f"{p}.attention.output.LayerNorm.bias")
                    sd[f"{lp}.inter_dense.weight"] = f.get_tensor(f"{p}.intermediate.dense.weight")
                    sd[f"{lp}.inter_dense.bias"] = f.get_tensor(f"{p}.intermediate.dense.bias")
                    sd[f"{lp}.out_dense.weight"] = f.get_tensor(f"{p}.output.dense.weight")
                    sd[f"{lp}.out_dense.bias"] = f.get_tensor(f"{p}.output.dense.bias")
                    sd[f"{lp}.out_ln.weight"] = f.get_tensor(f"{p}.output.LayerNorm.weight")
                    sd[f"{lp}.out_ln.bias"] = f.get_tensor(f"{p}.output.LayerNorm.bias")
            self.load_state_dict(sd, strict=True)

        @torch.inference_mode()
        def encode(self, texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, 384), dtype=np.float32)
            encoded = self.tokenizer.encode_batch(texts)
            input_ids = torch.tensor([e.ids for e in encoded], dtype=torch.long)
            attention_mask = torch.tensor([e.attention_mask for e in encoded], dtype=torch.long)
            token_type_ids = torch.tensor([e.type_ids for e in encoded], dtype=torch.long)
            pos_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
            x = (
                self.word_embeddings(input_ids)
                + self.position_embeddings(pos_ids)
                + self.token_type_embeddings(token_type_ids)
            )
            x = self.emb_ln(x)
            attn_bias = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -1e9
            for layer in self.layers:
                x = layer(x, attn_bias)
            mask_exp = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask_exp).sum(dim=1) / torch.clamp(mask_exp.sum(dim=1), min=1e-9)
            return F.normalize(pooled, p=2, dim=1).cpu().numpy()

    return _MiniLMEmbedder(snapshot_dir)


class _OnnxMiniLMEmbedder:
    """Lightweight ONNX Runtime fallback for all-MiniLM-L6-v2."""

    def __init__(self, onnx_dir: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.session = ort.InferenceSession(str(onnx_dir / "model.onnx"))
        self.tokenizer = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(length=None)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        encoded = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encoded], dtype=np.int64)
        outputs = self.session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        last_hidden = outputs[0]
        mask = attention_mask[..., None].astype(np.float32)
        pooled = (last_hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-9)


class _SemanticEngine:
    """Singleton semantic embedding engine with multi-tier offline/online loading."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._backend: Any = None
        self._backend_name = "uninitialized"

    def _init_backend(self) -> None:
        home = Path.home()

        # Tier 1: Domain fine-tuned resume-job-matcher MiniLM from local HF cache
        hf_hub = home / ".cache" / "huggingface" / "hub" / "models--anass1209--resume-job-matcher-all-MiniLM-L6-v2" / "snapshots"
        if hf_hub.exists():
            snapshots = [p for p in hf_hub.iterdir() if p.is_dir() and (p / "model.safetensors").exists()]
            if snapshots:
                try:
                    self._backend = _build_pytorch_minilm(snapshots[0])
                    self._backend_name = "anass1209/resume-job-matcher-all-MiniLM-L6-v2 (PyTorch)"
                    return
                except Exception:
                    pass

        # Tier 2: ONNX all-MiniLM-L6-v2 from local Chroma cache
        onnx_dir = home / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"
        if (onnx_dir / "model.onnx").exists() and (onnx_dir / "tokenizer.json").exists():
            try:
                self._backend = _OnnxMiniLMEmbedder(onnx_dir)
                self._backend_name = "all-MiniLM-L6-v2 (ONNX)"
                return
            except Exception:
                pass

        # Tier 3: TF-IDF statistical cosine fallback
        self._backend = None
        self._backend_name = "TF-IDF Cosine Fallback"

    def get_backend_name(self) -> str:
        with self._lock:
            if self._backend_name == "uninitialized":
                self._init_backend()
            return self._backend_name

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute normalized cosine similarity in [0.0, 1.0] between two texts."""
        a = (text_a or "").strip()
        b = (text_b or "").strip()
        if not a or not b:
            return 0.0

        with self._lock:
            if self._backend_name == "uninitialized":
                self._init_backend()
            backend = self._backend

        if backend is not None:
            chunks_a = _chunk_text(a, max_words=240)
            chunks_b = _chunk_text(b, max_words=240)
            emb_a = backend.encode(chunks_a)
            emb_b = backend.encode(chunks_b)
            import numpy as np

            vec_a = emb_a.mean(axis=0)
            vec_b = emb_b.mean(axis=0)
            vec_a = vec_a / max(float(np.linalg.norm(vec_a)), 1e-9)
            vec_b = vec_b / max(float(np.linalg.norm(vec_b)), 1e-9)
            raw_cos = float(np.dot(vec_a, vec_b))
            return max(0.0, min(1.0, raw_cos))

        return _pure_tfidf_cosine(a, b)

    def skill_similarity_matrix(self, skills_a: list[str], skills_b: list[str]) -> list[list[float]]:
        """Compute pairwise cosine similarity matrix between two skill lists."""
        if not skills_a or not skills_b:
            return []

        with self._lock:
            if self._backend_name == "uninitialized":
                self._init_backend()
            backend = self._backend

        if backend is not None:
            import numpy as np

            ea = backend.encode(skills_a)
            eb = backend.encode(skills_b)
            return np.matmul(ea, eb.T).tolist()

        return _pure_char_tfidf_matrix(skills_a, skills_b)


def _tfidf_tokens(text: str) -> list[str]:
    words = [w for w in re.findall(r"(?u)\b\w\w+\b", text.lower()) if w not in ENGLISH_STOP_WORDS]
    ngrams = list(words)
    for i in range(len(words) - 1):
        ngrams.append(f"{words[i]} {words[i + 1]}")
    return ngrams


def _pure_tfidf_cosine(text_a: str, text_b: str) -> float:
    """Pure-Python 2-doc TF-IDF (1-2 ngrams) cosine similarity (zero sklearn/numpy)."""
    toks_a = _tfidf_tokens(text_a)
    toks_b = _tfidf_tokens(text_b)
    if not toks_a or not toks_b:
        return 0.0
    ca = Counter(toks_a)
    cb = Counter(toks_b)
    vocab = set(ca.keys()) | set(cb.keys())
    va: dict[str, float] = {}
    vb: dict[str, float] = {}
    for term in vocab:
        df = (1 if term in ca else 0) + (1 if term in cb else 0)
        idf = math.log((1.0 + 2.0) / (1.0 + df)) + 1.0
        if term in ca:
            va[term] = ca[term] * idf
        if term in cb:
            vb[term] = cb[term] * idf
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    dot = sum(va[t] * vb[t] for t in va if t in vb)
    return max(0.0, min(1.0, dot / (na * nb)))


def _pure_char_tfidf_matrix(skills_a: list[str], skills_b: list[str]) -> list[list[float]]:
    """Pure-Python character n-gram (2..4) cosine matrix for skill lists."""
    def char_ngrams(s: str) -> Counter[str]:
        padded = f" {s.lower()} "
        grams: list[str] = []
        for n in (2, 3, 4):
            for i in range(max(0, len(padded) - n + 1)):
                grams.append(padded[i : i + n])
        return Counter(grams)

    all_items = skills_a + skills_b
    counters = [char_ngrams(item) for item in all_items]
    n_docs = len(counters)
    df: Counter[str] = Counter()
    for c in counters:
        for term in c.keys():
            df[term] += 1

    vecs: list[dict[str, float]] = []
    for c in counters:
        raw = {t: cnt * (math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0) for t, cnt in c.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        vecs.append({t: v / norm for t, v in raw.items()})

    va_list = vecs[: len(skills_a)]
    vb_list = vecs[len(skills_a) :]
    matrix: list[list[float]] = []
    for va in va_list:
        row: list[float] = []
        for vb in vb_list:
            row.append(sum(va[t] * vb[t] for t in va if t in vb))
        matrix.append(row)
    return matrix


_SEMANTIC_ENGINE = _SemanticEngine()


def _chunk_text(text: str, max_words: int = 240) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    step = max(max_words - 40, 120)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + max_words])
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


def _calibrate_semantic_score(raw_cosine: float, backend_name: str) -> float:
    """Map raw cosine similarity onto an intuitive 0-100 percentage scale."""
    if "TF-IDF" in backend_name:
        # TF-IDF lexical cosine values between resume & JD usually lie in [0.05, 0.55]
        scaled = (raw_cosine - 0.04) / (0.50 - 0.04)
    else:
        # Fine-tuned MiniLM cosine similarity usually spans ~0.18 (unrelated) to ~0.82 (strong)
        scaled = (raw_cosine - 0.16) / (0.78 - 0.16)
    return round(max(0.0, min(100.0, scaled * 100.0)), 1)


def _detect_keyword_stuffing(raw_text: str, skills: list[str]) -> list[str]:
    """Flag unnaturally repeated skill tokens so spam doesn't game ATS scores."""
    flagged: list[str] = []
    lower = raw_text.lower()
    word_count = max(len(lower.split()), 1)
    for skill in skills:
        escaped = re.escape(skill.lower())
        occurrences = len(re.findall(rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])", lower))
        if occurrences >= 12 or (occurrences >= 7 and occurrences / word_count > 0.05):
            flagged.append(f"{skill} ({occurrences}x)")
    return flagged


def _evaluate_experience(candidate_years: float, min_years: float, has_highlights: bool) -> dict[str, Any]:
    """Compare candidate years of experience against JD minimum years."""
    if min_years <= 0:
        score = 92.0 if (candidate_years > 0 or has_highlights) else 72.0
        status = "No minimum years specified in JD"
    elif candidate_years >= min_years:
        score = 100.0
        status = f"Meets/exceeds requirement ({candidate_years:.1f} yrs vs {min_years:.1f}+ yrs)"
    elif candidate_years > 0:
        ratio = candidate_years / min_years
        score = round(min(94.0, ratio * 92.0), 1)
        status = f"Partial experience match ({candidate_years:.1f} yrs vs {min_years:.1f}+ yrs)"
    else:
        score = 25.0 if has_highlights else 15.0
        status = f"Years of experience not clearly detected (JD asks {min_years:.1f}+ yrs)"

    return {
        "score": round(score, 1),
        "candidate_years": candidate_years,
        "required_years": min_years,
        "status": status,
    }


def _evaluate_education(
    candidate_level: str,
    required_level: str,
    candidate_certs: list[str],
    required_certs: list[str],
) -> dict[str, Any]:
    """Compare candidate degree level & certifications against JD expectations."""
    c_rank = DEGREE_RANK.get(candidate_level, 0)
    r_rank = DEGREE_RANK.get(required_level, 0)

    if r_rank == 0:
        base_score = 90.0 if c_rank >= 2 else (80.0 if candidate_certs else 74.0)
        status = "No explicit degree requirement stated in JD"
    elif c_rank >= r_rank:
        base_score = 100.0
        status = f"Meets degree requirement ({candidate_level.title()} >= {required_level.title()})"
    elif c_rank == r_rank - 1 and c_rank > 0:
        base_score = 68.0
        status = f"One level below stated degree ({candidate_level.title()} vs {required_level.title()})"
    elif c_rank == 0:
        base_score = 32.0
        status = f"Degree not clearly detected (JD requests {required_level.title()})"
    else:
        base_score = 42.0
        status = f"Degree gap ({candidate_level.title()} vs {required_level.title()})"

    # Certification bonus / gap check
    matched_certs = [c for c in required_certs if c in candidate_certs]
    missing_certs = [c for c in required_certs if c not in candidate_certs]
    if required_certs:
        cert_ratio = len(matched_certs) / len(required_certs)
        final_score = round(0.8 * base_score + 0.2 * (cert_ratio * 100.0), 1)
    else:
        bonus = 5.0 if candidate_certs and base_score < 100.0 else 0.0
        final_score = round(min(100.0, base_score + bonus), 1)

    return {
        "score": final_score,
        "candidate_degree": candidate_level,
        "required_degree": required_level,
        "matched_certifications": matched_certs,
        "missing_certifications": missing_certs,
        "status": status,
    }


def compute_match(
    resume_profile: dict[str, Any],
    job_profile: dict[str, Any],
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute transparent hybrid resume-vs-JD compatibility report."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if k in w and isinstance(v, (int, float)) and v >= 0:
                w[k] = float(v)
    total_w = sum(w.values()) or 1.0
    w = {k: v / total_w for k, v in w.items()}

    cand_tech = [normalize_skill_name(s) for s in resume_profile.get("technical_skills", [])]
    cand_soft = [normalize_skill_name(s) for s in resume_profile.get("soft_skills", [])]
    cand_all = list(dict.fromkeys(cand_tech + cand_soft))
    cand_set = {s.lower() for s in cand_all}

    req_skills = [normalize_skill_name(s) for s in job_profile.get("required_skills", [])]
    pref_skills = [normalize_skill_name(s) for s in job_profile.get("preferred_skills", [])]
    jd_soft = [normalize_skill_name(s) for s in job_profile.get("soft_skills", [])]

    # Precompute dense skill embedding similarities for unknown/fuzzy semantic transfer
    missing_req_candidates = [s for s in req_skills if s.lower() not in cand_set]
    sem_matrix = _SEMANTIC_ENGINE.skill_similarity_matrix(missing_req_candidates, cand_tech)

    matched_required: list[str] = []
    related_required: list[dict[str, Any]] = []
    missing_required: list[str] = []

    req_points = 0.0
    miss_idx = 0
    for req in req_skills:
        if req.lower() in cand_set:
            matched_required.append(req)
            req_points += 1.0
            continue

        # Check explicit skill transfer graph first, then neural embedding similarity
        graph_related = find_related_skills(req, cand_tech)
        sem_best_skill = ""
        sem_best_sim = 0.0
        if sem_matrix and miss_idx < len(sem_matrix) and cand_tech:
            row = sem_matrix[miss_idx]
            if row:
                best_j = max(range(len(row)), key=lambda j: row[j])
                sem_best_sim = float(row[best_j])
                sem_best_skill = cand_tech[best_j]
        miss_idx += 1

        if graph_related:
            related_required.append(
                {
                    "required_skill": req,
                    "candidate_related": graph_related[:2],
                    "reason": "Transferable skill family",
                }
            )
            req_points += 0.55
        elif sem_best_sim >= 0.66 and sem_best_skill:
            related_required.append(
                {
                    "required_skill": req,
                    "candidate_related": [sem_best_skill],
                    "reason": f"Semantic similarity ({sem_best_sim:.2f})",
                }
            )
            req_points += 0.5
        else:
            missing_required.append(req)

    # Preferred & soft skills evaluation
    matched_preferred: list[str] = []
    missing_preferred: list[str] = []
    for pref in pref_skills:
        if pref.lower() in cand_set:
            matched_preferred.append(pref)
        else:
            missing_preferred.append(pref)

    matched_soft = [s for s in jd_soft if s.lower() in cand_set]
    missing_soft = [s for s in jd_soft if s.lower() not in cand_set]

    if req_skills:
        req_score = (req_points / len(req_skills)) * 100.0
    else:
        # Fallback if JD listed no recognized canonical tech skills
        req_score = 70.0 if cand_tech else 35.0

    bonus_pool = pref_skills + jd_soft
    if bonus_pool:
        bonus_hits = len(matched_preferred) + len(matched_soft)
        bonus_score = (bonus_hits / len(bonus_pool)) * 100.0
        skill_score = round(0.82 * req_score + 0.18 * bonus_score, 1)
    else:
        skill_score = round(req_score, 1)

    # Keyword match check on non-taxonomy domain keywords
    resume_lower = (resume_profile.get("raw_text") or "").lower()
    jd_keywords = job_profile.get("keywords", [])
    matched_keywords = [kw for kw in jd_keywords if re.search(rf"\b{re.escape(kw)}\b", resume_lower)]
    missing_keywords = [kw for kw in jd_keywords if kw not in matched_keywords]

    # Dense neural semantic similarity (full document + section alignment)
    resume_raw = resume_profile.get("raw_text", "")
    jd_raw = job_profile.get("raw_text", "")
    backend_name = _SEMANTIC_ENGINE.get_backend_name()

    doc_cosine = _SEMANTIC_ENGINE.similarity(resume_raw, jd_raw)
    exp_text = " ".join(resume_profile.get("experience_highlights", [])) or resume_raw
    resp_text = " ".join(job_profile.get("responsibilities", [])) or jd_raw
    section_cosine = _SEMANTIC_ENGINE.similarity(exp_text, resp_text)

    blended_cosine = 0.62 * doc_cosine + 0.38 * section_cosine
    semantic_score = _calibrate_semantic_score(blended_cosine, backend_name)

    exp_eval = _evaluate_experience(
        candidate_years=float(resume_profile.get("total_years_experience", 0.0)),
        min_years=float(job_profile.get("min_years_experience", 0.0)),
        has_highlights=bool(resume_profile.get("experience_highlights")),
    )
    edu_eval = _evaluate_education(
        candidate_level=str(resume_profile.get("highest_degree_level", "unknown")),
        required_level=str(job_profile.get("required_degree_level", "unknown")),
        candidate_certs=list(resume_profile.get("certifications", [])),
        required_certs=list(job_profile.get("certifications", [])),
    )

    overall_score = round(
        w["skills"] * skill_score
        + w["semantic"] * semantic_score
        + w["experience"] * exp_eval["score"]
        + w["education"] * edu_eval["score"],
        1,
    )

    if overall_score >= VERDICT_THRESHOLDS["strong"]:
        verdict = "Strong Match"
        verdict_tier = "strong"
    elif overall_score >= VERDICT_THRESHOLDS["partial"]:
        verdict = "Partial Match"
        verdict_tier = "partial"
    else:
        verdict = "Weak Match"
        verdict_tier = "weak"

    stuffing_flags = _detect_keyword_stuffing(resume_raw, cand_tech)

    # Skills-in-context check: verify which matched skills are backed by Experience/Projects
    sections = resume_profile.get("sections", {})
    context_scope = "\n".join(
        [sections.get("experience", ""), sections.get("projects", ""), sections.get("summary", "")]
    ).lower()
    verified_in_context = [s for s in matched_required if context_scope and s.lower() in context_scope]
    skills_only_listed = [s for s in matched_required if s not in verified_in_context]

    integrity = resume_profile.get("integrity_audit") or {}
    risk_level = integrity.get("risk_level", "clean")
    shortlist_blocked = False
    clean_verdict = verdict
    if risk_level == "critical":
        verdict = "Fake / Tampered — Rejected"
        verdict_tier = "fraud"
        shortlist_blocked = True
    elif risk_level == "warning":
        verdict = f"{verdict} (Flagged)"

    return {
        "job_title": job_profile.get("title", "Target Job Role"),
        "overall_score": overall_score,
        "verdict": verdict,
        "clean_verdict": clean_verdict,
        "verdict_tier": verdict_tier,
        "shortlist_blocked": shortlist_blocked,
        "integrity_summary": {
            "authenticity_score": integrity.get("authenticity_score", 100),
            "authenticity_verdict": integrity.get("authenticity_verdict", "Verified Authentic"),
            "risk_level": risk_level,
            "is_fake_or_tampered": bool(integrity.get("is_fake_or_tampered", False)),
            "flags_count": len(integrity.get("flags", [])),
        },
        "weights": {k: round(v * 100, 1) for k, v in w.items()},
        "sub_scores": {
            "skills": skill_score,
            "semantic": semantic_score,
            "experience": exp_eval["score"],
            "education": edu_eval["score"],
        },
        "semantic_details": {
            "backend": backend_name,
            "document_cosine": round(doc_cosine, 4),
            "responsibility_cosine": round(section_cosine, 4),
            "blended_cosine": round(blended_cosine, 4),
        },
        "skills_breakdown": {
            "matched_required": matched_required,
            "verified_in_context": verified_in_context,
            "skills_only_listed": skills_only_listed,
            "related_required": related_required,
            "missing_required": missing_required,
            "matched_preferred": matched_preferred,
            "missing_preferred": missing_preferred,
            "matched_soft": matched_soft,
            "missing_soft": missing_soft,
            "matched_keywords": matched_keywords[:8],
            "missing_keywords": missing_keywords[:8],
        },
        "experience_alignment": exp_eval,
        "education_alignment": edu_eval,
        "ats_health": {
            "keyword_stuffing_warnings": stuffing_flags,
            "verified_in_context_count": len(verified_in_context),
            "skills_only_listed_count": len(skills_only_listed),
            "anti_stuffing_note": (
                "Potential keyword repetition detected; unique skill coverage scoring protected fairness."
                if stuffing_flags
                else "Natural keyword distribution; deduplicated skill + context verification applied."
            ),
        },
    }
