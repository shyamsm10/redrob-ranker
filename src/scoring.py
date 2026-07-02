"""
Hybrid candidate-JD fit scorer.

Why this architecture (not a pure LLM-ranker):
- The challenge's compute constraints are CPU-only, no network, 5 minutes for
  100K candidates. An LLM call per candidate is off the table.
- The JD is fixed and known in advance, so we hand-distill it into a
  structured requirement model (jd_profile.py) once, offline. This *is* the
  "understanding the role" step a recruiter does mentally before they ever
  open a resume.
- Final score = weighted hybrid of:
    1. Concept-evidence score  (rule-based, traceable: did this person
       actually DO the things, in their career history / skills / summary,
       not just list a keyword)
    2. TF-IDF semantic similarity (catches paraphrase / adjacent language
       the rule lexicon might miss, e.g. "search relevance" vs "ranking")
    3. Career trajectory & seniority fit (YoE band, title relevance,
       recency-of-coding, job-hopping pattern, consulting-only career,
       research-only career, CV/speech/robotics-without-NLP)
    4. Explicit "do NOT want" disqualifiers from the JD (hard penalties)
    5. Redrob behavioral signal modifier (multiplicative 0.55x-1.15x):
       availability, responsiveness, recency of activity, reliability
- Honeypot/impossible profiles are filtered upstream (honeypot.py) before
  this scorer ever sees them, so they cannot game the top 100.
"""
import re
import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from jd_profile import (
    MUST_HAVE_CONCEPTS, NICE_TO_HAVE_CONCEPTS, PRODUCTION_ML_SIGNALS,
    RESEARCH_ONLY_SIGNALS, CV_SPEECH_ROBOTICS_SIGNALS, NLP_IR_SIGNALS,
    LEADERSHIP_TITLES_NO_CODE, CONSULTING_FIRMS, RELEVANT_TITLE_KEYWORDS,
    IDEAL_YOE_MIN, IDEAL_YOE_MAX, SOFT_YOE_MIN, SOFT_YOE_MAX,
    PREFERRED_LOCATIONS, PREFERRED_COUNTRY,
    PREFERRED_NOTICE_DAYS_MAX_GOOD, PREFERRED_NOTICE_DAYS_HARD_CAP,
    RECENT_AI_ONLY_MONTHS_THRESHOLD, LEADERSHIP_NO_CODE_MONTHS_THRESHOLD,
    JD_FULL_TEXT_FILE,
)

TODAY = datetime.date.today()


def _candidate_text_blob(c: dict) -> str:
    """All free text we trust for semantic/concept matching."""
    p = c.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    for ch in c.get("career_history", []) or []:
        parts.append(ch.get("title", ""))
        parts.append(ch.get("description", ""))
    for sk in c.get("skills", []) or []:
        parts.append(sk.get("name", ""))
    return " \n ".join(parts).lower()


def _contains_any(text: str, phrases) -> bool:
    return any(p in text for p in phrases)


def _count_any(text: str, phrases) -> int:
    return sum(1 for p in phrases if p in text)


def _concept_evidence_score(text: str, skill_names_lower: set):
    """For each MUST_HAVE concept, check evidence in text OR explicit skill name.
    Returns (fraction_of_must_haves_covered, per-concept dict, nice_to_have_count)."""
    must_hits = {}
    for concept, phrases in MUST_HAVE_CONCEPTS.items():
        hit = _contains_any(text, phrases) or any(
            any(p in s for p in phrases) for s in skill_names_lower
        )
        must_hits[concept] = hit
    must_coverage = sum(must_hits.values()) / len(MUST_HAVE_CONCEPTS)

    nice_hits = {}
    for concept, phrases in NICE_TO_HAVE_CONCEPTS.items():
        nice_hits[concept] = _contains_any(text, phrases) or any(
            any(p in s for p in phrases) for s in skill_names_lower
        )
    nice_coverage = sum(nice_hits.values()) / len(NICE_TO_HAVE_CONCEPTS)

    return must_coverage, must_hits, nice_coverage, nice_hits


def _title_is_engineering_relevant(title: str) -> bool:
    t = title.lower()
    return any(k in t for k in RELEVANT_TITLE_KEYWORDS)


SENIOR_WORDS = ["senior", "staff", "lead", "principal"]
JUNIOR_WORDS = ["junior", "intern", "trainee", "associate"]


def _seniority_alignment(title: str, yoe: float) -> float:
    """+0.1 if title's seniority word matches YoE band, -0.1 if it clashes."""
    t = (title or "").lower()
    if yoe is None:
        return 0.0
    if any(w in t for w in SENIOR_WORDS):
        return 0.1 if yoe >= 5 else -0.1
    if any(w in t for w in JUNIOR_WORDS):
        return 0.1 if yoe <= 3 else -0.1
    return 0.0


def _career_trajectory_features(c: dict):
    """Returns dict of derived career-trajectory signals used for fit + disqualifiers."""
    history = sorted(
        (c.get("career_history") or []),
        key=lambda h: h.get("start_date") or "0000-00-00",
    )
    profile = c.get("profile", {})
    current_title = (profile.get("current_title") or "").lower()
    yoe = profile.get("years_of_experience", 0) or 0

    # consulting-only career
    companies = [h.get("company", "").lower() for h in history]
    all_consulting = bool(history) and all(
        any(cf in comp for cf in CONSULTING_FIRMS) for comp in companies
    )
    currently_consulting_with_prior_product = (
        any(cf in current_title for cf in []) or
        (history and any(cf in companies[-1] for cf in CONSULTING_FIRMS)
         and not all_consulting)
    )

    # research-only career (no production deployment signal anywhere)
    full_text = _candidate_text_blob(c)
    has_research_signal = _contains_any(full_text, RESEARCH_ONLY_SIGNALS)
    has_production_signal = _contains_any(full_text, PRODUCTION_ML_SIGNALS) or _contains_any(
        full_text, ["deployed", "production", "shipped", "launched", "users", "scale"]
    )
    research_only = has_research_signal and not has_production_signal

    # CV/speech/robotics specialization without NLP/IR exposure
    cv_speech_signal = _contains_any(full_text, CV_SPEECH_ROBOTICS_SIGNALS)
    nlp_ir_signal = _contains_any(full_text, NLP_IR_SIGNALS)
    cv_without_nlp = cv_speech_signal and not nlp_ir_signal

    # leadership/architect titles without recent coding (>18mo)
    leadership_no_code = False
    if history:
        most_recent = history[-1]
        title_l = (most_recent.get("title") or "").lower()
        if any(k in title_l for k in LEADERSHIP_TITLES_NO_CODE):
            sd = most_recent.get("start_date")
            try:
                sdt = datetime.date.fromisoformat(sd)
                months_in_role = (TODAY.year - sdt.year) * 12 + (TODAY.month - sdt.month)
                if months_in_role > LEADERSHIP_NO_CODE_MONTHS_THRESHOLD:
                    leadership_no_code = True
            except (ValueError, TypeError):
                pass

    # recent-only shallow AI experience: AI/LLM keywords ONLY appear in a role
    # shorter than threshold, with no earlier ML evidence in career history
    recent_only_ai = False
    if history:
        most_recent = history[-1]
        recent_desc = (most_recent.get("description") or "").lower()
        recent_is_ai = _contains_any(recent_desc, ["langchain", "openai", "gpt", "llm", "rag"])
        recent_dur = most_recent.get("duration_months", 999) or 999
        earlier_text = " ".join((h.get("description") or "").lower() for h in history[:-1])
        earlier_has_ml = _contains_any(
            earlier_text,
            ["machine learning", "ml model", "recommendation", "ranking", "nlp",
             "embedding", "retrieval", "classifier", "regression", "deep learning"],
        )
        if recent_is_ai and recent_dur < RECENT_AI_ONLY_MONTHS_THRESHOLD and not earlier_has_ml:
            recent_only_ai = True

    # job hopping: 3+ most recent roles all < 18 months AND title ladder climbing
    job_hopper = False
    if len(history) >= 3:
        last3 = history[-3:]
        durations = [h.get("duration_months", 999) for h in last3]
        if all(d < 18 for d in durations):
            job_hopper = True

    title_relevant = _title_is_engineering_relevant(current_title)

    return {
        "all_consulting": all_consulting,
        "research_only": research_only,
        "cv_without_nlp": cv_without_nlp,
        "leadership_no_code": leadership_no_code,
        "recent_only_ai": recent_only_ai,
        "job_hopper": job_hopper,
        "title_relevant": title_relevant,
        "has_production_signal": has_production_signal,
    }


def _yoe_fit(yoe: float) -> float:
    if yoe is None:
        return 0.3
    if IDEAL_YOE_MIN <= yoe <= IDEAL_YOE_MAX:
        return 1.0
    if SOFT_YOE_MIN <= yoe < IDEAL_YOE_MIN:
        return 0.6 + 0.4 * (yoe - SOFT_YOE_MIN) / (IDEAL_YOE_MIN - SOFT_YOE_MIN)
    if IDEAL_YOE_MAX < yoe <= SOFT_YOE_MAX:
        return 1.0 - 0.5 * (yoe - IDEAL_YOE_MAX) / (SOFT_YOE_MAX - IDEAL_YOE_MAX)
    return 0.15


def _location_fit(profile: dict) -> float:
    loc = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()
    if any(p in loc for p in PREFERRED_LOCATIONS):
        return 1.0
    if country == PREFERRED_COUNTRY:
        return 0.75
    return 0.45  # outside India: case-by-case per JD, not disqualifying


def _behavioral_modifier(signals: dict) -> float:
    """Multiplicative modifier in roughly [0.55, 1.15]."""
    mod = 1.0

    if not signals.get("open_to_work_flag", False):
        mod *= 0.85

    last_active = signals.get("last_active_date")
    try:
        la = datetime.date.fromisoformat(last_active)
        days_inactive = (TODAY - la).days
        if days_inactive > 180:
            mod *= 0.55
        elif days_inactive > 90:
            mod *= 0.75
        elif days_inactive > 30:
            mod *= 0.92
        else:
            mod *= 1.05
    except (ValueError, TypeError):
        mod *= 0.85

    rr = signals.get("recruiter_response_rate")
    if rr is not None:
        mod *= (0.7 + 0.45 * rr)  # 0 -> 0.70x, 1 -> 1.15x

    icr = signals.get("interview_completion_rate")
    if icr is not None and icr < 0.5:
        mod *= 0.9

    oar = signals.get("offer_acceptance_rate")
    if oar is not None and oar != -1 and oar < 0.3:
        mod *= 0.93

    npd = signals.get("notice_period_days")
    if npd is not None:
        if npd <= PREFERRED_NOTICE_DAYS_MAX_GOOD:
            mod *= 1.05
        elif npd > PREFERRED_NOTICE_DAYS_HARD_CAP:
            mod *= 0.85

    pcs = signals.get("profile_completeness_score")
    if pcs is not None and pcs < 50:
        mod *= 0.9

    if not signals.get("verified_email", True):
        mod *= 0.97

    return max(0.4, min(1.2, mod))


def score_candidates(candidates: list, tfidf_max_features: int = 40000):
    """Vectorized-ish scoring over a list of candidate dicts (already de-honeypotted).
    Returns list of dicts with score breakdown, sorted desc by final_score."""

    with open(JD_FULL_TEXT_FILE) as f:
        jd_text = f.read().lower()

    texts = [_candidate_text_blob(c) for c in candidates]

    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features, ngram_range=(1, 2), stop_words="english", min_df=2,
    )
    corpus = texts + [jd_text]
    tfidf = vectorizer.fit_transform(corpus)
    jd_vec = tfidf[-1]
    cand_vecs = tfidf[:-1]
    sims = (cand_vecs @ jd_vec.T).toarray().ravel()
    norms = np.sqrt(cand_vecs.multiply(cand_vecs).sum(axis=1)).A.ravel()
    jd_norm = np.sqrt(jd_vec.multiply(jd_vec).sum())
    denom = (norms * jd_norm)
    denom[denom == 0] = 1e-9
    semantic_sim = sims / denom  # cosine similarity, 0..1ish

    results = []
    for i, c in enumerate(candidates):
        text = texts[i]
        profile = c.get("profile", {})
        signals = c.get("redrob_signals", {}) or {}
        skill_names_lower = {sk.get("name", "").lower() for sk in c.get("skills", []) or []}

        must_cov, must_hits, nice_cov, nice_hits = _concept_evidence_score(text, skill_names_lower)
        traj = _career_trajectory_features(c)
        yoe_fit = _yoe_fit(profile.get("years_of_experience"))
        loc_fit = _location_fit(profile)
        sem = float(semantic_sim[i])

        # --- Composite skill/role fit (0-1) ---
        skill_fit = 0.55 * must_cov + 0.20 * nice_cov + 0.25 * sem

        # --- Career trajectory fit (0-1) ---
        career_fit = 0.5
        if traj["title_relevant"]:
            career_fit += 0.25
        else:
            career_fit -= 0.35  # the literal trap: off-role title, ignore keyword stuffing
        if traj["has_production_signal"]:
            career_fit += 0.2
        career_fit = max(0.0, min(1.0, career_fit)) * 0.5 + 0.5 * yoe_fit
        career_fit += _seniority_alignment(profile.get("current_title"), profile.get("years_of_experience"))
        career_fit = max(0.0, min(1.0, career_fit))

        # --- Hard disqualifier penalties (additive, can drive score very low) ---
        penalty = 0.0
        disqualifiers = []
        if traj["research_only"]:
            penalty += 0.45
            disqualifiers.append("research-only career, no production deployment evidence")
        if traj["recent_only_ai"]:
            penalty += 0.35
            disqualifiers.append("AI experience looks like <12mo LangChain/OpenAI wrapper work with no earlier ML")
        if traj["leadership_no_code"]:
            penalty += 0.3
            disqualifiers.append("architecture/lead title >18mo, likely not hands-on coding recently")
        if traj["all_consulting"]:
            penalty += 0.35
            disqualifiers.append("entire career at consulting/services firms, no product company experience")
        if traj["cv_without_nlp"]:
            penalty += 0.3
            disqualifiers.append("CV/speech/robotics specialist without NLP/IR exposure")
        if traj["job_hopper"]:
            penalty += 0.2
            disqualifiers.append("title-ladder job-hopping pattern (3 consecutive roles <18mo)")
        if not traj["title_relevant"] and must_cov >= 0.5:
            # the explicit trap pattern called out in the JD
            penalty += 0.5
            disqualifiers.append("off-role title with stuffed AI/ML skill list (keyword-stuffing pattern)")

        base = 0.55 * skill_fit + 0.30 * career_fit + 0.15 * loc_fit
        base = max(0.0, base - penalty)

        behavior_mod = _behavioral_modifier(signals)
        final = base * behavior_mod
        final = max(0.0, min(1.0, final))

        results.append({
            "candidate_id": c["candidate_id"],
            "final_score": final,
            "skill_fit": skill_fit,
            "career_fit": career_fit,
            "semantic_sim": sem,
            "must_have_coverage": must_cov,
            "nice_to_have_coverage": nice_cov,
            "behavior_modifier": behavior_mod,
            "penalty": penalty,
            "disqualifiers": disqualifiers,
            "title_relevant": traj["title_relevant"],
            "current_title": profile.get("current_title"),
            "years_of_experience": profile.get("years_of_experience"),
            "current_company": profile.get("current_company"),
            "must_hits": must_hits,
            "nice_hits": nice_hits,
            "location": profile.get("location"),
            "notice_period_days": signals.get("notice_period_days"),
            "recruiter_response_rate": signals.get("recruiter_response_rate"),
            "last_active_date": signals.get("last_active_date"),
        })

    results.sort(key=lambda r: r["final_score"], reverse=True)
    return results
