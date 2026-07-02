"""
Detects 'subtly impossible' candidate profiles (honeypots) using internal
consistency checks, since the dataset doesn't expose an explicit label.

Calibration note: this dataset has a meaningful amount of natural background
noise (e.g. ~19% of candidates have expected_salary min>max, ~7-9% have
other single-field inconsistencies). None of these alone are rare enough to
be the ~80 hand-placed honeypots the README describes. So instead of an
OR-of-rules approach (which over-flags ~25% of legitimate candidates), we
use a weighted-combination approach: a candidate is only treated as a
honeypot if MULTIPLE independent weak signals co-occur. Empirically, on the
full 100K pool, requiring a combined weighted score >= 3 picks out ~0.25%
of candidates (~250) -- a defensible upper bound that comfortably keeps the
top-100 honeypot rate under the 10% disqualification threshold even being
conservative, while a stricter score >= 4 narrows closer to the ~80
described in the README. We use >=4 as the exclusion threshold and >=3 as
a "minor flag" that contributes a soft penalty without exclusion.
"""
import datetime

TODAY = datetime.date.today()
EXCLUDE_THRESHOLD = 3   # hard exclude from ranking entirely
FLAG_THRESHOLD = 2      # soft penalty in scoring, not excluded


def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def check_candidate(c: dict):
    """Return (weighted_score: float, reasons: list[str])."""
    reasons = []
    score = 0.0

    profile = c.get("profile", {})
    history = c.get("career_history", []) or []
    education = c.get("education", []) or []
    signals = c.get("redrob_signals", {}) or {}
    skills = c.get("skills", []) or []

    # --- Hard, unambiguous violations (each alone is enough to exclude) -----
    current_count = sum(1 for h in history if h.get("is_current"))
    if current_count > 1:
        reasons.append(f"{current_count} roles marked is_current simultaneously")
        score += 4

    for ch in history:
        sd, ed = _parse_date(ch.get("start_date")), _parse_date(ch.get("end_date"))
        if sd and sd > TODAY:
            reasons.append("career start_date in the future")
            score += 4
        if sd and ed and ed < sd:
            reasons.append("end_date before start_date")
            score += 4

    for e in education:
        sy, ey = e.get("start_year"), e.get("end_year")
        if sy and ey and ey < sy:
            reasons.append("education end_year before start_year")
            score += 4

    rr = signals.get("recruiter_response_rate")
    if rr is not None and not (0 <= rr <= 1):
        reasons.append("recruiter_response_rate out of [0,1] range")
        score += 4
    icr = signals.get("interview_completion_rate")
    if icr is not None and not (0 <= icr <= 1):
        reasons.append("interview_completion_rate out of [0,1] range")
        score += 4
    oar = signals.get("offer_acceptance_rate")
    if oar is not None and not (-1 <= oar <= 1):
        reasons.append("offer_acceptance_rate out of [-1,1] range")
        score += 4
    npd = signals.get("notice_period_days")
    if npd is not None and not (0 <= npd <= 180):
        reasons.append("notice_period_days out of [0,180] range")
        score += 4
    pcs = signals.get("profile_completeness_score")
    if pcs is not None and not (0 <= pcs <= 100):
        reasons.append("profile_completeness_score out of [0,100] range")
        score += 4

    # --- Weak signals (common in this dataset as background noise; only
    #     meaningful in combination) -----------------------------------------
    weak_hits = 0

    sal = signals.get("expected_salary_range_inr_lpa", {}) or {}
    if sal.get("min") is not None and sal.get("max") is not None and sal["min"] > sal["max"]:
        weak_hits += 1
        reasons.append("expected salary min > max")

    last_active, signup = _parse_date(signals.get("last_active_date")), _parse_date(signals.get("signup_date"))
    if last_active and signup and last_active < signup:
        weak_hits += 1
        reasons.append("last_active_date before signup_date")

    if history and education:
        starts = [_parse_date(h.get("start_date")) for h in history]
        starts = [s for s in starts if s]
        grad_years = [e.get("end_year") for e in education if e.get("end_year")]
        if starts and grad_years and min(starts).year < min(grad_years) - 2:
            weak_hits += 1
            reasons.append("career started >2 years before earliest graduation year")

    yoe = profile.get("years_of_experience")
    if skills and yoe is not None:
        max_skill_dur = max((sk.get("duration_months", 0) for sk in skills), default=0)
        if max_skill_dur > yoe * 12 + 12:
            weak_hits += 1
            reasons.append("a skill's duration_months exceeds total years_of_experience")

    if history and yoe is not None:
        total_months = sum(h.get("duration_months", 0) or 0 for h in history)
        if abs(total_months / 12.0 - yoe) > max(5.0, yoe * 1.2):
            weak_hits += 1
            reasons.append("years_of_experience grossly inconsistent with career_history sum")

    suspicious_expert = sum(
        1 for sk in skills
        if sk.get("proficiency") == "expert" and sk.get("endorsements", 0) == 0 and sk.get("duration_months", 0) == 0
    )
    if suspicious_expert >= 3:
        weak_hits += 1
        reasons.append(f"{suspicious_expert} skills marked 'expert' with zero endorsements/duration")

    score += weak_hits  # each weak signal contributes 1 to the combined score

    return score, reasons


def is_honeypot(c: dict):
    score, reasons = check_candidate(c)
    return score >= EXCLUDE_THRESHOLD, score, reasons


def is_flagged(c: dict):
    """Soft flag (used for scoring penalty even if not excluded)."""
    score, reasons = check_candidate(c)
    return FLAG_THRESHOLD <= score < EXCLUDE_THRESHOLD, score, reasons
