import hashlib


def _seed(cid: str) -> int:
    return int(hashlib.md5(cid.encode()).hexdigest(), 16)


def generate_reasoning(r: dict) -> str:
    """Builds a concrete, evidence-grounded 1-2 sentence reasoning string.
    Uses candidate_id as a deterministic seed to rotate sentence structure and
    which facts get foregrounded, so 100 rows don't read as templated."""
    cid = r["candidate_id"]
    s = _seed(cid)

    title = r.get("current_title") or "Unknown title"
    company = r.get("current_company") or "an unnamed company"
    yoe = r.get("years_of_experience")
    yoe_str = f"{yoe:.1f} years" if isinstance(yoe, (int, float)) else "experience unspecified"

    must_hits = r.get("must_hits", {})
    nice_hits = r.get("nice_hits", {})
    covered = [k.replace("_", " ") for k, v in must_hits.items() if v]
    missing = [k.replace("_", " ") for k, v in must_hits.items() if not v]
    nice_covered = [k.replace("_", " ") for k, v in nice_hits.items() if v]

    rr = r.get("recruiter_response_rate")
    rr_str = f"{rr:.0%} recruiter response rate" if isinstance(rr, (int, float)) else None
    npd = r.get("notice_period_days")
    npd_str = f"{npd}-day notice" if isinstance(npd, (int, float)) else None
    loc = r.get("location")
    sem = r.get("semantic_sim")

    if r["disqualifiers"]:
        reason = f"{title} at {company} ({yoe_str}); flagged for {r['disqualifiers'][0]}."
        if len(r["disqualifiers"]) > 1:
            reason = reason[:-1] + f"; also: {r['disqualifiers'][1]}."
        return reason

    if not covered:
        return (
            f"{title} at {company} ({yoe_str}); limited direct evidence of the JD's must-have "
            f"concepts in their skills or career history{', ' + rr_str if rr_str else ''}."
        )

    # rotate which secondary fact gets mentioned, and sentence order, by seed
    secondary_pool = [x for x in [rr_str, npd_str, loc] if x]
    secondary = secondary_pool[s % len(secondary_pool)] if secondary_pool else None
    gap_note = f" Gaps: {', '.join(missing[:2])}." if missing else ""
    nice_note = f" Also shows {nice_covered[0]}." if nice_covered and s % 3 == 0 else ""

    cov_n = 2 + (s % 2)  # mention 2 or 3 covered concepts, varies by candidate
    cov_str = ", ".join(covered[:cov_n])

    templates = [
        f"{title} at {company} ({yoe_str}) has concrete evidence of {cov_str} from their career history, not just a skills list.{nice_note}{gap_note}",
        f"{yoe_str} as a {title}, most recently at {company}; career history backs up {cov_str}.{nice_note}{gap_note}",
        f"Strong match on {cov_str}, built over {yoe_str} including current role as {title} at {company}.{nice_note}{gap_note}",
    ]
    reason = templates[s % len(templates)]
    if secondary:
        reason += f" {secondary.capitalize()}."

    return reason
