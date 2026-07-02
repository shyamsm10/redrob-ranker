# Redrob Candidate Ranker — Approach

## Problem
Recruiters miss good candidates because keyword filters can't tell skill-list stuffing
from real experience. JD explicitly traps this: off-role titles (HR Manager, Accountant)
with 8-9 "AI skills" should NOT rank above an engineer who never wrote "RAG" but built one.

## Constraints that shaped the design
- CPU-only, no network during ranking, 5 min / 16GB for 100K candidates.
- No labeled honeypot flag in data — must detect via internal consistency.
- => No LLM API calls at inference time. Hybrid TF-IDF + rule-based system, fully local.

## Pipeline
1. **JD → structured requirement model** (one-time, hand-distilled): must-have concepts
   (embeddings/retrieval, vector DB/hybrid search, Python, ranking eval), nice-to-haves,
   explicit disqualifiers (research-only, consulting-only, recent-LangChain-only,
   architect/no-code-18mo, CV/speech without NLP, job-hoppers), ideal YoE/location envelope.
2. **Honeypot filter**: rule checks (date logic, range violations, duration consistency).
   Calibrated empirically against the full 100K pool — naive OR-of-rules over-flagged 25%
   of legitimate candidates due to natural dataset noise; weighted combination requiring
   3+ co-occurring signals lands at 0.25%, consistent with the README's "~80 honeypots".
3. **Hybrid scoring**: concept-evidence score (career history + skills, not just skill list)
   + TF-IDF cosine similarity to JD text + career-trajectory fit (title relevance, YoE band,
   production-deployment evidence) + disqualifier penalties + behavioral signal modifier
   (recency, recruiter response rate, interview/offer reliability).
4. **Reasoning generation**: every ranked candidate gets a concrete, evidence-grounded
   1-2 sentence explanation, not a generic blurb.

## Why hybrid, not pure-LLM or pure-keyword
- Pure keyword search is exactly the trap the JD calls out.
- Pure LLM ranking violates the no-network/CPU-only constraint and isn't auditable at scale.
- Hybrid TF-IDF + explicit rules: fast (100K candidates in ~60s), fully explainable,
  and directly encodes the recruiter judgment the JD describes (who fits despite gaps,
  who doesn't despite buzzwords).

## Result
Top-ranked candidates are engineers/scientists with genuine retrieval/ranking/ML production
evidence (e.g., Search Engineer, Senior ML Engineer, NLP Engineer at relevant companies),
not the keyword-stuffed off-role profiles shown in the sample submission.
