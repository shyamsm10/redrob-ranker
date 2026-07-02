# Redrob Candidate Ranker

Hybrid, fully local (CPU-only, no network) ranking system for the Intelligent
Candidate Discovery & Ranking Challenge.

## Run
```
pip install -r requirements.txt
python src/rank.py --input data/candidates.jsonl --output outputs/top_100_candidates.csv
```

## Approach
1. **JD understanding** (`src/jd_profile.py`): JD hand-distilled into must-have/nice-to-have
   concepts, disqualifiers, and ideal-candidate envelope (not a keyword list).
2. **Honeypot filtering** (`src/honeypot.py`): internal-consistency checks, calibrated against
   the full 100K pool so legitimate noisy data isn't over-flagged. Excludes ~0.25% of candidates.
3. **Hybrid scoring** (`src/scoring.py`): concept-evidence score + TF-IDF semantic similarity +
   career-trajectory/seniority fit + explicit JD disqualifier penalties (off-role title with
   stuffed AI skills, research-only, consulting-only, recent-LangChain-only, etc.) + behavioral
   signal modifier (recency, responsiveness, reliability).
4. **Reasoning** (`src/reasoning.py`): evidence-grounded 1-2 sentence explanation per candidate.

Runs the full 100K pool in ~60s, well inside the 5min/16GB/CPU-only constraint.

## Reproduce submission
```
python src/rank.py --input data/candidates.jsonl --output outputs/top_100_candidates.csv
```
Place the released `candidates.jsonl` (or `.jsonl.gz`) in `data/`. Runs ~60s on CPU, no network, no GPU.

## Honeypot handling
`src/honeypot.py` filters candidates before scoring using a calibrated multi-signal
consistency check (see file docstring for calibration methodology against the full pool).
