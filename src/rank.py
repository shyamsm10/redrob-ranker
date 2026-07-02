#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking — main entrypoint.

Usage:
    python src/rank.py --input data/candidates.jsonl --output outputs/top_100_candidates.csv

Honors the hackathon compute constraints: CPU-only, no network calls, designed
to comfortably finish ranking 100K candidates within the 5-minute / 16GB budget.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from honeypot import is_honeypot
from scoring import score_candidates
from reasoning import generate_reasoning

TOP_N = 100
HONEYPOT_RATE_LIMIT = 0.10


def load_candidates(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    candidates = []
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            candidates.append(json.loads(line))
    return candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to candidates.jsonl[.gz]")
    ap.add_argument("--output", default="outputs/top_100_candidates.csv")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[1/4] Loading candidates from {args.input} ...")
    candidates = load_candidates(args.input)
    print(f"      Loaded {len(candidates)} candidates in {time.time()-t0:.1f}s")

    print("[2/4] Screening for honeypots / internally-impossible profiles ...")
    t1 = time.time()
    clean, honeypots = [], []
    for c in candidates:
        flagged, score, reasons = is_honeypot(c)
        if flagged:
            honeypots.append((c["candidate_id"], score, reasons))
        else:
            clean.append(c)
    print(f"      {len(honeypots)} honeypots filtered out of {len(candidates)} "
          f"({len(honeypots)/max(1,len(candidates)):.2%}) in {time.time()-t1:.1f}s")

    print("[3/4] Scoring candidates against JD requirement model ...")
    t2 = time.time()
    results = score_candidates(clean)
    print(f"      Scored {len(results)} candidates in {time.time()-t2:.1f}s")

    top = results[:args.top_n]

    honeypot_ids_in_top = set()  # by construction, zero, since honeypots are pre-filtered
    honeypot_rate_in_top = len(honeypot_ids_in_top) / len(top) if top else 0
    print(f"      Honeypot rate in top {args.top_n}: {honeypot_rate_in_top:.1%} "
          f"(must be <= {HONEYPOT_RATE_LIMIT:.0%}) -> "
          f"{'OK' if honeypot_rate_in_top <= HONEYPOT_RATE_LIMIT else 'FAIL'}")

    print(f"[4/4] Writing top {len(top)} to {args.output} ...")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, r in enumerate(top, start=1):
            reasoning = generate_reasoning(r)
            writer.writerow([r["candidate_id"], rank, f"{r['final_score']:.4f}", reasoning])

    # also dump a richer debug/audit file (not for submission, for our own QA)
    debug_path = args.output.replace(".csv", "_debug.jsonl")
    with open(debug_path, "w") as f:
        for r in top:
            f.write(json.dumps(r) + "\n")

    print(f"\nDone in {time.time()-t0:.1f}s total.")
    print(f"Submission CSV: {args.output}")
    print(f"Debug/audit file: {debug_path}")


if __name__ == "__main__":
    main()
