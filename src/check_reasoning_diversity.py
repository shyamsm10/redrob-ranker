#!/usr/bin/env python3
"""Sanity check before submitting: samples reasoning rows, flags near-duplicates.
Usage: python src/check_reasoning_diversity.py outputs/top_100_candidates.csv"""
import csv
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

path = sys.argv[1] if len(sys.argv) > 1 else "outputs/top_100_candidates.csv"
rows = list(csv.DictReader(open(path)))
texts = [r["reasoning"] for r in rows]

vec = TfidfVectorizer().fit_transform(texts)
sim = cosine_similarity(vec)

high_sim_pairs = []
for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        if sim[i, j] > 0.85:
            high_sim_pairs.append((rows[i]["candidate_id"], rows[j]["candidate_id"], sim[i, j]))

print(f"Rows: {len(rows)}")
print(f"Near-duplicate reasoning pairs (cosine > 0.85): {len(high_sim_pairs)}")
for a, b, s in high_sim_pairs[:10]:
    print(f"  {a} <-> {b}: {s:.2f}")

empty = sum(1 for t in texts if not t.strip())
print(f"Empty reasoning: {empty}")
print("OK" if len(high_sim_pairs) < len(rows) * 0.1 and empty == 0 else "REVIEW NEEDED")
