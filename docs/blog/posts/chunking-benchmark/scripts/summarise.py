"""Turn bench.py result files into one Markdown table, with paired bootstrap intervals against a baseline.

Usage: python summarise.py BASELINE RESULT_JSON [RESULT_JSON ...]
The bootstrap resamples papers (not questions), because questions about the
same paper are not independent. Each interval is the 95% range of the
difference "strategy minus baseline" over 2,000 resamples.
Only questions present in both runs are compared.
"""
import json, random, statistics, sys
from pathlib import Path

baseline_name = sys.argv[1]
runs = {}
for path in sys.argv[2:]:
    for name, run in json.loads(Path(path).read_text()).items():
        runs[f"{name}" if run["summary"]["md"] == "layout" else f"{name} [{run['summary']['md']}]"] = run

def metrics(q):
    return {"mrr": 1 / q["rank"] if q["rank"] else 0.0, "hit": 1.0 if q["rank"] else 0.0,
            "ev1000": q["ev1000"], "ev2500": q["ev2500"],
            "sc1000": q["scoped_ev1000"], "sc2500": q["scoped_ev2500"],
            "full1000": q["full_ev1000"], "full2500": q["full_ev2500"]}

KEYS = ["mrr", "hit", "ev1000", "ev2500", "sc1000", "sc2500", "full1000", "full2500"]
base = {q["qid"]: (q["paper"], metrics(q)) for q in runs[baseline_name]["questions"]}
rng = random.Random(0)

def bootstrap(name, key):
    run = {q["qid"]: metrics(q) for q in runs[name]["questions"]}
    by_paper = {}
    for qid, (paper, m) in base.items():
        if qid in run:
            by_paper.setdefault(paper, []).append(run[qid][key] - m[key])
    papers = list(by_paper)
    point = statistics.mean(d for ds in by_paper.values() for d in ds)
    samples = []
    for _ in range(2000):
        diffs = [d for p in (rng.choice(papers) for _ in papers) for d in by_paper[p]]
        samples.append(statistics.mean(diffs))
    samples.sort()
    return point, samples[50], samples[1949]

print("| strategy | chunks | mean tokens (embedded / body) | paper MRR@10 | paper recall@10 | evidence @1k | evidence @2.5k "
      "| scoped evidence @1k | @2.5k | evidence @1k / @2.5k counting prefix | chunk+embed time (s) | search p50 / p95 (ms) | refs in top 10 |")
print("|" + "---|" * 13)
for name, run in runs.items():
    s, qs = run["summary"], run["questions"]
    m = [metrics(q) for q in qs]
    mean = {k: statistics.mean(x[k] for x in m) for k in KEYS}
    refs = statistics.mean(q["refs_top10"] for q in qs) / 10
    print(f"| {name} | {s['chunks']} | {s['mean_embedded_tokens']:.0f} / {s.get('mean_body_tokens', 0):.0f} | {mean['mrr']:.3f} | {mean['hit']:.3f} "
          f"| {mean['ev1000']:.3f} | {mean['ev2500']:.3f} | {mean['sc1000']:.3f} | {mean['sc2500']:.3f} "
          f"| {mean['full1000']:.3f} / {mean['full2500']:.3f} "
          f"| {s['chunk_seconds']:.0f} + {s['embed_seconds']:.0f} | {s['search_p50'] * 1000:.0f} / {s['search_p95'] * 1000:.0f} | {refs:.1%} |")

print(f"\nDifference from {baseline_name}, with 95% paper-level bootstrap interval:\n")
show = ["mrr", "hit", "ev1000", "ev2500", "sc1000", "sc2500"]
print("| strategy | n | " + " | ".join(show) + " |")
print("|" + "---|" * (len(show) + 2))
for name in runs:
    if name == baseline_name:
        continue
    n = sum(1 for q in runs[name]["questions"] if q["qid"] in base)
    cells = []
    for key in show:
        point, lo, hi = bootstrap(name, key)
        star = "*" if lo > 0 or hi < 0 else ""
        cells.append(f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
    print(f"| {name} | {n} | " + " | ".join(cells) + " |")

q0 = runs[baseline_name]["questions"]
f = [q["findable"] for q in q0]
print(f"\nEvidence findable in the whole extracted paper ({baseline_name}'s Markdown): mean {statistics.mean(f):.3f}, "
      f">=0.9 for {sum(x >= .9 for x in f) / len(f):.1%} of questions, >=0.5 for {sum(x >= .5 for x in f) / len(f):.1%}")
