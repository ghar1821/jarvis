"""Check the evidence matcher: how much of each Qasper evidence paragraph is found in the PDF's Markdown.

Usage: python validate_matcher.py MD_MODE [N_EXAMPLES]
Prints the distribution of per-paragraph coverage, then examples at several
coverage levels, with the evidence text next to the best-matching stretch of the Markdown.
"""
import json, random, sys, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import norm_words, shingles, covered_words, SHINGLE, BASE

mode = sys.argv[1]
n_examples = int(sys.argv[2]) if len(sys.argv) > 2 else 6
selection = json.loads((BASE / "data/selection.json").read_text())
rows = []
for paper in selection:
    path = BASE / "md" / mode / f"{paper['id']}.md"
    if not path.exists():
        continue
    md = path.read_text()
    md_words = norm_words(md)
    md_shingles = shingles(md_words)
    for q in paper["questions"]:
        for ev_set in q["evidence_sets"]:
            for par in ev_set:
                words = norm_words(par, drop_placeholders=True)
                if len(words) < SHINGLE or par.lstrip().startswith("$$"):
                    continue
                rows.append((covered_words(words, md_shingles) / len(words), paper["id"], par, md))
cov = [r[0] for r in rows]
print(f"{mode}: {len(rows)} evidence paragraphs (with repeats across annotators)")
print(f"mean coverage {statistics.mean(cov):.3f}; >=0.9: {sum(c >= .9 for c in cov) / len(cov):.3f}; "
      f">=0.5: {sum(c >= .5 for c in cov) / len(cov):.3f}; <0.2: {sum(c < .2 for c in cov) / len(cov):.3f}")
random.seed(1)
for lo, hi in ((0.0, 0.2), (0.2, 0.6), (0.6, 0.9), (0.9, 1.01)):
    pool = [r for r in rows if lo <= r[0] < hi]
    for c, aid, par, md in random.sample(pool, min(n_examples // 2, len(pool))):
        # Show the Markdown paragraph that covers the most of this evidence paragraph.
        words = norm_words(par, drop_placeholders=True)
        best = max(md.split("\n\n"), key=lambda block: covered_words(words, shingles(norm_words(block))))
        print(f"\n--- coverage {c:.2f} ({aid}) ---\nQASPER: {par[:400]}")
        if best:
            print(f"PDF   : {best[:400]!r}")
