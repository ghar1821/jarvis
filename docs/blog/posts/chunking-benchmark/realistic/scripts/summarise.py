"""Turn the realistic-search benchmark's result files into Markdown tables, with paired bootstrap intervals against variant A.

Reads whatever results exist in results/, so it also works on a partial run:
1. litsearch_<variant>.json: LitSearch scores, split by query set and specificity, plus author and title searches.
2. qasper_<variant>.json: Qasper scores, whole library and within the paper, specific and generic questions.
3. beir_<dataset>_<header>.json: SciFact and NFCorpus nDCG@10 with the title or nothing in front.

Each interval is the 95% range of "variant minus A" over 2,000 resamples.
LitSearch and BEIR resample queries; Qasper resamples papers, and the author
searches resample papers. A star marks an interval that excludes zero.
Writes results/summary.txt and prints it. (Not .md: inside the docs folder, a .md file would be taken for a blog post.)

Usage: python -I summarise.py
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, VARIANTS, paired_bootstrap  # noqa: E402

RESULTS = BASE / "results"
ORDER = list(VARIANTS)
lines = []


def out(text=""):
    lines.append(text)


def load(prefix):
    runs = {}
    for variant in ORDER:
        path = RESULTS / f"{prefix}_{variant}.json"
        if path.exists():
            runs[variant] = json.loads(path.read_text())
    return runs


def diff_cell(base_records, records, metric, group_of):
    """Point difference and bootstrap interval of metric(variant) - metric(A), grouped by group_of(record)."""
    base = {r["_id"]: r for r in base_records}
    groups = {}
    for r in records:
        if r["_id"] in base:
            groups.setdefault(group_of(r), []).append(metric(r) - metric(base[r["_id"]]))
    if not groups:
        return "n/a"
    point, low, high = paired_bootstrap(groups)
    star = "*" if low > 0 or high < 0 else ""
    return f"{point:+.3f} [{low:+.3f}, {high:+.3f}]{star}"


def probe_table(runs, title):
    kinds = ["name_title", "surname_topic", "authors", "title"]
    out(f"\n**{title}: author and title searches** (paper found in the top 10, and MRR@10; difference from A, papers resampled)\n")
    out("| variant | " + " | ".join(f"{k} hit@10 / MRR" for k in kinds) + " |")
    out("|---|" + "---|" * len(kinds))
    for variant, run in runs.items():
        cells = []
        for kind in kinds:
            ranks = [p["rank"] for p in run["probes"] if p["kind"] == kind]
            cells.append(f"{statistics.fmean(1.0 if r else 0.0 for r in ranks):.3f} / "
                         f"{statistics.fmean(1 / r if r else 0.0 for r in ranks):.3f}")
        out(f"| {variant} | " + " | ".join(cells) + " |")
    if "A" in runs:
        out("\n| variant | " + " | ".join(f"{k} hit@10 vs A" for k in kinds) + " |")
        out("|---|" + "---|" * len(kinds))
        for variant, run in runs.items():
            if variant == "A":
                continue
            cells = []
            for kind in kinds:
                def recs(r):
                    return [{**p, "_id": p["pid"]} for p in r["probes"] if p["kind"] == kind]
                cells.append(diff_cell(recs(runs["A"]), recs(run), lambda p: 1.0 if p["rank"] else 0.0,
                                       lambda p: p["pid"]))
            out(f"| {variant} | " + " | ".join(cells) + " |")
    # Show a few example queries, so a reader can see what was asked.
    example = next(iter(runs.values()))["probe_queries"][:4]
    out("\nExample queries for one paper: " + "; ".join(f"{q['kind']}: \"{q['query']}\"" for q in example))


def litsearch():
    runs = load("litsearch")
    if not runs:
        out("\n## LitSearch\n\nNo results.")
        return
    queries = {q["qid"]: q for q in json.loads((RESULTS / "litsearch_queries.json").read_text())}
    first = next(iter(runs.values()))["summary"]
    out("\n## LitSearch\n")
    out(f"{first['papers']} papers; {first['queries_scored']} queries with at least one target in the library, "
        f"{first['queries_all_targets']} with all targets in the library (the main set, scored below).\n")
    out("| variant | chunks | recall@5 | recall@10 | any target in top 10 | MRR@10 | index time (s) | search p95 (ms, 10 / 200 chunks) |")
    out("|---|---|---|---|---|---|---|---|")
    for variant, run in runs.items():
        s = run["summary"]
        out(f"| {variant} ({VARIANTS[variant]}) | {s['chunks']} | {s['recall@5']:.3f} | {s['recall@10']:.3f} "
            f"| {s['any@10']:.3f} | {s['mrr@10']:.3f} | {s['index_seconds']:.0f} "
            f"| {s['search_p95_ms_10']:.0f} / {s['search_p95_ms_200']:.0f} |")

    def records(run, subset=lambda q: True):
        return [{**r, "_id": r["qid"]} for r in run["queries"]
                if queries[r["qid"]]["all_targets_in_library"] and subset(queries[r["qid"]])]

    if "A" in runs:
        metrics = ["recall@5", "recall@10", "any@10", "mrr@10"]
        out("\nDifference from A (queries resampled):\n")
        out("| variant | " + " | ".join(metrics) + " |")
        out("|---|" + "---|" * len(metrics))
        for variant, run in runs.items():
            if variant != "A":
                out(f"| {variant} | " + " | ".join(diff_cell(records(runs["A"]), records(run), lambda r, m=m: r[m],
                                                             lambda r: r["qid"]) for m in metrics) + " |")
        subsets = {
            "broad (specificity 0)": lambda q: q["specificity"] == 0,
            "specific (specificity 1)": lambda q: q["specificity"] == 1,
            "from inline citations": lambda q: q["query_set"].startswith("inline"),
            "written by authors": lambda q: q["query_set"].startswith("manual"),
        }
        out("\nrecall@10 by kind of query (value, and difference from A):\n")
        out("| variant | " + " | ".join(f"{name} (n={len(records(runs['A'], f))})" for name, f in subsets.items()) + " |")
        out("|---|" + "---|" * len(subsets))
        for variant, run in runs.items():
            cells = []
            for f in subsets.values():
                value = statistics.fmean(r["recall@10"] for r in records(run, f))
                cell = f"{value:.3f}"
                if variant != "A":
                    cell += " " + diff_cell(records(runs["A"], f), records(run, f), lambda r: r["recall@10"],
                                            lambda r: r["qid"])
                cells.append(cell)
            out(f"| {variant} | " + " | ".join(cells) + " |")
    probe_table(runs, "LitSearch library")


def qasper():
    runs = load("qasper")
    if not runs:
        out("\n## Qasper\n\nNo results.")
        return
    first = next(iter(runs.values()))["summary"]
    out("\n## Qasper\n")
    out(f"259 papers, 825 questions; {first['specific_questions']} specific and "
        f"{825 - first['specific_questions']} generic. References found by: {first['references_found']}. "
        f"Card abstracts found by: {first['abstract_methods']}.\n")
    out("| variant | chunks | right paper in top 10 chunks (all / specific / generic) | MRR@10 | answer found @1k / @2.5k | within paper @1k / @2.5k | index time (s) | search p95 (ms) |")
    out("|---|---|---|---|---|---|---|---|")
    for variant, run in runs.items():
        s = run["summary"]
        out(f"| {variant} ({VARIANTS[variant]}) | {s['chunks']} | {s['all_hit@10']:.3f} / {s['specific_hit@10']:.3f} / "
            f"{s['generic_hit@10']:.3f} | {s['all_mrr@10']:.3f} | {s['all_ev1000']:.3f} / {s['all_ev2500']:.3f} "
            f"| {s['all_scoped_ev1000']:.3f} / {s['all_scoped_ev2500']:.3f} | {s['index_seconds']:.0f} "
            f"| {s['search_p95_ms']:.0f} |")
    if "A" in runs:
        metrics = {
            "hit@10": lambda r: 1.0 if r["rank"] else 0.0,
            "hit@10 specific": None, "hit@10 generic": None,
            "MRR@10": lambda r: 1 / r["rank"] if r["rank"] else 0.0,
            "answer @2.5k": lambda r: r["ev2500"],
            "within paper @1k": lambda r: r["scoped_ev1000"],
            "within paper @2.5k": lambda r: r["scoped_ev2500"],
        }
        out("\nDifference from A (papers resampled):\n")
        out("| variant | " + " | ".join(metrics) + " |")
        out("|---|" + "---|" * len(metrics))
        for variant, run in runs.items():
            if variant == "A":
                continue
            cells = []
            for name, metric in metrics.items():
                subset = (lambda r: r["specific"]) if name.endswith("specific") else \
                         (lambda r: not r["specific"]) if name.endswith("generic") else (lambda r: True)
                metric = metric or metrics["hit@10"]
                base = [{**r, "_id": r["qid"]} for r in runs["A"]["questions"] if subset(r)]
                mine = [{**r, "_id": r["qid"]} for r in run["questions"] if subset(r)]
                cells.append(diff_cell(base, mine, metric, lambda r: r["paper"]))
            out(f"| {variant} | " + " | ".join(cells) + " |")
    probe_table(runs, "Qasper library")


def beir():
    out("\n## SciFact and NFCorpus (abstracts)\n")
    out("| dataset | in front of each chunk | chunks | nDCG@10 | MRR@10 | recall@10 | index time (s) | search p95 (ms) | difference from title (queries resampled) |")
    out("|---|---|---|---|---|---|---|---|---|")
    for dataset in ("scifact", "nfcorpus"):
        loaded = {}
        for header in ("title", "none"):
            path = RESULTS / f"beir_{dataset}_{header}.json"
            if path.exists():
                loaded[header] = json.loads(path.read_text())
        for header, run in loaded.items():
            v = run["variants"][0]
            cell = ""
            if header == "none" and "title" in loaded:
                base = [{"_id": q, **m} for q, m in loaded["title"]["variants"][0]["per_query"].items()]
                mine = [{"_id": q, **m} for q, m in v["per_query"].items()]
                cell = diff_cell(base, mine, lambda r: r["ndcg@10"], lambda r: r["_id"])
            out(f"| {dataset} | {header} | {run['chunks']} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} "
                f"| {run['index_seconds']:.0f} | {v['search_ms_p95']:.0f} | {cell} |")


litsearch()
qasper()
beir()
text = "\n".join(lines)
(RESULTS / "summary.txt").write_text(text + "\n")
print(text)
