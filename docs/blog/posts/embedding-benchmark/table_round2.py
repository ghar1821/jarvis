"""
Prints one table of every embedding model tested: the new runs in a results folder, plus the five from the first round.

Each model needs a SciFact and an NFCorpus result to appear.
The table is sorted by the average nDCG@10 over the two datasets.

Usage, from the repository root:
    uv run python docs/blog/posts/embedding-benchmark/table_round2.py docs/blog/posts/embedding-benchmark/results-round2
"""

import glob
import json
import statistics
import sys
from pathlib import Path

new_results = Path(sys.argv[1])
earlier_results = Path(__file__).resolve().parent / "results"


def setup_label(file_stem: str) -> str:
    """Name the prompt setup a run used, from its file name."""
    if file_stem.endswith("_withdoc"):
        return "query and document prompt"
    if file_stem.endswith("_queryonly"):
        return "query prompt only"
    return "as jarvis runs it"


# Group the runs by (model, setup). Each group should hold one SciFact and one NFCorpus result.
runs = {}


def add(path: str, label: str) -> None:
    result = json.loads(Path(path).read_text())
    key = (result["embed_model"], label)
    runs.setdefault(key, {})[result["dataset"]] = result


for path in glob.glob(str(earlier_results / "v2_*_tokens256.json")):
    add(path, "first round")
for path in glob.glob(str(new_results / "*.json")):
    stem = Path(path).stem
    if not stem.startswith(("sanity", "scale")):
        add(path, setup_label(stem))

# Search time with 30,000 chunks in the index, where it was measured.
search_30k = {}
for path in glob.glob(str(earlier_results / "scale30k_*.json")) + glob.glob(str(new_results / "scale30k_*.json")):
    result = json.loads(Path(path).read_text())
    search_30k[result["embed_model"]] = result["dense_search_ms"]["median"]

rows = []
for (model, label), by_dataset in runs.items():
    if set(by_dataset) != {"scifact", "nfcorpus"}:
        continue
    scifact, nfcorpus = by_dataset["scifact"], by_dataset["nfcorpus"]
    scifact_score = scifact["variants"][0]["ndcg@10"]
    nfcorpus_score = nfcorpus["variants"][0]["ndcg@10"]
    rows.append({
        "average": (scifact_score + nfcorpus_score) / 2,
        "model": model,
        "parameters": scifact["embed_parameters"] / 1e6,
        "label": label,
        "scifact": scifact_score,
        "nfcorpus": nfcorpus_score,
        "chunks_per_second": statistics.fmean([scifact["index_chunks_per_second"], nfcorpus["index_chunks_per_second"]]),
        "search_p95": max(scifact["variants"][0]["search_ms_p95"], nfcorpus["variants"][0]["search_ms_p95"]),
        "search_30k": search_30k.get(model),
    })

print("| Average | Model | Parameters (M) | Setup | SciFact | NFCorpus | Chunks/s | Search p95 (ms) | Search at 30k chunks, median (ms) |")
print("|---|---|---|---|---|---|---|---|---|")
for row in sorted(rows, key=lambda r: -r["average"]):
    at_30k = "" if row["search_30k"] is None else f"{row['search_30k']:.0f}"
    print(f"| {row['average']:.4f} | {row['model']} | {row['parameters']:.0f} | {row['label']} | {row['scifact']:.4f} "
          f"| {row['nfcorpus']:.4f} | {row['chunks_per_second']:.0f} | {row['search_p95']:.0f} | {at_30k} |")
