"""
Compares pairs of embedding models query by query, and says whether each difference is more than luck.

For each pair it prints the difference in nDCG@10 on SciFact, on NFCorpus and on their average.
The idea is to resample the queries of each dataset at random, with replacement, 5,000 times,
and recompute the average difference each time.
The middle 95% of those recomputed differences is the interval.
When the interval does not include 0, the difference is unlikely to be luck.

Usage, from the repository root:
    uv run python docs/blog/posts/embedding-benchmark/compare_round2.py docs/blog/posts/embedding-benchmark/results-round2
"""

import json
import random
import sys
from pathlib import Path

new_results = Path(sys.argv[1])
earlier_results = Path(__file__).resolve().parent / "results"


def earlier(dataset: str, model: str) -> Path:
    """The first round's result file for one model on one dataset."""
    return earlier_results / f"v2_{dataset}_{model}_tokens256.json"


def scores_by_query(path: Path) -> dict[str, float]:
    """Return each query's nDCG@10 from one result file."""
    return {query: scores["ndcg@10"] for query, scores in json.loads(path.read_text())["variants"][0]["per_query"].items()}


# Each pair is (first model's file, second model's file) per dataset; the difference is first minus second.
PAIRS = {
    "DenseOn vs granite-small (the default)": {
        dataset: (new_results / f"{dataset}_DenseOn_queryonly.json", earlier(dataset, "granite-embedding-small-english-r2"))
        for dataset in ("scifact", "nfcorpus")},
    "DenseOn vs granite-english-r2": {
        dataset: (new_results / f"{dataset}_DenseOn_queryonly.json", earlier(dataset, "granite-embedding-english-r2"))
        for dataset in ("scifact", "nfcorpus")},
    "granite-english-r2 vs granite-small (the default)": {
        dataset: (earlier(dataset, "granite-embedding-english-r2"), earlier(dataset, "granite-embedding-small-english-r2"))
        for dataset in ("scifact", "nfcorpus")},
    "mxbai-embed-large vs granite-small (the default)": {
        dataset: (new_results / f"{dataset}_mxbai-embed-large-v1.json", earlier(dataset, "granite-embedding-small-english-r2"))
        for dataset in ("scifact", "nfcorpus")},
    "DenseOn with its document prompt vs without": {
        dataset: (new_results / f"{dataset}_DenseOn_withdoc.json", new_results / f"{dataset}_DenseOn_queryonly.json")
        for dataset in ("scifact", "nfcorpus")},
}

rng = random.Random(0)
for name, by_dataset in PAIRS.items():
    differences = {}
    for dataset, (first, second) in by_dataset.items():
        first_scores, second_scores = scores_by_query(first), scores_by_query(second)
        differences[dataset] = [first_scores[query] - second_scores[query] for query in first_scores]
    resampled = []
    for _ in range(5000):
        dataset_means = [sum(rng.choice(diffs) for _ in diffs) / len(diffs) for diffs in differences.values()]
        resampled.append(sum(dataset_means) / len(dataset_means))
    resampled.sort()
    average = sum(sum(diffs) / len(diffs) for diffs in differences.values()) / len(differences)
    per_dataset = ", ".join(f"{dataset} {sum(diffs) / len(diffs):+.4f}" for dataset, diffs in differences.items())
    print(f"{name}: average {average:+.4f} (95% interval {resampled[125]:+.4f} to {resampled[4874]:+.4f}); {per_dataset}")
