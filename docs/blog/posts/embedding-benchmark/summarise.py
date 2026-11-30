"""
Prints the blog post's comparison tables from a folder of benchmark results.

It reads every JSON file benchmark.py wrote into the folder and prints two Markdown tables:

1. Every embedding model and search setup, ranked by its nDCG@10 averaged over SciFact and NFCorpus.
2. Every re-ranker tried on top of one embedding model, ranked the same way.

A setup only appears when the folder holds its results for both datasets.
Run it from the repository root:

    uv run python docs/blog/posts/embedding-benchmark/summarise.py \\
        docs/blog/posts/embedding-benchmark/results
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

DATASETS = ("scifact", "nfcorpus")


def short_name(model_name: str) -> str:
    """Return a model name without its owner, e.g. 'bge-small-en-v1.5' for 'BAAI/bge-small-en-v1.5'."""
    return model_name.split("/")[-1]


def load_results(results_dir: Path) -> list[dict]:
    """Return the results of every benchmark.py run in the folder, skipping files in other formats."""
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        run = json.loads(path.read_text())
        # scale.py and older one-off runs wrote other formats, with no "variants" list.
        if isinstance(run, dict) and "variants" in run and run.get("dataset") in DATASETS:
            run["file"] = path.name
            runs.append(run)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument(
        "--reranker-model", default="ibm-granite/granite-embedding-small-english-r2",
        help="The embedding model whose re-ranker comparison goes in the second table.",
    )
    args = parser.parse_args()
    runs = load_results(args.results_dir)

    # Gather each setup's score, worst-case p95 and indexing speed on each dataset.
    # The key is (embedding model, chunking, retrieval, re-ranker).
    # A setup measured in several files keeps the last one read.
    scores = defaultdict(dict)
    for run in runs:
        chunking = f"{run['chunk_mode']} {run['chunk_size']}/{run['chunk_overlap']}"
        for variant in run["variants"]:
            key = (run["embed_model"], chunking, variant["retrieval"], variant["reranker"])
            scores[key][run["dataset"]] = {
                "ndcg": variant["ndcg@10"],
                "p95": variant["search_ms_p95"],
                "chunks_per_second": run["index_chunks_per_second"],
            }

    complete = {key: by_dataset for key, by_dataset in scores.items() if all(d in by_dataset for d in DATASETS)}

    def average(by_dataset, field):
        return sum(by_dataset[d][field] for d in DATASETS) / len(DATASETS)

    print("| Average | Embedding model | Chunking | Search | Re-ranker | SciFact | NFCorpus | Slowest p95 | Chunks/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, by_dataset in sorted(complete.items(), key=lambda item: -average(item[1], "ndcg")):
        model, chunking, retrieval, reranker = key
        # Only the first table compares re-rankers loosely: MiniLM or none.
        if reranker not in ("off", "cross-encoder/ms-marco-MiniLM-L6-v2"):
            continue
        print(
            f"| {average(by_dataset, 'ndcg'):.3f} | {short_name(model)} | {chunking} | {retrieval} "
            f"| {short_name(reranker)} | {by_dataset['scifact']['ndcg']:.3f} | {by_dataset['nfcorpus']['ndcg']:.3f} "
            f"| {max(by_dataset[d]['p95'] for d in DATASETS):.0f} ms | {average(by_dataset, 'chunks_per_second'):.0f} |"
        )

    print()
    print(f"Re-rankers on {short_name(args.reranker_model)}, dense search:")
    print()
    print("| Average | Re-ranker | SciFact | NFCorpus | Slowest p95 |")
    print("|---|---|---|---|---|")
    # Only the runs that tried other re-rankers are used here, so every row of
    # this table comes from the same index and the same session.
    rerankers = defaultdict(dict)
    for run in runs:
        tried = {variant["reranker"] for variant in run["variants"]}
        if run["embed_model"] != args.reranker_model or tried <= {"off", "cross-encoder/ms-marco-MiniLM-L6-v2"}:
            continue
        for variant in run["variants"]:
            if variant["retrieval"] == "dense":
                rerankers[variant["reranker"]][run["dataset"]] = {"ndcg": variant["ndcg@10"], "p95": variant["search_ms_p95"]}
    rerankers = {name: by_dataset for name, by_dataset in rerankers.items() if all(d in by_dataset for d in DATASETS)}
    for reranker, by_dataset in sorted(rerankers.items(), key=lambda item: -average(item[1], "ndcg")):
        print(
            f"| {average(by_dataset, 'ndcg'):.3f} | {reranker} | {by_dataset['scifact']['ndcg']:.3f} "
            f"| {by_dataset['nfcorpus']['ndcg']:.3f} | {max(by_dataset[d]['p95'] for d in DATASETS):.0f} ms |"
        )


if __name__ == "__main__":
    main()
