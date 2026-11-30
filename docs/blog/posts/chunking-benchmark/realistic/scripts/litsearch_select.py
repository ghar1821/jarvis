"""Choose the LitSearch queries and the paper library for the realistic-search benchmark.

The idea is to build a library a researcher could plausibly own: the papers
that LitSearch's queries are looking for, plus other papers from the same
corpus as distractors. Only papers with an arXiv id can be used, because
their PDFs have to be downloaded.

1. Queries: every LitSearch query with at least one target paper on arXiv.
   Queries whose targets are all on arXiv are the main set; the others are
   kept so they can be reported separately.
2. Targets: the arXiv target papers of those queries.
3. Distractors, in a fixed shuffled order (seed 13):
   half are papers that the targets cite (so they are on the same topics),
   half are random corpus papers. The download script works down this list
   until the library is full, so a failed download is replaced by the next one.

Writes data/litsearch_selection.json.

Usage: python -I litsearch_select.py WORK_DIR [LIBRARY_SIZE]
"""
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

base = Path(sys.argv[1])
library_size = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
rng = random.Random(13)

arxiv_by_corpus_id = {int(k): v["arxiv"] for k, v in json.loads((base / "data/litsearch_ids.json").read_text()).items()}

# Every query, with the arXiv ids of its targets.
query_rows = pq.read_table(base / "downloads/hf/query/full-00000-of-00001.parquet").to_pylist()
queries = []
for number, row in enumerate(query_rows):
    targets = [int(c) for c in row["corpusids"]]
    on_arxiv = [c for c in targets if arxiv_by_corpus_id.get(c)]
    if not on_arxiv:
        continue
    queries.append({
        "qid": f"q{number}",
        "query": row["query"],
        "query_set": row["query_set"],
        "specificity": row["specificity"],
        "quality": row["quality"],
        "target_corpus_ids": targets,
        "target_arxiv_ids": [arxiv_by_corpus_id[c] for c in on_arxiv],
        "all_targets_on_arxiv": len(on_arxiv) == len(targets),
    })
target_corpus_ids = sorted({c for q in queries for c in q["target_corpus_ids"] if arxiv_by_corpus_id.get(c)})
target_set = set(target_corpus_ids)

# Papers the targets cite, from the corpus's own citation lists.
cited_by_targets = set()
for shard in sorted((base / "downloads/hf/corpus_clean").glob("*.parquet")):
    table = pq.read_table(shard, columns=["corpusid", "citations"])
    for row in table.to_pylist():
        if row["corpusid"] in target_set:
            cited_by_targets.update(row["citations"] or [])

on_arxiv = [c for c in arxiv_by_corpus_id if arxiv_by_corpus_id[c] and c not in target_set]
neighbours = sorted(c for c in cited_by_targets if c in set(on_arxiv))
rng.shuffle(neighbours)
others = sorted(set(on_arxiv) - set(neighbours))
rng.shuffle(others)

# Interleave the two pools so any prefix of the list is about half and half.
distractors = []
for pair in zip(neighbours, others):
    distractors.extend(pair)
longer = neighbours if len(neighbours) > len(others) else others
distractors.extend(longer[len(distractors) // 2:])

selection = {
    "library_size": library_size,
    "queries": queries,
    "targets": [{"corpus_id": c, "arxiv": arxiv_by_corpus_id[c]} for c in target_corpus_ids],
    "distractors": [{"corpus_id": c, "arxiv": arxiv_by_corpus_id[c],
                     "pool": "cited by a target" if c in cited_by_targets else "random"} for c in distractors],
}
print(f"{len(query_rows)} LitSearch queries; {len(queries)} have at least one target on arXiv, "
      f"{sum(q['all_targets_on_arxiv'] for q in queries)} have all of them on arXiv")
print(f"{len(target_corpus_ids)} distinct target papers on arXiv; distractor pools: "
      f"{len(neighbours)} cited by a target, {len(others)} random")
(base / "data/litsearch_selection.json").write_text(json.dumps(selection, indent=1))
