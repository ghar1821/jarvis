"""Map every LitSearch corpus paper to its arXiv id, if it has one.

Reads only the id columns of the S2ORC copy of the LitSearch corpus.
Writes data/litsearch_ids.json: {corpus id: {"arxiv": arXiv id or "", "year": year}}.

Usage: python -I litsearch_ids.py WORK_DIR
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

base = Path(sys.argv[1])
ids = {}
for shard in sorted((base / "downloads/hf/corpus_s2orc").glob("*.parquet")):
    table = pq.read_table(shard, columns=["corpusid", "externalids", "year"])
    for row in table.to_pylist():
        external = row["externalids"] or {}
        ids[row["corpusid"]] = {"arxiv": external.get("arxiv") or "", "year": row["year"]}
with_arxiv = sum(1 for v in ids.values() if v["arxiv"])
print(f"{len(ids)} corpus papers, {with_arxiv} with an arXiv id")
(base / "data/litsearch_ids.json").write_text(json.dumps(ids))
