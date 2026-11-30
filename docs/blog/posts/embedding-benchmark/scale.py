"""
Measures how long one jarvis search takes when the index is large.

benchmark.py runs on corpora of a few thousand chunks. A real library of
about 1,000 papers holds closer to 30,000. This script shows whether search
stays fast at that size.

It:

1. Chunks the SciFact corpus the way jarvis chunks papers, and embeds it once.
2. Copies those chunks under new ids until the index holds --size chunks.
   The copies make the search results meaningless, so only the timings count.
3. Times, for each query, after a warm-up:
   - embedding the query alone;
   - a dense search;
   - a dense search re-ranked with ms-marco-MiniLM-L6-v2;
   - a hybrid search (dense plus BM25 keyword search), with no re-ranker.
4. Prints the median and 95th percentile of each, and writes them as JSON with --out.

Like benchmark.py, it builds everything in a temporary folder and never
touches your own index. Run it from the repository root:

    uv run --with datasets --with rank-bm25 python docs/blog/posts/embedding-benchmark/scale.py \\
        --embed-model ibm-granite/granite-embedding-small-english-r2 --size 30000
"""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb  # noqa: E402
import datasets  # noqa: E402

import old_search  # noqa: E402
import jarvis.kb.store as store_module  # noqa: E402
from benchmark import MINILM_RERANKER, default_query_prefix, use_benchmark_config  # noqa: E402
from jarvis.core.config import Config  # noqa: E402

# Chroma refuses a single write of more than 5,461 records.
ADD_BATCH = 2000
WARMUP_QUERIES = 5
TIMED_QUERIES = 100


def summary_ms(samples: list[float]) -> dict:
    """Return the median and 95th percentile of durations given in seconds, in milliseconds."""
    ordered = sorted(samples)
    return {
        "median": statistics.median(ordered) * 1000,
        "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embed-model", default=Config().embed_model)
    parser.add_argument("--size", type=int, default=30_000, help="How many chunks the index should hold.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--query-prefix", default=None,
        help="Instruction put before every query. By default it is the one benchmark.py would pick for the model.",
    )
    args = parser.parse_args()
    if args.query_prefix is None:
        args.query_prefix = default_query_prefix(args.embed_model)

    corpus = datasets.load_dataset("mteb/scifact", "corpus", split="corpus")
    queries = [row["text"] for row in datasets.load_dataset("mteb/scifact", "queries", split="queries")]
    queries = queries[:WARMUP_QUERIES + TIMED_QUERIES]

    with tempfile.TemporaryDirectory(prefix="jarvis-scale-") as tmp:
        config = Config(
            embed_model=args.embed_model,
            query_prefix=args.query_prefix,
            rag_dir=Path(tmp),
        )
        use_benchmark_config(config)
        embeddings = store_module._get_embeddings()
        device = str(embeddings._client.device)

        base_documents = []
        for row in corpus:
            title = (row["title"] or "").strip()
            base_documents.extend(store_module.build_text_documents(
                row["text"], doc_type="paper", source=row["_id"],
                extra_metadata={"title": title}, embed_header=title,
            ))
        print(f"embedding {len(base_documents)} chunks on {device}", file=sys.stderr)
        base_vectors = embeddings.embed_documents([doc.page_content for doc in base_documents])

        client = chromadb.PersistentClient(path=str(Path(tmp) / "chroma"), settings=store_module._chroma_settings())
        store = store_module.open_collection(client, "scale")

        # Fill the index with copies of the chunks, under new ids, until it holds --size of them.
        # The vectors are reused, so nothing is embedded twice.
        next_id = 0
        while store._collection.count() < args.size:
            batch_size = min(ADD_BATCH, args.size - store._collection.count())
            ids, vectors, texts, metadatas = [], [], [], []
            for _ in range(batch_size):
                position = next_id % len(base_documents)
                ids.append(f"chunk-{next_id}")
                vectors.append(base_vectors[position])
                texts.append(base_documents[position].page_content)
                metadatas.append(base_documents[position].metadata)
                next_id += 1
            store._collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
        index_size = store._collection.count()

        # This lets hybrid_search below swap the store's dense search for hybrid search.
        # It updates the store's similarity_search in place.
        old_search.install(store)

        def dense_search(query):
            old_search.hybrid_enabled = False
            return old_search.search(query, 10, store)

        def dense_rerank_search(query):
            # 10 results is below rerank_top_n (25), so the re-ranker re-orders 25 candidates.
            old_search.hybrid_enabled = False
            return old_search.search(query, 10, store, reranker_name=MINILM_RERANKER)

        def hybrid_search(query):
            old_search.hybrid_enabled = True
            return old_search.search(query, 10, store)

        timings = {}
        for name, action in (
            ("embed_query", embeddings.embed_query),
            ("dense_search", dense_search),
            ("dense_minilm_search", dense_rerank_search),
            ("hybrid_search", hybrid_search),
        ):
            print(f"timing {name}", file=sys.stderr)
            for query in queries[:WARMUP_QUERIES]:
                action(query)
            samples = []
            for query in queries[WARMUP_QUERIES:]:
                start = time.perf_counter()
                action(query)
                samples.append(time.perf_counter() - start)
            timings[name] = summary_ms(samples)

    result = {
        "embed_model": args.embed_model,
        "query_prefix": args.query_prefix,
        "chunks": index_size,
        "base_chunks": len(base_documents),
        "device": device,
        **{f"{name}_ms": value for name, value in timings.items()},
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
