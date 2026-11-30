"""
Measures how well jarvis's search finds the right papers, and how fast, on a public benchmark.

The benchmark datasets come from BEIR, a standard set of retrieval tests.
Each one has a corpus of documents, a list of queries, and a judgement of
which documents answer each query.

The script:

1. Loads one dataset (SciFact, NFCorpus or SciDocs) from the Hugging Face hub.
2. Indexes every corpus document the way jarvis indexes a paper.
   It uses jarvis's own chunking (build_text_documents) with the title as the
   header, and jarvis's own write path (commit_documents).
3. Runs every query through jarvis's own search(), once for each search setup.
   A setup is dense or hybrid retrieval, with or without a re-ranker.
   The index is built once and shared by all the setups.
4. Scores the results against the judgements, and times every search.
5. Prints a Markdown table and, with --out, writes the full result as JSON.
   The JSON includes the score of every single query.

It imports jarvis from the working tree, so it measures the code you have.
It never touches your own index or config: everything it builds lives in a
temporary folder that is deleted when it finishes.

Run it from the repository root. The `datasets` package is only needed here,
so it is added for this run instead of being a jarvis dependency:

    uv run --with datasets python docs/blog/posts/embedding-benchmark/benchmark.py \\
        --dataset scifact --embed-model ibm-granite/granite-embedding-small-english-r2 \\
        --variants all --out scifact-granite-small.json

summarise.py, in the same folder, turns a folder of these JSON files into
the tables in the blog post.
"""

import argparse
import json
import math
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

# Tokenizers warn about forking when they run in parallel threads.
# The benchmark does not fork, so the warning is just noise.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb  # noqa: E402
import datasets  # noqa: E402

import jarvis.core.config as config_module  # noqa: E402
import jarvis.kb.store as store_module  # noqa: E402
from jarvis.core.config import Config  # noqa: E402

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MINILM_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
ALL_VARIANTS = f"dense:off,dense:{MINILM_RERANKER},hybrid:off,hybrid:{MINILM_RERANKER}"

DATASETS = {
    "scifact": "mteb/scifact",
    "nfcorpus": "mteb/nfcorpus",
    "scidocs": "mteb/scidocs",
}
# SciDocs has 1,000 test queries.
# By default only the first 300 are run, to keep a run affordable.
# The corpus is always indexed in full.
DEFAULT_MAX_QUERIES = {"scidocs": 300}

# How many candidates the first stage of search hands to the re-ranker.
FIRST_STAGE_K = 25
# The first few searches of each setup load models and fill caches.
# They are run but not timed.
WARMUP_QUERIES = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--embed-model", default=Config().embed_model)
    parser.add_argument(
        "--query-prefix", default=None,
        help="Instruction put before every query. By default this is BGE's prefix for bge-*-en models, "
             "the model's own 'query' prompt when its sentence-transformers config has one "
             "(Qwen3-Embedding does), and nothing otherwise. Pass '' to turn it off.",
    )
    parser.add_argument(
        "--document-prefix", default="",
        help="Instruction put before every chunk when it is embedded, such as EmbeddingGemma's "
             "'title: none | text: '. jarvis has no such setting today, so the default is none. "
             "It is passed to sentence-transformers as the encode prompt, so the stored text is unchanged.",
    )
    parser.add_argument(
        "--variants", default="dense:off",
        help="The search setups to score, as a comma-separated list of RETRIEVAL:RERANKER pairs. "
             "RETRIEVAL is 'dense' or 'hybrid'. RERANKER is 'off' or a cross-encoder model name, "
             "e.g. 'dense:off,hybrid:BAAI/bge-reranker-base'. "
             "'all' means dense and hybrid, each with no re-ranker and with ms-marco-MiniLM-L6-v2.",
    )
    parser.add_argument("--rerank-top-n", type=int, default=25)
    parser.add_argument(
        "--n-results", type=int, default=10,
        help="How many results search() returns per query. jarvis's MCP tool allows 1 to 20. "
             "It must be below --rerank-top-n, or the re-ranker never runs.",
    )
    parser.add_argument("--chunk-tokens", type=int, default=Config().chunk_tokens)
    parser.add_argument("--chunk-overlap-tokens", type=int, default=Config().chunk_overlap_tokens)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Where to write the full result as JSON.")
    args = parser.parse_args()

    if args.max_queries is None:
        args.max_queries = DEFAULT_MAX_QUERIES.get(args.dataset)
    if args.n_results < 10:
        parser.error(
            f"--n-results is {args.n_results}, but it must be at least 10, "
            "because nDCG@10 and MRR@10 are scored on the top 10 results."
        )

    spec = ALL_VARIANTS if args.variants == "all" else args.variants
    args.variant_list = []
    for item in spec.split(","):
        retrieval, _, reranker = item.strip().partition(":")
        if retrieval not in ("dense", "hybrid") or not reranker:
            parser.error(
                f"--variants entry '{item}' is not in the form RETRIEVAL:RERANKER. RETRIEVAL must be "
                "'dense' or 'hybrid', and RERANKER must be 'off' or a cross-encoder model name."
            )
        args.variant_list.append((retrieval, reranker))

    # search() only re-ranks when it has more candidates than it will return.
    uses_reranker = any(reranker != "off" for _, reranker in args.variant_list)
    if uses_reranker and args.n_results >= args.rerank_top_n:
        parser.error(
            f"--n-results is {args.n_results} and --rerank-top-n is {args.rerank_top_n}. "
            "search() only re-ranks when it has more candidates than it returns, so the "
            "re-ranker would never run. Use an --n-results below --rerank-top-n."
        )
    return args


def default_query_prefix(model_name: str) -> str:
    """Return the query instruction a model expects: BGE's fixed prefix, the model's own 'query' prompt, or nothing."""
    lowered = model_name.lower()
    if "bge" in lowered and "-en" in lowered:
        return BGE_QUERY_PREFIX
    try:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(model_name, "config_sentence_transformers.json")
        return json.loads(Path(config_path).read_text()).get("prompts", {}).get("query", "")
    except Exception:
        # Most models have no such file, and so no prompt.
        return ""


def model_download_mb(model_name: str) -> float | None:
    """Return the size of the model's folder in the local Hugging Face cache, in MB."""
    try:
        from huggingface_hub import scan_cache_dir

        for repo in scan_cache_dir().repos:
            if repo.repo_id == model_name and repo.repo_type == "model":
                return repo.size_on_disk / 1e6
    except Exception:
        pass
    return None


def add_document_prefix(document_prefix: str) -> None:
    """
    Make jarvis embed every chunk with document_prefix in front of it.

    jarvis builds its embedding model with build_embeddings(), which only knows a query prefix.
    This wraps that function so the model it returns also passes document_prefix
    to sentence-transformers whenever it embeds documents.
    Queries keep their own prefix, because jarvis embeds them with separate settings.
    """
    original_build_embeddings = store_module.build_embeddings

    def build_embeddings_with_document_prefix(*call_args, **call_kwargs):
        embeddings = original_build_embeddings(*call_args, **call_kwargs)
        embeddings.encode_kwargs = {**embeddings.encode_kwargs, "prompt": document_prefix}
        # Without a query prefix, jarvis leaves query settings at their defaults.
        # The query would then fall back to the document settings, prefix included, so keep it plain.
        embeddings.query_encode_kwargs = embeddings.query_encode_kwargs or {"normalize_embeddings": True}
        return embeddings

    store_module.build_embeddings = build_embeddings_with_document_prefix


def use_benchmark_config(config: Config) -> None:
    """
    Make jarvis use the benchmark's settings instead of ~/.jarvis/config.toml.

    It also drops the models jarvis has already loaded, so the next search
    loads the ones this config names.
    """
    config_module._config = config
    store_module._embeddings = None
    store_module._reranker = None
    store_module._store = None


def load_beir(dataset: str, max_queries: int | None):
    """
    Load one dataset's corpus, test queries and relevance judgements.

    A judgement scores a (query, document) pair; higher means more relevant.
    SciDocs also lists pairs judged not relevant, with a score of 0.
    Those are dropped, so "relevant" always means a score above 0.
    Only queries with at least one relevant document are scored, as in BEIR and MTEB.
    """
    hub_name = DATASETS[dataset]
    corpus = datasets.load_dataset(hub_name, "corpus", split="corpus")
    queries = datasets.load_dataset(hub_name, "queries", split="queries")
    judgements = datasets.load_dataset(hub_name, "default", split="test")

    relevance_by_query: dict[str, dict[str, float]] = {}
    for row in judgements:
        if row["score"] > 0:
            relevance_by_query.setdefault(row["query-id"], {})[row["corpus-id"]] = row["score"]

    query_text_by_id = {row["_id"]: row["text"] for row in queries}
    missing = [query_id for query_id in relevance_by_query if query_id not in query_text_by_id]
    if missing:
        raise SystemExit(
            f"{len(missing)} judged queries in {hub_name} have no query text (the first is {missing[0]}). "
            "Every judged query needs its text, or it cannot be searched."
        )

    # Keep the judgement file's own order, so a run capped by --max-queries
    # always picks the same queries.
    eval_query_ids = list(relevance_by_query)
    if max_queries:
        eval_query_ids = eval_query_ids[:max_queries]
    eval_queries = [(query_id, query_text_by_id[query_id]) for query_id in eval_query_ids]
    return corpus, eval_queries, relevance_by_query


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    """
    Score how near the top the relevant documents are, from 0 (none in the top k) to 1 (perfect order).

    This is the standard definition used by trec_eval and MTEB.
    Each relevant document adds its relevance score, divided by log2 of its rank plus one.
    The total is then divided by the best total any ranking could get.
    """
    dcg = sum(relevance.get(doc, 0.0) / math.log2(rank + 2) for rank, doc in enumerate(ranked_ids[:k]))
    ideal_gains = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def mrr_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    """Return 1 divided by the rank of the first relevant document, or 0 when none is in the top k."""
    for rank, doc in enumerate(ranked_ids[:k]):
        if relevance.get(doc, 0.0) > 0:
            return 1.0 / (rank + 1)
    return 0.0


def recall_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int) -> float:
    """Return the share of the relevant documents that appear in the top k."""
    found = sum(1 for doc in ranked_ids[:k] if relevance.get(doc, 0.0) > 0)
    return found / len(relevance)


def unique_sources_in_order(documents) -> list[str]:
    """
    Turn a list of search hits into a ranked list of corpus document ids.

    search() returns chunks, and one long document can have several.
    The judgements are about whole documents, so each document is kept at the
    rank of its best chunk, and its later chunks are skipped.
    """
    seen: set[str] = set()
    ranked = []
    for doc in documents:
        source = doc.metadata["source"]
        if source not in seen:
            seen.add(source)
            ranked.append(source)
    return ranked


def percentile_95(values: list[float]) -> float:
    """Return the value that 95% of the values are at or below."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def evaluate_variant(retrieval, reranker_name, args, config, store, eval_queries, relevance_by_query, captured):
    """
    Score one search setup on the index that is already built.

    The setup is switched by changing the shared config (hybrid on or off,
    and which cross-encoder to load), exactly as jarvis would run with that
    config. Each setup gets its own warm-up, so loading a model is never
    counted in its timings.

    Two lists are scored for each query:
    - The final list from search(). nDCG@10, MRR@10 and recall@10 come from it.
    - The first-stage list: the 25 candidates the re-ranker gets to see.
      recall@25 comes from it. It is the most any re-ranker could find.
    """
    config.hybrid = retrieval == "hybrid"
    rerank_call = reranker_name != "off"
    if rerank_call and config.rerank_model != reranker_name:
        config.rerank_model = reranker_name
        # This makes the next search load the new cross-encoder.
        store_module._reranker = None

    def run_search(query_text):
        return store_module.search(
            query_text, n_results=args.n_results, doc_type="paper", store=store, rerank=rerank_call,
        )

    def first_stage_candidates(query_text):
        # With a re-ranker, the timed search already fetched the first stage, and it was recorded.
        # Without one, search() only fetches n_results, so an extra untimed search fetches 25.
        if rerank_call and args.rerank_top_n == FIRST_STAGE_K:
            return list(captured)
        return store_module.search(query_text, n_results=FIRST_STAGE_K, doc_type="paper", store=store, rerank=False)

    for _, query_text in eval_queries[:WARMUP_QUERIES]:
        run_search(query_text)

    per_query = {}
    latencies_ms = []
    for query_id, query_text in eval_queries:
        search_start = time.perf_counter()
        hits = run_search(query_text)
        latencies_ms.append((time.perf_counter() - search_start) * 1000)
        ranked_ids = unique_sources_in_order(hits)
        first_stage_ids = unique_sources_in_order(first_stage_candidates(query_text))
        relevance = relevance_by_query[query_id]
        per_query[query_id] = {
            "ndcg@10": ndcg_at_k(ranked_ids, relevance, 10),
            "mrr@10": mrr_at_k(ranked_ids, relevance, 10),
            "recall@10": recall_at_k(ranked_ids, relevance, 10),
            "recall@25": recall_at_k(first_stage_ids, relevance, 25),
            "unique_docs": len(ranked_ids),
            "first_stage_unique_docs": len(first_stage_ids),
        }

    def mean_of(metric):
        return statistics.fmean(scores[metric] for scores in per_query.values())

    return {
        "retrieval": retrieval,
        "reranker": reranker_name,
        "queries": len(per_query),
        "ndcg@10": mean_of("ndcg@10"),
        "mrr@10": mean_of("mrr@10"),
        "recall@10": mean_of("recall@10"),
        "recall@25": mean_of("recall@25"),
        "mean_unique_docs_per_query": mean_of("unique_docs"),
        "mean_first_stage_unique_docs": mean_of("first_stage_unique_docs"),
        "search_ms_median": statistics.median(latencies_ms),
        "search_ms_p95": percentile_95(latencies_ms),
        "per_query": per_query,
    }


def main() -> None:
    args = parse_args()
    if args.query_prefix is None:
        args.query_prefix = default_query_prefix(args.embed_model)
    started = time.time()

    load_start = time.time()
    corpus, eval_queries, relevance_by_query = load_beir(args.dataset, args.max_queries)
    load_seconds = time.time() - load_start
    print(f"{args.dataset}: {len(corpus)} documents, {len(eval_queries)} queries "
          f"(loaded in {load_seconds:.1f}s)", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="jarvis-bench-") as tmp:
        rag_dir = Path(tmp)
        config = Config(
            embed_model=args.embed_model,
            query_prefix=args.query_prefix,
            rerank_model="",
            rerank_top_n=args.rerank_top_n,
            hybrid=False,
            chunk_tokens=args.chunk_tokens,
            chunk_overlap_tokens=args.chunk_overlap_tokens,
            rag_dir=rag_dir,
        )
        if args.document_prefix:
            # This changes how jarvis builds its embedding model, so every chunk is embedded with the prefix.
            add_document_prefix(args.document_prefix)
        use_benchmark_config(config)

        # The same embedding model object jarvis builds, on the device jarvis picks.
        embeddings = store_module._get_embeddings()
        sentence_model = embeddings._client
        tokenizer = sentence_model.tokenizer
        max_seq_length = sentence_model.max_seq_length
        device = str(sentence_model.device)
        parameters = sum(parameter.numel() for parameter in sentence_model.parameters())
        print(f"embedding model {args.embed_model} on {device}: reads up to {max_seq_length} tokens, "
              f"{parameters / 1e6:.0f}M parameters, query prefix {args.query_prefix!r}", file=sys.stderr)

        client = chromadb.PersistentClient(path=str(rag_dir / "chroma"), settings=store_module._chroma_settings())
        store = store_module.open_collection(client, "bench")

        # Chunk every corpus document as a paper, with its title as the header.
        documents = []
        for row in corpus:
            title = (row["title"] or "").strip()
            documents.extend(store_module.build_text_documents(
                row["text"], doc_type="paper", source=row["_id"],
                extra_metadata={"title": title}, embed_header=title,
            ))
        documents_without_chunks = len(corpus) - len({doc.metadata["source"] for doc in documents})
        if documents_without_chunks:
            print(f"note: {documents_without_chunks} documents have no text, so jarvis makes no chunks for "
                  "them and they can never be found", file=sys.stderr)

        # Count the chunks too long for the model to read in full.
        # The model ignores everything past its limit, so this should be 0.
        token_lengths = [
            len(ids) for ids in tokenizer([doc.page_content for doc in documents], add_special_tokens=True)["input_ids"]
        ]
        over_limit_chunks = sum(1 for length in token_lengths if length > max_seq_length)

        index_start = time.time()
        # This adds every chunk to the temporary index.
        store_module.commit_documents(documents, store=store)
        index_seconds = time.time() - index_start
        stored_chunks = store._collection.count()
        if stored_chunks != len(documents):
            raise SystemExit(
                f"The index holds {stored_chunks} chunks, but {len(documents)} were added. "
                "Every chunk should be stored exactly once, so the scores would not be trustworthy."
            )
        print(f"indexed {len(documents)} chunks in {index_seconds:.0f}s", file=sys.stderr)

        # The idea is to record the candidates search() gets from its first stage,
        # before any re-ranking, so recall@25 can be scored without a second search.
        # Hybrid search goes through _hybrid_search. Dense search goes through the
        # store's similarity_search. Both are wrapped to keep a copy of what they return.
        captured_candidates = []
        original_hybrid_search = store_module._hybrid_search
        original_similarity_search = store.similarity_search

        def recording_hybrid_search(*call_args, **call_kwargs):
            candidates = original_hybrid_search(*call_args, **call_kwargs)
            captured_candidates[:] = candidates
            return candidates

        def recording_similarity_search(*call_args, **call_kwargs):
            candidates = original_similarity_search(*call_args, **call_kwargs)
            captured_candidates[:] = candidates
            return candidates

        store_module._hybrid_search = recording_hybrid_search
        store.similarity_search = recording_similarity_search

        variant_results = []
        for retrieval, reranker_name in args.variant_list:
            print(f"scoring {retrieval} search, re-ranker {reranker_name}", file=sys.stderr)
            variant_results.append(evaluate_variant(
                retrieval, reranker_name, args, config, store, eval_queries, relevance_by_query, captured_candidates,
            ))

    # The peak memory of the whole run, covering indexing and every setup's models.
    # macOS reports it in bytes and Linux in kilobytes.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = peak_rss / (1024 * 1024) if sys.platform == "darwin" else peak_rss / 1024

    result = {
        "dataset": args.dataset,
        "embed_model": args.embed_model,
        "embed_parameters": parameters,
        "embed_download_mb": model_download_mb(args.embed_model),
        "query_prefix": args.query_prefix,
        "document_prefix": args.document_prefix,
        "embedding_settings": {
            "documents": {k: v for k, v in embeddings.encode_kwargs.items()},
            "queries": {k: v for k, v in embeddings.query_encode_kwargs.items()},
        },
        "rerank_top_n": args.rerank_top_n,
        "n_results": args.n_results,
        "chunk_mode": "tokens",
        "chunk_size": args.chunk_tokens,
        "chunk_overlap": args.chunk_overlap_tokens,
        "documents": len(corpus),
        "documents_without_chunks": documents_without_chunks,
        "chunks": len(documents),
        "over_limit_chunks": over_limit_chunks,
        "max_seq_length": max_seq_length,
        "max_chunk_tokens": max(token_lengths),
        "index_seconds": index_seconds,
        "index_chunks_per_second": len(documents) / index_seconds,
        "device": device,
        "peak_rss_mb": peak_rss_mb,
        "dataset_load_seconds": load_seconds,
        "total_seconds": time.time() - started,
        "variants": variant_results,
    }

    print("| dataset | embedding model | retrieval | re-ranker | nDCG@10 | MRR@10 | recall@10 | first-stage recall@25 "
          "| chunks | over the limit | chunks/s | search ms median / p95 | device | peak memory MB |")
    print("|---" * 14 + "|")
    for variant in variant_results:
        print(
            f"| {args.dataset} | {args.embed_model} | {variant['retrieval']} | {variant['reranker']} "
            f"| {variant['ndcg@10']:.4f} | {variant['mrr@10']:.4f} | {variant['recall@10']:.4f} "
            f"| {variant['recall@25']:.4f} | {result['chunks']} | {result['over_limit_chunks']} "
            f"| {result['index_chunks_per_second']:.1f} "
            f"| {variant['search_ms_median']:.0f} / {variant['search_ms_p95']:.0f} | {device} | {peak_rss_mb:.0f} |"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
