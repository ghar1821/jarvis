"""
jarvis's old search options, kept so the benchmark scripts can still run them.

jarvis used to offer two extras on top of dense search:

1. Hybrid search: dense search plus BM25 keyword search, with the two
   rankings merged into one.
2. Re-ranking: a cross-encoder model reads the query next to each of the top
   candidates, scores them again, and reorders them.

This benchmark showed neither was worth keeping, so both were removed from
jarvis. This file keeps a copy of each, so every run in the blog post can
still be repeated.

search() below does what jarvis's search() used to do for papers. Its first
stage is the store's similarity_search. After install(), that runs hybrid
search whenever `hybrid_enabled` is True, so the benchmark can also record
what the first stage returned.

Hybrid search needs the rank-bm25 package, which jarvis no longer installs.
Add it to the run with `uv run --with rank-bm25 ...`.
"""

import sys

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

import jarvis.kb.store as store_module

# Whether the store's similarity_search runs hybrid search (True) or plain
# dense search (False), once install() has been called on the store.
# The benchmark scripts switch this between setups.
hybrid_enabled = False

# Only papers are indexed in the benchmark, so every search filters on them.
PAPER_FILTER = {"doc_type": {"$eq": "paper"}}

# The cross-encoder loaded last, kept so each setup loads its model only once.
_loaded_reranker = {"name": None, "model": None}


def reciprocal_rank_fusion(dense_ids: list[str], keyword_ids: list[str], c: int = 60) -> list[str]:
    """
    Merge two rankings of chunk ids into one, best first.

    Each id scores 1 / (c + rank) in every ranking it appears in, and the
    scores are added up. Rank 1 is the best. The constant c = 60 is the usual
    choice. It stops a top place in one ranking from outweighing everything else.
    """
    scores: dict[str, float] = {}
    for ranking in (dense_ids, keyword_ids):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)


def hybrid_candidates(query: str, k: int, filter_dict: dict | None, store) -> list[Document]:
    """
    Return the top k chunks for a query, found by dense and keyword search together.

    Both searches run over the same pool: every chunk that passes the filter.
    So a chunk the filter excludes can never come back.
    """
    # Imported here so runs without hybrid search don't need rank-bm25.
    from rank_bm25 import BM25Okapi

    get_kwargs: dict = {"include": ["documents", "metadatas"]}
    if filter_dict:
        get_kwargs["where"] = filter_dict
    pool = store_module.get_all(store._collection, **get_kwargs)
    pool_ids = pool["ids"]
    if not pool_ids:
        return []
    chunk_by_id = {
        chunk_id: Document(page_content=text, metadata=metadata)
        for chunk_id, text, metadata in zip(pool_ids, pool["documents"], pool["metadatas"])
    }

    # Keyword ranking. The BM25 index is rebuilt from the pool on every search.
    words_per_chunk = [text.lower().split() for text in pool["documents"]]
    keyword_scores = BM25Okapi(words_per_chunk).get_scores(query.lower().split())
    order = sorted(range(len(pool_ids)), key=lambda i: keyword_scores[i], reverse=True)
    keyword_ids = [pool_ids[i] for i in order[:k]]

    # Dense ranking, through the same filter.
    query_vector = store._embedding_function.embed_query(query)
    query_kwargs: dict = {"query_embeddings": [query_vector], "n_results": k, "include": []}
    if filter_dict:
        query_kwargs["where"] = filter_dict
    dense_ids = store._collection.query(**query_kwargs)["ids"][0]

    merged_ids = reciprocal_rank_fusion(dense_ids, keyword_ids)[:k]
    return [chunk_by_id[chunk_id] for chunk_id in merged_ids if chunk_id in chunk_by_id]


def install(store) -> None:
    """
    Make the store's similarity_search follow the `hybrid_enabled` switch, in place.

    Args:
        store: The Chroma store the benchmark searches.
            This is what is updated in place.

    Returns:
        None. The store's similarity_search is replaced.
    """
    dense_search = store.similarity_search

    def similarity_search(query, k=4, filter=None, **kwargs):
        if hybrid_enabled:
            return hybrid_candidates(query, k, filter, store)
        return dense_search(query, k=k, filter=filter, **kwargs)

    store.similarity_search = similarity_search


def _reranker(name: str) -> CrossEncoder:
    """Return the cross-encoder with this name, loading it if a different one is loaded."""
    if _loaded_reranker["name"] != name:
        print("Loading reranker...", file=sys.stderr, flush=True)
        _loaded_reranker["model"] = CrossEncoder(name, device=store_module._model_device())
        _loaded_reranker["name"] = name
    return _loaded_reranker["model"]


def search(query: str, n_results: int, store, reranker_name: str = "off", rerank_top_n: int = 25) -> list[Document]:
    """
    Return the top n_results papers for a query, the way jarvis's search() used to.

    With a re-ranker, the first stage fetches rerank_top_n candidates instead
    of n_results. The cross-encoder then scores each one against the query,
    and the best n_results are returned. It only re-ranks when there are more
    candidates than it will return.
    """
    use_reranker = reranker_name != "off"
    fetch_k = max(n_results, rerank_top_n) if use_reranker else n_results
    candidates = store.similarity_search(query, k=fetch_k, filter=PAPER_FILTER)

    if use_reranker and len(candidates) > n_results:
        scores = _reranker(reranker_name).predict([(query, doc.page_content) for doc in candidates])
        candidates = [
            doc for _, doc in
            sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        ]
    return candidates[:n_results]
