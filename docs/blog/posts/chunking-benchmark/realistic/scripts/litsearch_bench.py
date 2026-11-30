"""Score chunk-prefix variants on LitSearch's realistic literature-search queries, through jarvis's own indexing and search.

The library is about 1,000 arXiv papers: the papers LitSearch's queries look
for, plus distractor papers from the same corpus (see litsearch_select.py).
Each PDF was converted once with jarvis's pdf_to_markdown (convert_litsearch.py).

For each variant the script:
1. Removes each paper's reference list, chunks it at jarvis's boundaries,
   and builds the embedded text the variant asks for (see common.py).
2. Writes every chunk into one fresh Chroma collection with jarvis's
   commit_documents(), which embeds them, and times it.
3. Runs every query through jarvis's search(), collapses the returned chunks
   to papers in rank order, and scores the target papers.
4. Runs the author and title searches (see common.author_queries) for every paper.
Variant F reuses variant B's collection and only adds the card chunks, so it
must run right after B; its index time is B's plus the cards'.

Writes results/litsearch_<variant>.json after each variant, with per-query
rankings so the scores can be recomputed.

Usage: python -I litsearch_bench.py A,B,F,C,D,E
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

BASE = c.BASE
CHUNKS_PER_SEARCH = 200   # enough chunks to reach well past 10 distinct papers
PRODUCTION_RESULTS = 10   # what one search_kb call usually asks for; used only for timing


def load_library():
    """Papers with cached Markdown and metadata, and the queries with their targets in the library."""
    selection = json.loads((BASE / "data/litsearch_selection.json").read_text())
    library = json.loads((BASE / "data/litsearch_library.json").read_text())
    meta = json.loads((BASE / "data/litsearch_arxiv_meta.json").read_text())
    papers = []
    for entry in library["papers"]:
        stem = entry["arxiv"].replace("/", "_")
        md_path = BASE / "md/litsearch" / f"{stem}.md"
        if not md_path.exists():
            continue
        m = meta[entry["arxiv"]]
        papers.append({"pid": entry["arxiv"], "role": entry["role"], "md_path": md_path,
                       "title": m["title"], "authors": m["authors"], "arxiv_abstract": m["abstract"]})
    in_library = {p["pid"] for p in papers}
    queries = []
    for q in selection["queries"]:
        available = [a for a in q["target_arxiv_ids"] if a in in_library]
        if available:
            queries.append({**q, "targets_in_library": available,
                            "all_targets_in_library": len(available) == len(q["target_corpus_ids"])})
    return papers, queries


def prepare_pieces(papers, tokenizer):
    """Chunk every paper once at jarvis's boundaries for variant A, and find each card's abstract."""
    stats = {"references": {}, "abstract": {}, "title_heading_dropped_chunks": 0, "chunks": 0}
    for number, paper in enumerate(papers):
        md, how = c.strip_references(paper["md_path"].read_text())
        stats["references"][how] = stats["references"].get(how, 0) + 1
        header = c.paper_header(paper["title"], paper["authors"])
        paper["header"] = header
        paper["md"] = md
        paper["pieces"] = c.split_pieces(md, header)
        if number < 10:
            c.check_pieces_match_jarvis(md, header, paper["pieces"])
        abstract, how = c.abstract_from_markdown(md)
        stats["abstract"][how] = stats["abstract"].get(how, 0) + 1
        paper["card"] = c.card_text(paper["title"], paper["authors"], abstract, tokenizer)
        paper["card_meta"] = c.card_text(paper["title"], paper["authors"], paper["arxiv_abstract"], tokenizer)
        for piece in paper["pieces"]:
            stats["chunks"] += 1
            stats["title_heading_dropped_chunks"] += c.breadcrumb_without_title(piece["levels"], paper["title"])[1]
    return stats


def documents_for(variant, papers):
    """The documents one variant indexes (without cards; F adds those to B's collection)."""
    docs = []
    for paper in papers:
        if variant == "B_native":
            texts = [t for t, _ in c.store_module._split_markdown(paper["md"], "")]
        else:
            texts = [c.embed_text(variant, piece, paper["header"], paper["title"]) for piece in paper["pieces"]]
        for index, text in enumerate(texts):
            docs.append(c.make_document(text, {"doc_type": "paper", "source": paper["pid"], "pid": paper["pid"],
                                               "chunk_index": index, "card": False}))
    return docs


def card_documents(papers, key):
    return [c.make_document(p[key], {"doc_type": "paper", "source": p["pid"], "pid": p["pid"],
                                     "chunk_index": -1, "card": True}) for p in papers]


def evaluate(store, queries, probes):
    """Score every LitSearch query and every author/title search on one built collection."""
    per_query, latencies, latencies_k = [], [], []
    for q in queries[:3]:
        c.store_module.search(q["query"], n_results=PRODUCTION_RESULTS, store=store, rerank=False)
    for q in queries:
        t0 = time.perf_counter()
        c.store_module.search(q["query"], n_results=PRODUCTION_RESULTS, store=store, rerank=False)
        latencies.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        hits = c.store_module.search(q["query"], n_results=CHUNKS_PER_SEARCH, store=store, rerank=False)
        latencies_k.append(time.perf_counter() - t0)
        ranked = c.papers_in_rank_order(hits)
        targets = set(q["targets_in_library"])
        record = {"qid": q["qid"], "ranked": ranked[:20], "papers_seen": len(ranked),
                  "card_hits_top10": sum(1 for d in hits[:10] if d.metadata["card"])}
        for k in (5, 10):
            found = sum(1 for pid in ranked[:k] if pid in targets)
            record[f"recall@{k}"] = found / len(targets)
            record[f"recall_all@{k}"] = found / len(q["target_corpus_ids"])
            record[f"any@{k}"] = 1.0 if found else 0.0
        first = next((i + 1 for i, pid in enumerate(ranked[:10]) if pid in targets), None)
        record["mrr@10"] = 1 / first if first else 0.0
        per_query.append(record)
    per_probe = []
    for probe in probes:
        hits = c.store_module.search(probe["query"], n_results=CHUNKS_PER_SEARCH, store=store, rerank=False)
        ranked = c.papers_in_rank_order(hits)
        rank = next((i + 1 for i, pid in enumerate(ranked[:10]) if pid == probe["pid"]), None)
        per_probe.append({"pid": probe["pid"], "kind": probe["kind"], "rank": rank})
    return per_query, per_probe, latencies, latencies_k


def summarise(per_query, queries, per_probe):
    by_qid = {q["qid"]: q for q in queries}
    main = [r for r in per_query if by_qid[r["qid"]]["all_targets_in_library"]]
    out = {"queries_scored": len(per_query), "queries_all_targets": len(main)}
    for key in ("recall@5", "recall@10", "any@5", "any@10", "mrr@10"):
        out[key] = statistics.fmean(r[key] for r in main)
        out[f"{key} (all queries with a target in the library)"] = statistics.fmean(r[key] for r in per_query)
    for kind in ("name_title", "surname_topic", "authors", "title"):
        ranks = [p["rank"] for p in per_probe if p["kind"] == kind]
        if ranks:
            out[f"probe_{kind}_hit@10"] = statistics.fmean(1.0 if r else 0.0 for r in ranks)
            out[f"probe_{kind}_mrr@10"] = statistics.fmean(1 / r if r else 0.0 for r in ranks)
    return out


def main():
    variants = sys.argv[1].split(",")
    unknown = [v for v in variants if v not in c.VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}. Known variants: {', '.join(c.VARIANTS)}.")
    for card_variant, base_variant in (("F", "B"), ("F_meta", "B")):
        if card_variant in variants and (base_variant not in variants
                                         or variants.index(base_variant) > variants.index(card_variant)):
            raise SystemExit(f"Variant {card_variant} adds card chunks to variant {base_variant}'s collection, "
                             f"so {base_variant} must be listed before it in the same run.")

    papers, queries = load_library()
    # A quick test run: SMOKE_PAPERS=N keeps only N papers and writes results/smoke_*.json instead.
    smoke = int(os.environ.get("SMOKE_PAPERS", "0"))
    if smoke:
        papers = papers[:smoke]
        kept = {p["pid"] for p in papers}
        queries = [q for q in queries if set(q["targets_in_library"]) & kept]
        for q in queries:
            q["targets_in_library"] = [t for t in q["targets_in_library"] if t in kept]
    index_dir = BASE / "tmp" / f"litsearch_index_{int(time.time())}"
    client, tokenizer = c.setup_jarvis(index_dir)
    t0 = time.perf_counter()
    prep_stats = prepare_pieces(papers, tokenizer)
    print(f"{len(papers)} papers ({sum(p['role'] == 'target' for p in papers)} targets), {len(queries)} queries "
          f"({sum(q['all_targets_in_library'] for q in queries)} with all targets in the library); "
          f"chunking took {time.perf_counter() - t0:.0f} s; {prep_stats}", flush=True)
    probes = c.author_queries(papers)
    c.store_module.search("warm up", n_results=1, store=c.fresh_collection(client, "warmup"), rerank=False)

    store = None
    base_index_seconds = 0.0
    for variant in variants:
        if variant in ("F", "F_meta"):
            # Remove the other card set if both card variants run on the same collection.
            existing = store._collection.get(where={"card": True})
            if existing["ids"]:
                store._collection.delete(ids=existing["ids"])
            documents = card_documents(papers, "card" if variant == "F" else "card_meta")
        else:
            # Only one collection is kept at a time; the previous variant's is dropped first.
            if store is not None:
                client.delete_collection(store._collection.name)
            store = c.fresh_collection(client, f"litsearch_{variant}")
            documents = documents_for(variant, papers)
        t0 = time.perf_counter()
        c.store_module.commit_documents(documents, store=store)
        index_seconds = time.perf_counter() - t0
        if variant not in ("F", "F_meta"):
            base_index_seconds = index_seconds
        else:
            index_seconds += base_index_seconds
        embedded_tokens = c.count_tokens(tokenizer, [d.page_content for d in documents])
        total_chunks = store._collection.count()
        print(f"[{variant}] {total_chunks} chunks in the collection, indexed in {index_seconds:.0f} s", flush=True)

        per_query, per_probe, latencies, latencies_k = evaluate(store, queries, probes)
        summary = {
            "variant": variant, "description": c.VARIANTS[variant], "papers": len(papers),
            "chunks": total_chunks, "mean_embedded_tokens_of_added_chunks": statistics.fmean(embedded_tokens),
            "index_seconds": index_seconds,
            "search_p50_ms_10": statistics.median(latencies) * 1000,
            "search_p95_ms_10": c.percentile(latencies, 0.95) * 1000,
            "search_p95_ms_200": c.percentile(latencies_k, 0.95) * 1000,
            "preparation": prep_stats,
            **summarise(per_query, queries, per_probe),
        }
        out = {"summary": summary, "queries": per_query, "probes": per_probe, "probe_queries": probes}
        (BASE / "results" / f"{'smoke_' if smoke else ''}litsearch_{variant}.json").write_text(json.dumps(out))
        print(f"[{variant}] " + ", ".join(f"{k} {v:.3f}" for k, v in summary.items()
                                          if isinstance(v, float) and "(" not in k), flush=True)
    # Also save the query table, so the summary script can split by query set and specificity.
    (BASE / "results" / f"{'smoke_' if smoke else ''}litsearch_queries.json").write_text(json.dumps(queries))


if __name__ == "__main__":
    main()
