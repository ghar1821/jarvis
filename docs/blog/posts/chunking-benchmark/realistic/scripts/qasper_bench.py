"""Score chunk-prefix variants on Qasper (259 NLP papers, 825 questions) with the Markdown cached by the chunking benchmark.

The papers, questions, annotators' evidence and Markdown come from
the chunking benchmark's work folder (see ../../scripts/prep.py and convert.py). The scoring
follows the chunking benchmark's bench.py (../../scripts/bench.py), so the numbers can be compared with it:
1. "Right paper in top 10": whether any of the 10 best chunks over the whole
   library comes from the question's paper, and the reciprocal rank of the first one.
2. "Answer found": the share of the annotators' evidence words covered by the
   right paper's returned chunk text, filling 1,000 or 2,500 tokens of results
   in rank order. Once over the whole library, once with search limited to the paper.
3. Author and title searches for every paper (see common.author_queries).
Every question is also labelled specific or generic (see specific_questions()).

Every variant removes the reference list first. Variant F reuses variant B's
collection and only adds the card chunks.
Writes results/qasper_<variant>.json after each variant.

Usage: python -I qasper_bench.py A,B,F,C,D,E
"""
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

BASE = c.BASE
# The chunking benchmark's work folder, which holds the Qasper selection and the converted Markdown.
CHUNKBENCH = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
SHINGLE = 5
BUDGETS = (1000, 2500)
K = 50

# ── Evidence matching, copied from the chunking benchmark's bench.py (../../scripts/bench.py) ────────────────────

QASPER_PLACEHOLDER = re.compile(r"^(bibref|inlineform|displayform|secref|tabref|figref)\d*$")


def norm_words(text: str, drop_placeholders: bool = False) -> list[str]:
    """Lower-case alphanumeric words, with accents and hyphenation removed, so PDF and Qasper text compare."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = re.sub(r"(?<=[a-z])-\s*(?=[a-z])", "", text)
    words = re.findall(r"[a-z0-9]+", text)
    if drop_placeholders:
        words = [w for w in words if not QASPER_PLACEHOLDER.match(w)]
    return words


def shingles(words):
    return {tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def covered_words(evidence_words, shingle_set):
    covered = [False] * len(evidence_words)
    for i in range(len(evidence_words) - SHINGLE + 1):
        if tuple(evidence_words[i:i + SHINGLE]) in shingle_set:
            for j in range(i, i + SHINGLE):
                covered[j] = True
    return sum(covered)


def evidence_coverage(evidence_sets, shingle_set):
    best = 0.0
    for paragraphs in evidence_sets:
        total = sum(len(p) for p in paragraphs)
        if total:
            best = max(best, sum(covered_words(p, shingle_set) for p in paragraphs) / total)
    return best


def specific_questions(papers, md_by_id) -> set:
    """
    The questions that name something distinctive about their paper.

    A question is specific when one of its words (not an English stopword)
    appears in at most 5 of the 259 papers, and in its own paper.
    Words are compared after the same normalisation as the evidence matcher,
    over the reference-free Markdown that every variant indexes.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words_by_paper = {aid: set(norm_words(md)) for aid, md in md_by_id.items()}
    document_frequency = {}
    for words in words_by_paper.values():
        for w in words:
            document_frequency[w] = document_frequency.get(w, 0) + 1
    return {q["qid"] for p in papers for q in p["questions"]
            if any(w not in ENGLISH_STOP_WORDS and w in words_by_paper[p["id"]] and document_frequency[w] <= 5
                   for w in norm_words(q["question"]))}


def main():
    variants = sys.argv[1].split(",")
    if "F" in variants and ("B" not in variants or variants.index("B") > variants.index("F")):
        raise SystemExit("Variant F adds card chunks to variant B's collection, so B must be listed before F.")
    selection = json.loads((CHUNKBENCH / "data/selection.json").read_text())
    meta = json.loads((CHUNKBENCH / "data/arxiv_meta.json").read_text())
    md_dir = CHUNKBENCH / "md/layout"
    papers = [p for p in selection if (md_dir / f"{p['id']}.md").exists()]
    # A quick test run: SMOKE_PAPERS=N keeps only N papers and writes results/smoke_*.json instead.
    smoke = int(os.environ.get("SMOKE_PAPERS", "0"))
    if smoke:
        papers = papers[:smoke]
    references_found = {}
    md_by_id = {}
    for p in papers:
        md, how = c.strip_references((md_dir / f"{p['id']}.md").read_text())
        md_by_id[p["id"]] = md
        references_found[how] = references_found.get(how, 0) + 1
    specific = specific_questions(papers, md_by_id)
    n_questions = sum(len(p["questions"]) for p in papers)
    print(f"{len(papers)} papers, {n_questions} questions: {len(specific)} specific, "
          f"{n_questions - len(specific)} generic; references found by {references_found}", flush=True)

    evidence = {q["qid"]: [[w for w in (norm_words(par, drop_placeholders=True) for par in ev_set
                                        if not par.lstrip().startswith("$$")) if len(w) >= SHINGLE]
                           for ev_set in q["evidence_sets"]]
                for p in papers for q in p["questions"]}

    index_dir = BASE / "tmp" / f"qasper_index_{int(time.time())}"
    client, tokenizer = c.setup_jarvis(index_dir)
    abstract_methods = {}
    for number, p in enumerate(papers):
        title, authors = meta[p["id"]]["title"], meta[p["id"]]["authors"]
        p["title"], p["authors"], p["pid"] = title, authors, p["id"]
        p["header"] = c.paper_header(title, authors)
        p["md"] = md_by_id[p["id"]]
        p["pieces"] = c.split_pieces(p["md"], p["header"])
        if number < 10:
            c.check_pieces_match_jarvis(p["md"], p["header"], p["pieces"])
        abstract, how = c.abstract_from_markdown(p["md"])
        abstract_methods[how] = abstract_methods.get(how, 0) + 1
        p["card"] = c.card_text(title, authors, abstract, tokenizer)
    probes = c.author_queries(papers)
    c.store_module.search("warm up", n_results=1, store=c.fresh_collection(client, "warmup"), rerank=False)

    store = None
    base_index_seconds = 0.0
    for variant in variants:
        documents = []
        if variant == "F":
            for p in papers:
                documents.append(c.make_document(p["card"], {"doc_type": "paper", "source": p["id"], "pid": p["id"],
                                                             "cid": f"{p['id']}#card", "body": p["card"]}))
        else:
            if store is not None:
                client.delete_collection(store._collection.name)
            store = c.fresh_collection(client, f"qasper_{variant}")
            for p in papers:
                if variant == "B_native":
                    pairs = [(t, t) for t, _ in c.store_module._split_markdown(p["md"], "")]
                else:
                    pairs = [(c.embed_text(variant, piece, p["header"], p["title"]), piece["text"])
                             for piece in p["pieces"]]
                for index, (embed, body) in enumerate(pairs):
                    documents.append(c.make_document(embed, {"doc_type": "paper", "source": p["id"], "pid": p["id"],
                                                             "cid": f"{p['id']}#{index}", "body": body}))
        t0 = time.perf_counter()
        c.store_module.commit_documents(documents, store=store)
        index_seconds = time.perf_counter() - t0
        if variant == "F":
            index_seconds += base_index_seconds
        else:
            base_index_seconds = index_seconds
        total_chunks = store._collection.count()
        print(f"[{variant}] {total_chunks} chunks, indexed in {index_seconds:.0f} s", flush=True)

        # Token counts of each chunk's text, for the returned-text budget.
        all_docs = c.store_module.get_all(store._collection, include=["metadatas"])
        body_tokens = {}
        bodies = [(m["cid"], m["body"]) for m in all_docs["metadatas"]]
        for (cid, _), n in zip(bodies, c.count_tokens(tokenizer, [b for _, b in bodies])):
            body_tokens[cid] = n
        shingle_cache = {}

        def chunk_shingles(doc, limit_tokens=None):
            text = doc.metadata["body"]
            if limit_tokens is None:
                if doc.metadata["cid"] not in shingle_cache:
                    shingle_cache[doc.metadata["cid"]] = shingles(norm_words(text))
                return shingle_cache[doc.metadata["cid"]]
            cut = int(len(text) * limit_tokens / max(body_tokens[doc.metadata["cid"]], 1))
            return shingles(norm_words(text[:cut]))

        def budget_coverage(hits, aid, budget):
            """Word runs of the right paper's returned chunk text, filling the budget in rank order."""
            used, union = 0, set()
            for doc in hits:
                room = budget - used
                if room <= 0:
                    break
                n = body_tokens[doc.metadata["cid"]]
                if doc.metadata["pid"] == aid:
                    union |= chunk_shingles(doc) if n <= room else chunk_shingles(doc, room)
                used += min(n, room)
            return union

        per_question, latencies = [], []
        for p in papers:
            for q in p["questions"]:
                t0 = time.perf_counter()
                hits = c.store_module.search(q["question"], n_results=K, store=store, rerank=False)
                latencies.append(time.perf_counter() - t0)
                scoped = c.store_module.search(q["question"], n_results=K, store=store, rerank=False,
                                               fields={"source": p["id"]})
                rank = next((i + 1 for i, d in enumerate(hits[:10]) if d.metadata["pid"] == p["id"]), None)
                ranked_papers = c.papers_in_rank_order(hits)
                paper_rank = next((i + 1 for i, pid in enumerate(ranked_papers[:10]) if pid == p["id"]), None)
                record = {"qid": q["qid"], "paper": p["id"], "specific": q["qid"] in specific,
                          "rank": rank, "paper_rank": paper_rank}
                for budget in BUDGETS:
                    record[f"ev{budget}"] = evidence_coverage(evidence[q["qid"]], budget_coverage(hits, p["id"], budget))
                    record[f"scoped_ev{budget}"] = evidence_coverage(evidence[q["qid"]],
                                                                     budget_coverage(scoped, p["id"], budget))
                per_question.append(record)
        per_probe = []
        for probe in probes:
            hits = c.store_module.search(probe["query"], n_results=200, store=store, rerank=False)
            ranked = c.papers_in_rank_order(hits)
            rank = next((i + 1 for i, pid in enumerate(ranked[:10]) if pid == probe["pid"]), None)
            per_probe.append({"pid": probe["pid"], "kind": probe["kind"], "rank": rank})

        def mean_of(records, key):
            return statistics.fmean(key(r) for r in records) if records else float("nan")

        summary = {"variant": variant, "description": c.VARIANTS[variant], "chunks": total_chunks,
                   "index_seconds": index_seconds,
                   "search_p50_ms": statistics.median(latencies[3:]) * 1000,
                   "search_p95_ms": c.percentile(latencies[3:], 0.95) * 1000,
                   "abstract_methods": abstract_methods, "references_found": references_found,
                   "specific_questions": len(specific)}
        for label, records in (("all", per_question), ("specific", [r for r in per_question if r["specific"]]),
                               ("generic", [r for r in per_question if not r["specific"]])):
            summary[f"{label}_hit@10"] = mean_of(records, lambda r: 1.0 if r["rank"] else 0.0)
            summary[f"{label}_mrr@10"] = mean_of(records, lambda r: 1 / r["rank"] if r["rank"] else 0.0)
            summary[f"{label}_paper_recall@10"] = mean_of(records, lambda r: 1.0 if r["paper_rank"] else 0.0)
            for budget in BUDGETS:
                summary[f"{label}_ev{budget}"] = mean_of(records, lambda r: r[f"ev{budget}"])
                summary[f"{label}_scoped_ev{budget}"] = mean_of(records, lambda r: r[f"scoped_ev{budget}"])
        for kind in ("name_title", "surname_topic", "authors", "title"):
            ranks = [x["rank"] for x in per_probe if x["kind"] == kind]
            summary[f"probe_{kind}_hit@10"] = statistics.fmean(1.0 if r else 0.0 for r in ranks)
            summary[f"probe_{kind}_mrr@10"] = statistics.fmean(1 / r if r else 0.0 for r in ranks)
        (BASE / "results" / f"{'smoke_' if smoke else ''}qasper_{variant}.json").write_text(
            json.dumps({"summary": summary, "questions": per_question, "probes": per_probe, "probe_queries": probes}))
        print(f"[{variant}] " + ", ".join(f"{k} {v:.3f}" for k, v in summary.items() if isinstance(v, float)),
              flush=True)


if __name__ == "__main__":
    main()
