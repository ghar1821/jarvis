"""Benchmark chunking strategies for scientific PDFs through jarvis's own indexing and search.

The questions and evidence come from Qasper (questions about NLP papers, with
the paragraphs that answer them marked by annotators). The PDFs come from arXiv
and are converted to Markdown once by convert.py.

For each strategy the script:
1. Chunks every paper's Markdown, and times the chunking.
2. Writes all papers into ONE fresh Chroma collection through jarvis's
   commit_documents(), which embeds the chunks. This is timed too.
3. Runs every question through jarvis's search() over the whole library, and
   again restricted to the question's own paper.
4. Scores where the right paper's first chunk ranks, and how much of the
   evidence text is covered by the returned chunks within a fixed budget of
   returned tokens.
Writes results/<run name>.json with the per-question scores.

Usage (from the jarvis repo root, so jarvis is importable):
  uv run --no-sync --with chonkie==1.7.0 python bench.py --md layout --strategies jarvis_256,... --name run1
"""
import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
import unicodedata
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import MarkdownHeaderTextSplitter  # noqa: E402

import jarvis.core.config as config_module  # noqa: E402
import jarvis.kb.store as store_module  # noqa: E402
from jarvis.core.config import Config  # noqa: E402

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set CHUNK_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
SHINGLE = 5
BUDGETS = (1000, 2500)
K = 50

# ── Text normalisation and evidence matching ─────────────────────────────────

QASPER_PLACEHOLDER = re.compile(r"^(bibref|inlineform|displayform|secref|tabref|figref)\d*$")


def norm_words(text: str, drop_placeholders: bool = False) -> list[str]:
    """Lower-case alphanumeric words, with accents and hyphenation removed, so PDF and Qasper text compare."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    # "docu- ment" (line-break hyphen) and "question-answering" both become one word, on both sides.
    text = re.sub(r"(?<=[a-z])-\s*(?=[a-z])", "", text)
    words = re.findall(r"[a-z0-9]+", text)
    if drop_placeholders:
        words = [w for w in words if not QASPER_PLACEHOLDER.match(w)]
    return words


def shingles(words: list[str]) -> set:
    return {tuple(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def covered_words(evidence_words: list[str], shingle_set: set) -> int:
    """How many evidence words sit inside at least one 5-word run that also appears in the retrieved text."""
    covered = [False] * len(evidence_words)
    for i in range(len(evidence_words) - SHINGLE + 1):
        if tuple(evidence_words[i:i + SHINGLE]) in shingle_set:
            for j in range(i, i + SHINGLE):
                covered[j] = True
    return sum(covered)


def evidence_coverage(evidence_sets: list[list[list[str]]], shingle_set: set) -> float:
    """Best share of evidence words covered, over the annotators' evidence sets."""
    best = 0.0
    for paragraphs in evidence_sets:
        total = sum(len(p) for p in paragraphs)
        if total == 0:
            continue
        best = max(best, sum(covered_words(p, shingle_set) for p in paragraphs) / total)
    return best


# ── References detection ─────────────────────────────────────────────────────

REF_HEADING = re.compile(
    r"^#{1,6}\s*(?:\*\*)?\s*(?:[0-9IVX]+\.?\s*)?(?:[A-Za-z]+\s+)?(references|bibliography|reference)\s*(?:\*\*)?\s*$",
    re.I | re.M)
REF_PLAIN = re.compile(r"^\s*(?:\*\*)?\s*(references|bibliography)\s*(?:\*\*)?\s*$", re.I | re.M)
NEXT_HEADING = re.compile(r"^#{1,6}\s", re.M)


def strip_references(md: str) -> tuple[str, str]:
    """Remove the references section (up to the next heading). Returns the text and how it was found."""
    for how, pattern in (("heading", REF_HEADING), ("plain line", REF_PLAIN)):
        match = None
        for match in pattern.finditer(md):
            pass  # the last match: a "References" heading near the end, not a mention in the intro
        if match:
            following = NEXT_HEADING.search(md, match.end())
            end = following.start() if following else len(md)
            return md[:match.start()] + md[end:], how
    return md, "not found"


CITATION_HINT = re.compile(r"et al\.|proceedings|in proc|arxiv|conference|journal|association for|pp\.", re.I)
YEAR = re.compile(r"\b(19|20)\d{2}\b")


def looks_like_references(section: str, text: str) -> bool:
    if re.search(r"references|bibliography", section, re.I):
        return True
    return len(YEAR.findall(text)) >= 5 and len(CITATION_HINT.findall(text)) >= 4


# ── Chunking strategies ──────────────────────────────────────────────────────

HEADERS = store_module._MARKDOWN_HEADERS


def set_chunking(tokens: int, overlap: int) -> None:
    """Point jarvis's config at new chunk settings, keeping the loaded embedding model."""
    config_module._config = replace(config_module._config, chunk_tokens=tokens, chunk_overlap_tokens=overlap)


def sections_of(md: str):
    """jarvis's heading split: (section text, breadcrumb) pairs."""
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)
    for section in splitter.split_text(md):
        breadcrumb = " › ".join(section.metadata[k] for _, k in HEADERS if k in section.metadata)
        yield section.page_content, breadcrumb


def with_prefix(header: str, breadcrumb: str, text: str) -> str:
    """The embedded text build_text_documents() makes: header, breadcrumb, chunk."""
    body = f"{breadcrumb}\n{text}" if breadcrumb else text
    return f"{header}\n{body}" if header else body


def chunks_jarvis(md, header):
    """jarvis's own build_text_documents(), at whatever chunk settings the config holds."""
    docs = store_module.build_text_documents(md, "paper", "x", embed_header=header)
    return [{"embed": d.page_content, "section": d.metadata["section"]} for d in docs]


def chunks_no_prefix(md, header):
    """Same chunk boundaries as jarvis, but the embedded text is the bare chunk."""
    return [{"embed": text, "section": crumb} for text, crumb in store_module._split_markdown(md, header)]


def chunks_title_only(md, header):
    """jarvis's chunks with the paper title (no authors) and the breadcrumb in front."""
    title = header.split(" — ")[0]
    return [{"embed": with_prefix(title, crumb, text), "section": crumb, "show_body": text}
            for text, crumb in store_module._split_markdown(md, header)]


def chunks_breadcrumb_only(md, header):
    """jarvis's chunks with only the heading breadcrumb in front (no title or authors)."""
    return [{"embed": with_prefix("", crumb, text), "section": crumb, "show_body": text}
            for text, crumb in store_module._split_markdown(md, header)]


def chunks_no_headings(md, header):
    """Recursive token splitting over the whole Markdown, with only the title/authors line in front."""
    return [{"embed": f"{header}\n{text}", "section": ""} for text in store_module._splitter(header).split_text(md)]


_chonkie_cache = {}


def chunks_sentence(md, header):
    """Pack whole sentences up to 256 tokens (32 overlap) inside each heading section, jarvis's prefix in front."""
    from chonkie import SentenceChunker
    if "sentence" not in _chonkie_cache:
        tokenizer = store_module._get_embeddings()._client.tokenizer
        _chonkie_cache["sentence"] = SentenceChunker(tokenizer=tokenizer, chunk_size=256, chunk_overlap=32)
    chunker = _chonkie_cache["sentence"]
    out = []
    for text, crumb in sections_of(md):
        for chunk in chunker.chunk(text):
            if chunk.text.strip():
                out.append({"embed": with_prefix(header, crumb, chunk.text.strip()), "section": crumb})
    return out


def chunks_semantic(md, header, threshold):
    """Split each heading section where Granite's similarity between neighbouring sentences drops, capped at 256 tokens."""
    from chonkie import SemanticChunker
    from chonkie.embeddings import SentenceTransformerEmbeddings
    key = ("semantic", threshold)
    if key not in _chonkie_cache:
        model = store_module._get_embeddings()._client
        _chonkie_cache[key] = SemanticChunker(
            embedding_model=SentenceTransformerEmbeddings(model), threshold=threshold, chunk_size=256)
    chunker = _chonkie_cache[key]
    out = []
    for text, crumb in sections_of(md):
        for chunk in chunker.chunk(text):
            if chunk.text.strip():
                out.append({"embed": with_prefix(header, crumb, chunk.text.strip()), "section": crumb})
    return out


def chunks_small_to_big(md, header):
    """Embed 128-token children; return the 512-token parent window each child sits in."""
    out = []
    for text, crumb in sections_of(md):
        prefix = "\n".join(x for x in (header, crumb) if x)
        set_chunking(512, 0)
        parents = store_module._splitter(prefix).split_text(text)
        set_chunking(128, 16)
        child_splitter = store_module._splitter(prefix)
        for parent in parents:
            pid = len(out)
            for child in child_splitter.split_text(parent):
                out.append({"embed": with_prefix(header, crumb, child), "section": crumb,
                            "show": with_prefix(header, crumb, parent), "pid": f"p{pid}"})
    set_chunking(256, 32)
    return out


def late_chunk_embeddings(md, header):
    """
    jarvis's 256-token chunks, embedded by late chunking.

    The idea is to run the model once over a long window of the paper (up to
    8,192 tokens), so every token's vector has seen its surroundings, and then
    average the token vectors that fall inside each chunk.
    Assumption: Granite's token vectors can be mean-pooled, although the model
    itself pools with the first ([CLS]) token.
    """
    import torch
    model = store_module._get_embeddings()._client
    tokenizer = model.tokenizer
    auto_model = model[0].auto_model
    # Build one string for the paper and remember where each chunk lies in it.
    pieces, spans, chunks = [header + "\n\n"], [], []
    offset = len(pieces[0])
    for text, crumb in sections_of(md):
        prefix = "\n".join(x for x in (header, crumb) if x)
        search_from = 0
        for chunk_text in store_module._splitter(prefix).split_text(text):
            position = text.find(chunk_text, search_from)
            if position < 0:
                position = text.find(chunk_text)
            span = (offset + position, offset + position + len(chunk_text)) if position >= 0 else None
            if position >= 0:
                search_from = position + 1
            spans.append(span)
            chunks.append({"embed": with_prefix(header, crumb, chunk_text), "section": crumb})
        pieces.append(text + "\n\n")
        offset += len(text) + 2
    full = "".join(pieces)
    encoding = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoding["input_ids"], encoding["offset_mapping"]
    window = 8190
    token_vectors = []
    with torch.no_grad():
        for start in range(0, len(ids), window):
            window_ids = [tokenizer.cls_token_id] + ids[start:start + window] + [tokenizer.sep_token_id]
            tensor = torch.tensor([window_ids], device=model.device)
            hidden = auto_model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).last_hidden_state[0]
            token_vectors.append(hidden[1:-1].float().cpu())
    token_vectors = torch.cat(token_vectors)
    starts = torch.tensor([o[0] for o in offsets])
    ends = torch.tensor([o[1] for o in offsets])
    fallback = [i for i, s in enumerate(spans) if s is None]
    vectors = [None] * len(chunks)
    for i, span in enumerate(spans):
        if span is None:
            continue
        mask = (starts >= span[0]) & (ends <= span[1])
        if not mask.any():
            fallback.append(i)
            continue
        v = token_vectors[mask].mean(0)
        vectors[i] = (v / v.norm()).tolist()
    if fallback:
        encoded = model.encode([chunks[i]["embed"] for i in fallback], normalize_embeddings=True)
        for i, v in zip(fallback, encoded):
            vectors[i] = v.tolist()
    for chunk, v in zip(chunks, vectors):
        chunk["vector"] = v
    return chunks, len(fallback)


_current_paper = {"id": ""}


def chunks_docling_hybrid(md, header):
    """Docling's HybridChunker output (made by docling_convert.py), with jarvis's title/authors line in front."""
    path = BASE / "md/docling_chunks" / f"{_current_paper['id']}.json"
    out = []
    for chunk in json.loads(path.read_text()):
        crumb = " › ".join(chunk["headings"])
        out.append({"embed": f"{header}\n{chunk['contextualized']}", "section": crumb, "show_body": chunk["text"]})
    return out


STRATEGIES = {
    "docling_hybrid": (None, chunks_docling_hybrid, 256, 32),
    # name: (md transform, chunk function, chunk tokens, overlap)
    "jarvis_256": (None, chunks_jarvis, 256, 32),
    "jarvis_128": (None, chunks_jarvis, 128, 16),
    "jarvis_512": (None, chunks_jarvis, 512, 64),
    "jarvis_1024": (None, chunks_jarvis, 1024, 128),
    "jarvis_256_ov0": (None, chunks_jarvis, 256, 0),
    "noprefix_256": (None, chunks_no_prefix, 256, 32),
    "titleonly_256": (None, chunks_title_only, 256, 32),
    "crumbonly_256": (None, chunks_breadcrumb_only, 256, 32),
    "noheadings_256": (None, chunks_no_headings, 256, 32),
    "sentence_256": (None, chunks_sentence, 256, 32),
    # Thresholds: Granite rates neighbouring sentences of a paper as very similar, so 0.25 splits
    # rarely (about 1.35x as many chunks as jarvis_256) and 0.6 often (about 2x).
    "semantic_t25": (None, lambda md, h: chunks_semantic(md, h, 0.25), 256, 32),
    "semantic_t60": (None, lambda md, h: chunks_semantic(md, h, 0.60), 256, 32),
    "late_256": (None, "late", 256, 32),
    "norefs_256": ("strip_refs", chunks_jarvis, 256, 32),
    "noprefix_norefs_256": ("strip_refs", chunks_no_prefix, 256, 32),
    "noprefix_512": (None, chunks_no_prefix, 512, 64),
    "small2big_128_512": (None, chunks_small_to_big, 256, 32),
}


# ── Running one strategy ─────────────────────────────────────────────────────


def run_strategy(name, papers, md_by_id, meta, client, tokenizer, evidence, fulltext_shingles):
    transform, chunk_fn, tokens, overlap = STRATEGIES[name]
    set_chunking(tokens, overlap)
    documents, vectors = [], []
    refs_detection = {}
    t0 = time.perf_counter()
    late_fallbacks = 0
    for paper in papers:
        aid = paper["id"]
        md = md_by_id[aid]
        if transform == "strip_refs":
            md, how = strip_references(md)
            refs_detection[how] = refs_detection.get(how, 0) + 1
        _current_paper["id"] = aid
        title, authors = meta[aid]["title"], meta[aid]["authors"]
        header = f"{title} — {authors}" if authors else title
        if chunk_fn == "late":
            chunks, n_fb = late_chunk_embeddings(md, header)
            late_fallbacks += n_fb
        else:
            chunks = chunk_fn(md, header)
        source = (BASE / "pdfs" / f"{aid}.pdf").as_uri()
        for index, chunk in enumerate(chunks):
            show = chunk.get("show", chunk["embed"])
            metadata = {
                "doc_type": "paper", "source": source, "title": title, "authors": authors,
                "arxiv_id": aid, "chunk_index": index, "section": chunk["section"],
                "cid": f"{aid}#{index}", "pid": f"{aid}#{chunk.get('pid', index)}",
                "refs": looks_like_references(chunk["section"], chunk["embed"]),
            }
            if "show" in chunk:
                metadata["show"] = show
            # The chunk body: the returned text without the title/authors and breadcrumb lines.
            prefix = with_prefix(header, chunk["section"], "")
            metadata["body"] = chunk.get("show_body") or (show[len(prefix):] if show.startswith(prefix) else show)
            documents.append(Document(page_content=chunk["embed"], metadata=metadata))
            if "vector" in chunk:
                vectors.append(chunk["vector"])
    chunk_seconds = time.perf_counter() - t0
    set_chunking(tokens, overlap)

    # Token counts of what a search returns, used for the returned-text budget.
    show_texts = [d.metadata.get("show", d.page_content) for d in documents]
    show_tokens = [len(x) for x in tokenizer(show_texts, add_special_tokens=False)["input_ids"]]
    embed_tokens = [len(x) for x in tokenizer([d.page_content for d in documents], add_special_tokens=False)["input_ids"]]
    body_tokens = [len(x) for x in tokenizer([d.metadata["body"] for d in documents], add_special_tokens=False)["input_ids"]]
    tokens_by_kind = {"show": {d.metadata["cid"]: n for d, n in zip(documents, show_tokens)},
                      "body": {d.metadata["cid"]: n for d, n in zip(documents, body_tokens)}}

    collection_name = f"bench_{name}".replace(".", "_")
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    store = store_module.open_collection(client, collection_name)
    t0 = time.perf_counter()
    if chunk_fn == "late":
        # Vectors were made above; write them as they are.
        for start in range(0, len(documents), 5000):
            batch = documents[start:start + 5000]
            store._collection.add(
                ids=[d.metadata["cid"] for d in batch],
                embeddings=vectors[start:start + 5000],
                documents=[d.page_content for d in batch],
                metadatas=[d.metadata for d in batch])
    else:
        store_module.commit_documents(documents, store=store)
    embed_seconds = time.perf_counter() - t0
    print(f"[{name}] {len(documents)} chunks, chunking {chunk_seconds:.1f} s, embedding+write {embed_seconds:.1f} s",
          flush=True)

    # Search every question, over the whole library and within its own paper.
    shingle_cache = {}

    def text_of(doc, kind):
        return doc.metadata["body"] if kind == "body" else doc.metadata.get("show", doc.page_content)

    def shingles_for(doc, kind, limit_tokens=None):
        text = text_of(doc, kind)
        if limit_tokens is None:
            key = (doc.metadata["cid"], kind)
            if key not in shingle_cache:
                shingle_cache[key] = shingles(norm_words(text))
            return shingle_cache[key]
        cut = int(len(text) * limit_tokens / max(tokens_by_kind[kind][doc.metadata["cid"]], 1))
        return shingles(norm_words(text[:cut]))

    def budget_coverage(hits, aid, budget, kind="body"):
        """
        Word runs of the right paper's returned text, filling the budget in rank order.

        kind "body" counts only the chunk text toward the budget; "show" counts
        everything search returns, including the title/authors and breadcrumb lines.
        The last chunk that does not fit whole is cut to the room left.
        """
        used, union, seen_parents = 0, set(), set()
        for doc in hits:
            if doc.metadata["pid"] in seen_parents:
                continue  # small-to-big: a parent already returned is not returned twice
            seen_parents.add(doc.metadata["pid"])
            n = tokens_by_kind[kind][doc.metadata["cid"]]
            room = budget - used
            if room <= 0:
                break
            if doc.metadata["arxiv_id"] == aid:
                union |= shingles_for(doc, kind) if n <= room else shingles_for(doc, kind, room)
            used += min(n, room)
        return union

    per_question = []
    latencies = []
    for paper in papers:
        aid = paper["id"]
        source = (BASE / "pdfs" / f"{aid}.pdf").as_uri()
        for q in paper["questions"]:
            ev = evidence[q["qid"]]
            t0 = time.perf_counter()
            hits = store_module.search(q["question"], n_results=K, store=store, rerank=False)
            latencies.append(time.perf_counter() - t0)
            scoped = store_module.search(q["question"], n_results=K, store=store, rerank=False,
                                         fields={"source": source})
            # Rank of the first chunk from the right paper, among the top 10 returned chunks
            # (small-to-big counts distinct parents, which is what it returns).
            shown, seen = [], set()
            for doc in hits:
                if doc.metadata["pid"] not in seen:
                    seen.add(doc.metadata["pid"])
                    shown.append(doc)
            top10 = shown[:10]
            rank = next((i + 1 for i, d in enumerate(top10) if d.metadata["arxiv_id"] == aid), None)
            record = {"qid": q["qid"], "paper": aid, "rank": rank,
                      "refs_top10": sum(1 for d in top10 if d.metadata["refs"]),
                      "findable": evidence_coverage(ev, fulltext_shingles[aid])}
            for budget in BUDGETS:
                record[f"ev{budget}"] = evidence_coverage(ev, budget_coverage(hits, aid, budget))
                record[f"scoped_ev{budget}"] = evidence_coverage(ev, budget_coverage(scoped, aid, budget))
                record[f"full_ev{budget}"] = evidence_coverage(ev, budget_coverage(hits, aid, budget, "show"))
            per_question.append(record)
    # Title and author probes: can a search for a paper's title, or for its first two
    # authors' names, find that paper? This is what the title/authors prefix is for.
    probes = {"title": [], "authors": []}
    for paper in papers:
        aid = paper["id"]
        title, authors = meta[aid]["title"], meta[aid]["authors"]
        for kind, query in (("title", title), ("authors", ", ".join(authors.split(", ")[:2]))):
            hits = store_module.search(query, n_results=10, store=store, rerank=False)
            rank = next((i + 1 for i, d in enumerate(hits) if d.metadata["arxiv_id"] == aid), None)
            probes[kind].append(1 / rank if rank else 0.0)
    probe_summary = {f"{kind}_mrr": statistics.mean(v) for kind, v in probes.items()}
    probe_summary.update({f"{kind}_hit10": statistics.mean(1.0 if x else 0.0 for x in v) for kind, v in probes.items()})
    print(f"[{name}] probes {probe_summary}", flush=True)
    client.delete_collection(collection_name)

    latencies_sorted = sorted(latencies[3:])
    summary = {
        "strategy": name, "chunks": len(documents),
        "mean_embedded_tokens": statistics.mean(embed_tokens),
        "mean_returned_tokens": statistics.mean(show_tokens),
        "mean_body_tokens": statistics.mean(body_tokens),
        "chunk_seconds": chunk_seconds, "embed_seconds": embed_seconds,
        "search_p50": latencies_sorted[len(latencies_sorted) // 2],
        "search_p95": latencies_sorted[int(len(latencies_sorted) * 0.95)],
        "refs_detection": refs_detection, **probe_summary, "late_fallback_chunks": late_fallbacks,
    }
    return summary, per_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--md", default="layout", help="Which cached Markdown folder under md/ to read.")
    parser.add_argument("--strategies", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--papers", default="", help="Optional file with a list of arXiv ids to restrict to.")
    args = parser.parse_args()

    selection = json.loads((BASE / "data/selection.json").read_text())
    meta = json.loads((BASE / "data/arxiv_meta.json").read_text())
    md_dir = BASE / "md" / args.md
    papers = [p for p in selection if (md_dir / f"{p['id']}.md").exists()]
    if args.papers:
        wanted = set(Path(args.papers).read_text().split())
        papers = [p for p in papers if p["id"] in wanted]
    md_by_id = {p["id"]: (md_dir / f"{p['id']}.md").read_text() for p in papers}
    print(f"{len(papers)} papers, {sum(len(p['questions']) for p in papers)} questions, Markdown from md/{args.md}",
          flush=True)

    # Display equations ("$$...$$") are LaTeX in Qasper and cannot be matched to PDF text, so they are left out.
    evidence = {q["qid"]: [[w for w in (norm_words(par, drop_placeholders=True) for par in ev_set
                                        if not par.lstrip().startswith("$$")) if len(w) >= SHINGLE]
                           for ev_set in q["evidence_sets"]]
                for p in papers for q in p["questions"]}
    fulltext_shingles = {aid: shingles(norm_words(md)) for aid, md in md_by_id.items()}

    tmp = tempfile.mkdtemp(dir=BASE / "tmp")
    config_module._config = Config(rag_dir=Path(tmp), papers_dir=None, vault_path=Path(tmp))
    store_module._embeddings = store_module._reranker = store_module._store = None
    client = chromadb.PersistentClient(path=tmp, settings=store_module._chroma_settings())
    tokenizer = store_module._get_embeddings()._client.tokenizer
    store_module.search("warm up", n_results=1, store=store_module.open_collection(client, "warmup"), rerank=False)

    out_path = BASE / "results" / f"{args.name}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in args.strategies.split(","):
        summary, per_question = run_strategy(name, papers, md_by_id, meta, client, tokenizer, evidence,
                                             fulltext_shingles)
        summary["md"] = args.md
        results[name] = {"summary": summary, "questions": per_question}
        out_path.write_text(json.dumps(results))
        n = len(per_question)
        mrr = sum(1 / r["rank"] for r in per_question if r["rank"]) / n
        print(f"[{name}] MRR@10 {mrr:.3f} hit@10 {sum(1 for r in per_question if r['rank']) / n:.3f} "
              + " ".join(f"ev{b} {statistics.mean(r[f'ev{b}'] for r in per_question):.3f}" for b in BUDGETS)
              + " " + " ".join(f"scoped{b} {statistics.mean(r[f'scoped_ev{b}'] for r in per_question):.3f}"
                               for b in BUDGETS)
              + " " + " ".join(f"full{b} {statistics.mean(r[f'full_ev{b}'] for r in per_question):.3f}" for b in BUDGETS)
              + f" p95 {summary['search_p95'] * 1000:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
