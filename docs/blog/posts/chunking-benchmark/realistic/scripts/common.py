"""Shared pieces of the realistic-search benchmark: jarvis setup, reference removal, chunk variants and scoring helpers.

jarvis is imported from the working copy of the repository. The benchmark
removes reference lists itself, so it measures the same thing either way.

Every variant chunks the same reference-free Markdown at the same chunk
boundaries, so only the text put in front of each chunk differs.
jarvis's _splitter() only shrinks a chunk for its prefix when chunk plus
prefix would pass the model's 8,192-token limit, which never happens at 256
tokens. So the boundaries are the same whatever the prefix, and B_native
(bare chunks with boundaries chosen for them) is identical to B.
"""
import math
import os
import random
import re
import statistics
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set REALISTIC_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("REALISTIC_BENCH_DIR", Path.home() / "jarvis-realistic-benchmark"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import MarkdownHeaderTextSplitter  # noqa: E402

import jarvis.core.config as config_module  # noqa: E402
import jarvis.kb.store as store_module  # noqa: E402
from jarvis.core.config import Config  # noqa: E402


ARROW = " › "
VARIANTS = {
    "A": "current: title — authors, then breadcrumb",
    "B": "nothing in front",
    "C": "title only",
    "D": "breadcrumb only, without a heading that repeats the title",
    "E": "title, then breadcrumb without a heading that repeats the title",
    "G": "as E, but no title in front of a chunk whose own text already holds it (the first chunk)",
    "F": "nothing in front, plus one card chunk per paper (title, authors, abstract from the Markdown)",
    "F_meta": "nothing in front, plus one card chunk per paper (title, authors, abstract from arXiv)",
    "B_native": "nothing in front, with jarvis choosing chunk boundaries for bare chunks",
}


# ── jarvis setup ─────────────────────────────────────────────────────────────


def setup_jarvis(index_dir: Path):
    """Point jarvis at a scratch index folder and return a Chroma client and the tokenizer."""
    index_dir.mkdir(parents=True, exist_ok=True)
    config_module._config = Config(rag_dir=index_dir, papers_dir=None, vault_path=index_dir)
    store_module._embeddings = store_module._reranker = store_module._store = None
    cfg = config_module._config
    assert cfg.rerank_model == "" and not cfg.hybrid and cfg.chunk_tokens == 256 and cfg.chunk_overlap_tokens == 32, (
        "The benchmark expects jarvis's defaults: dense search, no re-ranker, 256-token chunks with 32 overlap. "
        f"The config has rerank_model={cfg.rerank_model!r}, hybrid={cfg.hybrid}, "
        f"chunk_tokens={cfg.chunk_tokens}, chunk_overlap_tokens={cfg.chunk_overlap_tokens}."
    )
    client = chromadb.PersistentClient(path=str(index_dir), settings=store_module._chroma_settings())
    tokenizer = store_module._get_embeddings()._client.tokenizer
    return client, tokenizer


def fresh_collection(client, name: str):
    """An empty LangChain store over a new collection of this name."""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return store_module.open_collection(client, name)


# ── References removal ───────────────────────────────────────────────────────
# Copied from the chunking benchmark's bench.py (../../scripts/bench.py): the version that also finds "Bibliographical References".

REF_HEADING = re.compile(
    r"^#{1,6}\s*(?:\*\*)?\s*(?:[0-9IVX]+\.?\s*)?(?:[A-Za-z]+\s+)?(references|bibliography|reference)\s*(?:\*\*)?\s*$",
    re.I | re.M)
REF_PLAIN = re.compile(r"^\s*(?:\*\*)?\s*(references|bibliography)\s*(?:\*\*)?\s*$", re.I | re.M)
NEXT_HEADING = re.compile(r"^#{1,6}\s", re.M)


def strip_references(md: str) -> tuple[str, str]:
    """Remove the references section (up to the next heading). Returns the text and how the section was found."""
    for how, pattern in (("heading", REF_HEADING), ("plain line", REF_PLAIN)):
        match = None
        for match in pattern.finditer(md):
            pass  # the last match: a "References" heading near the end, not a mention in the intro
        if match:
            following = NEXT_HEADING.search(md, match.end())
            end = following.start() if following else len(md)
            return md[:match.start()] + md[end:], how
    return md, "not found"


# ── Title matching and abstracts ─────────────────────────────────────────────


def plain(text: str) -> str:
    """Lower-case words only, with Markdown markup, accents and punctuation removed."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def heading_repeats_title(heading: str, title: str) -> bool:
    """
    Whether a heading is the paper's title, or a piece of it.

    pymupdf4llm usually marks the title as the top heading, sometimes split
    over two heading lines, and sometimes with small differences such as a
    footnote mark. So the test is loose: a close overall match, or a long
    enough heading that sits inside the title.
    """
    h, t = plain(heading), plain(title)
    if not h or not t:
        return False
    if SequenceMatcher(None, h, t).ratio() >= 0.75:
        return True
    return len(h) >= 12 and h in t


def section_heading_levels(md: str) -> list[tuple[str, list[str]]]:
    """jarvis's heading split: (section text, list of heading texts from H1 down to H3)."""
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=store_module._MARKDOWN_HEADERS, strip_headers=False)
    out = []
    for section in splitter.split_text(md):
        levels = [section.metadata[key] for _, key in store_module._MARKDOWN_HEADERS if key in section.metadata]
        out.append((section.page_content, levels))
    return out


ABSTRACT_HEADING = re.compile(r"^#{1,6}\s*(?:\*\*|_)*\s*abstract\b.*$", re.I | re.M)
ABSTRACT_LINE = re.compile(r"^\s*(?:\*\*|_)*\s*abstract\s*(?:\*\*|_)*\s*[:.—–-]?", re.I | re.M)


def abstract_from_markdown(md: str) -> tuple[str, str]:
    """
    Find the abstract in a paper's Markdown. Returns the text and how it was found.

    Tried in order: a heading that says "Abstract" (text up to the next heading);
    a line that starts with "Abstract" (text up to the next heading);
    otherwise the first 1,500 characters after the first heading, which is
    usually the title. The caller cuts the result to a token budget.
    """
    match = ABSTRACT_HEADING.search(md)
    how = "abstract heading"
    if not match:
        match = ABSTRACT_LINE.search(md)
        how = "line starting with Abstract"
    if match:
        following = NEXT_HEADING.search(md, match.end())
        text = md[match.end():following.start() if following else len(md)]
        if len(text.split()) >= 30:
            return " ".join(text.split()), how
    first_heading = NEXT_HEADING.search(md)
    start = md.find("\n", first_heading.start()) if first_heading else 0
    return " ".join(md[max(start, 0):max(start, 0) + 1500].split()), "start of the paper"


# ── Chunk variants ───────────────────────────────────────────────────────────


def paper_header(title: str, authors: str) -> str:
    """The line jarvis puts in front of every chunk of a paper (jarvis/kb/mirror.py)."""
    return f"{title} — {authors}" if authors else title


def split_pieces(md: str, header: str) -> list[dict]:
    """
    Cut reference-free Markdown into chunks exactly as jarvis's _split_markdown() does for this header.

    Returns one dict per chunk with the chunk text and its heading levels, so
    each variant can build its own prefix from the levels.
    """
    pieces = []
    for text, levels in section_heading_levels(md):
        breadcrumb = ARROW.join(levels)
        prefix = "\n".join(line for line in (header, breadcrumb) if line)
        for chunk_text in store_module._splitter(prefix).split_text(text):
            pieces.append({"text": chunk_text, "levels": levels})
    return pieces


def check_pieces_match_jarvis(md: str, header: str, pieces: list[dict]) -> None:
    """Fail loudly if split_pieces() disagrees with jarvis's own build_text_documents() for variant A."""
    expected = [d.page_content for d in store_module.build_text_documents(md, "paper", "x", embed_header=header)]
    got = [embed_text("A", p, header_title_authors=header, title="") for p in pieces]
    if expected != got:
        first = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), min(len(expected), len(got)))
        raise SystemExit(
            f"The benchmark's chunking does not reproduce jarvis's for variant A: jarvis makes {len(expected)} chunks "
            f"and the benchmark {len(got)}, first differing at chunk {first}. The variants would not share "
            "chunk boundaries with what jarvis indexes, so the comparison would be unfair."
        )


def breadcrumb_without_title(levels: list[str], title: str) -> tuple[str, bool]:
    """The breadcrumb with its top heading left out when that heading repeats the title. Also says if it was dropped."""
    if levels and heading_repeats_title(levels[0], title):
        return ARROW.join(levels[1:]), True
    return ARROW.join(levels), False


def text_holds_title(text: str, title: str) -> bool:
    """
    Whether a chunk's own text already contains the paper's title.

    pymupdf4llm usually writes the title as the paper's first heading, so the
    first chunk starts with it. Some papers also repeat the title in the header
    of every page, which pymupdf4llm keeps. Both are reduced to plain words
    before comparing, so markup, accents and a title split over two lines
    still match. A heading that is only part of the title does not count, so
    every chunk ends up with the whole title exactly once.
    """
    return bool(plain(title)) and plain(title) in plain(text)


def embed_text(variant: str, piece: dict, header_title_authors: str, title: str) -> str:
    """The text that is embedded for one chunk under one variant."""
    text, levels = piece["text"], piece["levels"]
    if variant == "A":
        breadcrumb = ARROW.join(levels)
        body = f"{breadcrumb}\n{text}" if breadcrumb else text
        return f"{header_title_authors}\n{body}" if header_title_authors else body
    if variant in ("B", "F", "F_meta", "B_native"):
        return text
    if variant == "C":
        return f"{title}\n{text}"
    crumb, _ = breadcrumb_without_title(levels, title)
    if variant == "D":
        return f"{crumb}\n{text}" if crumb else text
    if variant == "E":
        return "\n".join(x for x in (title, crumb, text) if x)
    if variant == "G":
        # The same as E, except that a chunk which already holds the title in its own
        # text (the paper's first chunk, under the title heading) does not get it twice.
        title_line = "" if text_holds_title(text, title) else title
        return "\n".join(x for x in (title_line, crumb, text) if x)
    raise ValueError(f"Unknown variant {variant!r}. Known variants: {', '.join(VARIANTS)}.")


def card_text(title: str, authors: str, abstract: str, tokenizer, max_tokens: int = 512) -> str:
    """One extra chunk per paper: title, all authors and the abstract, cut to max_tokens of the embedding model."""
    text = f"{title}\n{authors}\n{abstract}" if authors else f"{title}\n{abstract}"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens])


def count_tokens(tokenizer, texts: list[str]) -> list[int]:
    out = []
    for start in range(0, len(texts), 2000):
        out += [len(x) for x in tokenizer(texts[start:start + 2000], add_special_tokens=False)["input_ids"]]
    return out


# ── Author and title searches ───────────────────────────────────────────────

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very via was we were what when where which
while who whom why will with would you your yours yourself yourselves towards toward using use based new""".split())


def title_words(title: str) -> list[str]:
    """Content words of a title, in order, keeping their original spelling. Bare numbers and single letters are left out."""
    return [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", title)
            if w.lower() not in STOPWORDS and len(w) > 1 and not w.isdigit()]


def author_queries(papers: list[dict]) -> list[dict]:
    """
    Realistic searches for one known paper, built from its metadata.

    Each paper dict needs "pid", "title" and "authors" (comma-separated full names).
    The kinds are:
    - "name_title": first author's full name plus the 4 title words rarest across the library's titles.
    - "surname_topic": "papers by <surname> on <first 4 title words>", leaving out a "Name:" lead-in.
    - "authors": the first two authors' names, comma-separated (one name for a single author).
    - "title": the full title, as a control.
    """
    title_document_frequency = {}
    for paper in papers:
        for word in {w.lower() for w in title_words(paper["title"])}:
            title_document_frequency[word] = title_document_frequency.get(word, 0) + 1
    queries = []
    for paper in papers:
        names = [n.strip() for n in paper["authors"].split(",") if n.strip()]
        if not names:
            continue
        words = title_words(paper["title"])
        rarest = sorted(range(len(words)), key=lambda i: (title_document_frequency[words[i].lower()], i))[:4]
        distinctive = [words[i] for i in sorted(rarest)]
        topic_title = paper["title"].split(":", 1)[1] if ":" in paper["title"] and len(paper["title"].split(":", 1)[0].split()) <= 3 else paper["title"]
        topic = title_words(topic_title)[:4] or words[:4]
        surname = [p for p in names[0].split() if p.rstrip(".").lower() not in ("jr", "sr", "ii", "iii")][-1]
        queries.append({"pid": paper["pid"], "kind": "name_title", "query": f"{names[0]} {' '.join(distinctive)}"})
        queries.append({"pid": paper["pid"], "kind": "surname_topic", "query": f"papers by {surname} on {' '.join(topic)}"})
        queries.append({"pid": paper["pid"], "kind": "authors", "query": ", ".join(names[:2])})
        queries.append({"pid": paper["pid"], "kind": "title", "query": paper["title"]})
    return queries


# ── Scoring helpers ──────────────────────────────────────────────────────────


def papers_in_rank_order(hits, key: str = "pid") -> list[str]:
    """Collapse chunk hits to distinct papers, each at the rank of its best chunk."""
    seen, ranked = set(), []
    for doc in hits:
        pid = doc.metadata[key]
        if pid not in seen:
            seen.add(pid)
            ranked.append(pid)
    return ranked


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)] if ordered else float("nan")


def paired_bootstrap(diffs_by_group: dict, resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """
    Mean difference and its 95% interval, resampling groups with replacement.

    A group is one query, or one paper with all of its questions, so that
    questions about the same paper are not treated as independent.
    """
    groups = [g for g in diffs_by_group.values() if g]
    point = statistics.fmean(d for g in groups for d in g)
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        drawn = [g for g in (rng.choice(groups) for _ in groups)]
        samples.append(sum(sum(g) for g in drawn) / sum(len(g) for g in drawn))
    samples.sort()
    return point, samples[int(0.025 * resamples)], samples[int(0.975 * resamples) - 1]


def make_document(embed: str, metadata: dict) -> Document:
    return Document(page_content=embed, metadata=metadata)
