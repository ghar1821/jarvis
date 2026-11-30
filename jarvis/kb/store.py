"""
Knowledge base storage and retrieval, using LangChain + ChromaDB.

One collection with a flat document schema. What goes into it — which files,
and when — is decided by jarvis/kb/mirror.py; this module only stores chunks
and searches them.

Document schema
---------------
  page_content : str   — chunked text (embedded for similarity search)
  metadata:
    date_added  : str  — ISO timestamp of when the chunk was indexed
    doc_type    : str  — "paper" | "note"
    source      : str  — file:/// URI for papers, "local" for vault notes
    title       : str  — display title
    authors     : str  — comma-separated authors, papers only (optional)
    doi         : str  — DOI, papers only (optional)
    arxiv_id    : str  — arXiv ID without version, papers only (optional)
    file_path   : str  — vault-relative path for notes, absolute for papers
    content_hash: str  — SHA-256 of the whole file, for change and move detection
    chunk_index : int  — position of this chunk within its source document
    section     : str  — markdown header breadcrumb ("H1 › H2"), "" if none
    modified_at : str  — ISO mtime of the source file

  PDF annotation chunks (see build_annotation_documents) additionally carry:
    annotation_kind : str — "highlight" | "comment" (absent on body chunks)
    page            : int — 1-indexed PDF page the annotation came from
    note_text       : str — the user's typed comment, "" if none
  They share source/file_path/doc_type with the paper's body chunks, so every
  delete path sweeps them along automatically.

The collection itself carries two tags, checked every time it is opened:
embed_model (the model its vectors came from) and index_schema (the version
of this layout). An index from an older layout is refused with a pointer to
`kb rebuild`, which recreates it from the files.
"""

import fcntl
import re
import sys
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from jarvis.core.config import get_config
from jarvis.core.errors import ConfigError, KBCorruptionError, RAGError, ServerAuthError
from jarvis.core.files import make_private_dir
from jarvis.core.logs import get_logger

log = get_logger(__name__)

COLLECTION_NAME = "knowledge_base"

# Bumped whenever the stored layout changes in a way old chunks cannot follow.
# 2: no "visibility" field, no private, chat or digest chunks.
# 3: papers' reference lists are left out.
# 4: no chunk repeats its header, and papers' headers hold the title only.
INDEX_SCHEMA = 4

# The shared secret the knowledge-base server checks on every request. It is
# created by `kb serve` (see jarvis/kb/serve.py) and readable only by you.
TOKEN_FILE = Path.home() / ".jarvis" / "state" / "server_token"

_embeddings: HuggingFaceEmbeddings | None = None
_reranker: CrossEncoder | None = None
_device: str | None = None
_store: Chroma | None = None


@contextmanager
def _kb_write_lock():
    """
    Cross-process advisory lock serialising direct writes to the index files.

    Normally the knowledge-base server owns the index and serialises
    everything itself, so this lock has nothing to do. It matters on the
    direct path, where one-shot `kb` commands open the directory themselves
    because the server is not running. Two of those could otherwise write to
    the same SQLite file at once.
    """
    lock_dir = get_config().rag_dir
    make_private_dir(lock_dir)
    with open(lock_dir / ".write.lock", "w") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)


# Records fetched per request. SQLite refuses a query with more than 32,766
# parameters, and Chroma spends parameters per record, so fetching a large
# index in one go fails outright ("too many SQL variables"). About 1,000
# papers is enough to hit it. 5,000 is also under Chroma's 5,461-record
# limit on a single write.
_PAGE_SIZE = 5000


def get_all(collection, **get_kwargs) -> dict:
    """
    collection.get(**get_kwargs), fetched in pages of _PAGE_SIZE records.

    Returns {"ids", "documents", "metadatas"} with every matching record. A
    list is empty when it was not asked for in include=. A write landing
    between two pages can make a reader miss or repeat a record. That is
    harmless for the readers here, which rebuild their view on the next call.
    """
    merged: dict = {"ids": [], "documents": [], "metadatas": []}
    offset = 0
    while True:
        page = collection.get(limit=_PAGE_SIZE, offset=offset, **get_kwargs)
        merged["ids"] += page["ids"]
        for key in ("documents", "metadatas"):
            if page.get(key):
                merged[key] += page[key]
        if len(page["ids"]) < _PAGE_SIZE:
            return merged
        offset += _PAGE_SIZE


def _diagnose_kb_error(exc: Exception, fallback_message: str) -> RAGError:
    """
    Map a raw ChromaDB failure to the most actionable error we can raise.

    Three signatures get a specific diagnosis instead of a generic RAGError:

    - The server not answering. Everything else is unreachable too, so say so
      rather than letting a connection error surface as a search failure.

    - "Error finding id": the index could not resolve a chunk id. The server
      owns the index, so a reader cannot be holding a stale copy; if this
      appears, the index genuinely cannot resolve its own ids, and
      `kb rebuild` (from the files) is the answer.

    - "Collection [...] does not exist": a client resolves a collection to an
      id once, and `kb rebuild` swaps in a rebuilt collection with a new id,
      so a process that was already connected still names the old one.
      Restarting it is the fix.
    """
    text = str(exc)
    if _looks_like_server_down(exc):
        return RAGError(f"{_SERVER_DOWN_HELP}\n  ({exc})")
    if "Error finding id" in text:
        return KBCorruptionError(
            "The knowledge-base index could not resolve a chunk id it holds a "
            "reference to. Run `uv run kb doctor` to check the index; "
            "`uv run kb rebuild` recreates it from your vault and papers "
            "folders — nothing is lost, every entry comes from a file."
        )
    if "does not exist" in text and "Collection" in text:
        return KBCorruptionError(
            "The knowledge-base collection was rebuilt (by `kb rebuild`) while "
            "this process was running, so it still refers to the collection "
            "that was replaced. Fix: restart this process (your MCP client, "
            "or `kb serve`) — nothing is lost; the rebuilt index is intact."
        )
    return RAGError(fallback_message)


def _looks_like_server_down(exc: Exception) -> bool:
    """
    Whether this failure is the server being unreachable rather than a problem
    with the data.

    Matched on the exception text because the httpx/chromadb error types differ
    by transport and version. The markers are deliberately specific: "connect"
    on its own would also swallow "connection reset by peer", which is a
    different fault and deserves its own message.
    """
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "connection refused",
            "failed to connect",
            "could not connect",
            "cannot connect",
            "max retries",
        )
    )


# ── Singletons ────────────────────────────────────────────────────────────────


def pick_device() -> tuple[str, str]:
    """
    The device the models run on, and a description of it for people.

    Checked in this order: "cuda", "xpu" (Intel), "mps" (Apple), then CPU.
    "cuda" is PyTorch's name for both NVIDIA and AMD GPUs: the ROCm build of
    PyTorch exposes AMD cards through the same torch.cuda API. The
    description names the real vendor, so a log line saying "cuda" on an AMD
    machine does not look like a mistake.

    An AMD or Intel GPU only shows up with the matching PyTorch build (see
    the README's install step). Without it, PyTorch sees no GPU and this
    returns CPU.
    """
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if getattr(torch.version, "hip", None):
            return "cuda", f"AMD GPU (ROCm {torch.version.hip}): {name}"
        return "cuda", f"NVIDIA GPU (CUDA {torch.version.cuda}): {name}"
    intel = getattr(torch, "xpu", None)
    if intel is not None and intel.is_available():
        return "xpu", f"Intel GPU: {intel.get_device_name(0)}"
    if torch.backends.mps.is_available():
        return "mps", "Apple GPU (Metal)"
    return "cpu", "CPU"


def _model_device() -> str:
    """pick_device()'s device, logged once, with a warning when it is the CPU."""
    global _device
    if _device is None:
        _device, description = pick_device()
        if _device == "cpu":
            log.warning(
                "No GPU that PyTorch can use was found, so the models run on the "
                "CPU and indexing and search will be slower. On an AMD or Intel "
                "GPU, install the matching PyTorch build (see the README's install "
                "step)."
            )
        else:
            log.info("models run on: %s", description)
    return _device


def build_embeddings(
    model_name: str, query_prefix: str = "", device: str | None = None,
) -> HuggingFaceEmbeddings:
    """
    Construct a HuggingFace embedding model.

    Embeddings are L2-normalised so cosine similarity and inner product agree.
    When query_prefix is set (BGE-style models are trained with an asymmetric
    instruction prefix), it is prepended to queries only — never to documents.
    device=None lets sentence-transformers choose; jarvis passes pick_device()'s.
    """
    query_encode_kwargs = {"normalize_embeddings": True}
    if query_prefix:
        query_encode_kwargs["prompt"] = query_prefix
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device} if device else {},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs=query_encode_kwargs,
    )


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        cfg = get_config()
        # stderr: stdout is the protocol channel inside jarvis-mcp.
        print("Loading embedding model...", file=sys.stderr, flush=True)
        _embeddings = build_embeddings(cfg.embed_model, cfg.query_prefix, _model_device())
    return _embeddings


def _get_reranker() -> CrossEncoder | None:
    """
    Return the cross-encoder used to re-rank search candidates, or None when
    re-ranking is disabled (empty rerank_model in config).
    """
    global _reranker
    cfg = get_config()
    if not cfg.rerank_model:
        return None
    if _reranker is None:
        print("Loading reranker...", file=sys.stderr, flush=True)
        _reranker = CrossEncoder(cfg.rerank_model, device=_model_device())
    return _reranker


def _chroma_settings(token: str = "") -> Settings:
    """
    Chroma client settings: usage reporting off, and the server token if any.

    Built fresh per client rather than shared: constructing an HttpClient
    stamps the server transport into the Settings object it is handed, so a
    reused instance would then tell a PersistentClient to go looking for a
    server too — which is exactly the fallback path that must not do that.

    Telemetry is a constructor argument rather than an environment variable,
    which is why it lives here and not in jarvis/__init__.py.
    """
    if not token:
        return Settings(anonymized_telemetry=False)
    return Settings(
        anonymized_telemetry=False,
        chroma_client_auth_provider="chromadb.auth.token_authn.TokenAuthClientProvider",
        chroma_client_auth_credentials=token,
    )


_SERVER_DOWN_HELP = (
    "The knowledge-base server is not running.\n"
    "  Start it with:  uv run kb serve\n"
    "  It needs to stay running (tmux or its own terminal)."
)


def read_server_token(token_file: Path | None = None) -> str:
    """The server token written by `kb serve`, or "" if it has never run."""
    try:
        return (token_file or TOKEN_FILE).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def _server_client(port: int):
    """
    Connect to the knowledge-base server, or raise if it is not answering.

    The server listens on 127.0.0.1 only and refuses any request without the
    token from ~/.jarvis/state/server_token. Without the token, any program
    on this machine (or a web page using DNS rebinding) could read the whole
    index or plant text in it for your MCP client to read.
    """
    import chromadb
    from chromadb.errors import ChromaAuthError

    token = read_server_token()
    if not token:
        raise RAGError(f"{_SERVER_DOWN_HELP}\n  (no server token at {TOKEN_FILE})")
    try:
        # Constructing the client makes an authenticated round trip, so a
        # server that is down or a token that is wrong both fail right here.
        return chromadb.HttpClient(host="127.0.0.1", port=port, settings=_chroma_settings(token))
    except ChromaAuthError as exc:
        raise ServerAuthError(
            f"The knowledge-base server on port {port} refused this process's "
            f"token. The token in {TOKEN_FILE} does not match the one the "
            "server started with. Restart `uv run kb serve`, then this program."
        ) from exc


# Set once by the entry points that are one-shot commands rather than
# long-lived services (the kb CLI). A flag rather than an argument
# threaded through every call site: get_store() is called from a dozen places
# per command, and one missed kwarg would mean a command that dies whenever
# the server is down — precisely the case the fallback exists for.
_allow_direct = False


def allow_direct_index_access() -> None:
    """
    Let this process open the index files itself if the server is not running.

    Only for commands that exit in seconds. A long-lived process must never
    call this: holding the index open across another process's write is the
    fault the server was introduced to remove.
    """
    global _allow_direct
    _allow_direct = True


def open_index_client():
    """
    Return (client, via_server): a raw Chroma client for the index.

    Through the server when it is up. Straight to the files only for a
    one-shot command (see allow_direct_index_access) and only when the
    server is down. A server that is up but refuses our token is an error,
    never a reason to open the files: the server is still writing to them.
    """
    import chromadb

    cfg = get_config()
    try:
        return _server_client(cfg.server_port), True
    except ServerAuthError:
        raise
    except Exception as exc:
        if not _allow_direct:
            raise RAGError(f"{_SERVER_DOWN_HELP}\n  ({exc})") from exc
    # The index holds the full text of your notes and papers, so it is owner-only.
    make_private_dir(cfg.rag_dir)
    return chromadb.PersistentClient(path=str(cfg.rag_dir), settings=_chroma_settings()), False


def _collection_tags() -> dict:
    """The tags every collection carries: its embedding model and layout version."""
    cfg = get_config()
    return {"embed_model": cfg.embed_model, "query_prefix": cfg.query_prefix, "index_schema": INDEX_SCHEMA}


def open_collection(client, name: str) -> Chroma:
    """A LangChain store over one named collection, tagged on creation (see _collection_tags)."""
    return Chroma(
        client=client,
        collection_name=name,
        embedding_function=_get_embeddings(),
        collection_metadata=_collection_tags(),
    )


def forget_store() -> None:
    """Drop the cached store, so the next get_store() resolves the collection afresh."""
    global _store
    _store = None


def get_store() -> Chroma:
    """
    Return the process-wide Chroma vector store singleton.

    One process owns the index — the server started by `uv run kb serve` —
    and everything else talks to it. That is what stops a long-lived reader
    holding a cached copy of the vector index while another process rewrites
    it underneath (see docs/DESIGN.md, "Who owns the index").
    """
    global _store
    if _store is None:
        client, _via_server = open_index_client()
        store = open_collection(client, COLLECTION_NAME)
        _check_index_compatible(store)
        _store = store
    return _store


def _check_index_compatible(store: Chroma) -> None:
    """
    Refuse an index this version cannot read correctly.

    Chroma records collection metadata only when the collection is first
    created, so a collection keeps the tags it was built with. Two of them
    matter:

    - index_schema: an index built by an older version can hold chunks this
      version no longer expects (private notes, chat history, digests).
    - embed_model: comparing query vectors from one model with stored vectors
      from another returns garbage rather than an error.

    Both are fixed by `kb rebuild`. An empty collection has nothing to get
    wrong, so it is re-tagged instead.
    """
    collection = store._collection
    recorded = collection.metadata or {}
    if collection.count() == 0:
        if {key: recorded.get(key) for key in _collection_tags()} != _collection_tags():
            collection.modify(metadata=_collection_tags())
        return
    if recorded.get("index_schema") != INDEX_SCHEMA:
        raise RAGError(
            "This index was built by an older version of jarvis, which stored "
            "things this version no longer reads. Run `uv run kb rebuild` to "
            "recreate it from your vault and papers folder. Nothing is lost: "
            "every entry comes from a file."
        )
    embed_model = get_config().embed_model
    if recorded.get("embed_model") != embed_model:
        raise RAGError(
            f"Embedding model mismatch: the knowledge base was built with "
            f"'{recorded.get('embed_model') or 'unknown'}' but config specifies '{embed_model}'. "
            f"Run 'uv run kb rebuild' to re-index your folders with the new model."
        )


def _splitter(prefix: str = "") -> RecursiveCharacterTextSplitter:
    """
    A splitter that measures chunks in the embedding model's own tokens.

    The model reads at most max_seq_length tokens and silently ignores the
    rest. Counting characters instead (as jarvis used to) let a dense chunk,
    such as a table or an equation, run past that limit, and its end was
    never embedded. prefix is the text that will be put in front of every
    chunk (title, record header, section breadcrumb). It counts toward the
    limit too, so the room left for the chunk itself shrinks by its length.
    """
    cfg = get_config()
    model = _get_embeddings()._client
    tokenizer = model.tokenizer
    limit = model.max_seq_length
    if cfg.chunk_tokens > limit:
        raise ConfigError(
            f"[rag] chunk_tokens is {cfg.chunk_tokens}, but the embedding model "
            f"{cfg.embed_model} reads at most {limit} tokens, so the end of every "
            f"long chunk would be ignored. Set chunk_tokens to {limit} or less."
        )
    # Room taken by the prefix and the model's own start and end markers.
    reserved = tokenizer.num_special_tokens_to_add()
    if prefix:
        reserved += len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    room = max(min(cfg.chunk_tokens, limit - reserved), 32)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=room,
        chunk_overlap=min(cfg.chunk_overlap_tokens, room // 2),
    )


# Headers we split markdown on, paired with the metadata key each level is stored under.
_MARKDOWN_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _plain_words(text: str) -> str:
    """
    Return text as lower-case words of letters and digits, separated by single spaces.

    Markup, accents, punctuation and line breaks are dropped, so two texts can
    be compared even when one is a heading in bold and the other plain text.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(character for character in text if not unicodedata.combining(character)).lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _heading_repeats_header(heading: str, embed_header: str) -> bool:
    """
    Say whether a heading repeats the embed header, such as a paper's title.

    pymupdf4llm usually marks a paper's title as its top heading. It can differ
    a little from the title jarvis holds, for example by a footnote mark, or
    hold only part of a long title. So the test is loose: a close overall
    match, or a heading of 12 characters or more that sits inside the header.
    """
    heading_words, header_words = _plain_words(heading), _plain_words(embed_header)
    if not heading_words or not header_words:
        return False
    if SequenceMatcher(None, heading_words, header_words).ratio() >= 0.75:
        return True
    return len(heading_words) >= 12 and heading_words in header_words


def _split_markdown(content: str, embed_header: str = "") -> list[tuple[str, str]]:
    """
    Split content into chunks that respect markdown section boundaries.

    First break the text on markdown headers, then split each section further
    with the recursive character splitter so long sections still obey the chunk
    size. Every chunk is paired with a breadcrumb of the headers above it, e.g.
    "CRISPR screens › Results", so a chunk carries the context of where it came
    from. Content with no headers passes through as a single section with an
    empty breadcrumb.

    embed_header is the line build_text_documents puts in front of every
    chunk. Together with the breadcrumb, it is subtracted from each section's
    token budget (see _splitter). A top heading that repeats it is left out
    of the breadcrumb: pymupdf4llm marks a paper's title as its top heading,
    and the title would otherwise be embedded twice in every chunk.

    Returns a list of (chunk_text, breadcrumb) pairs.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MARKDOWN_HEADERS,
        strip_headers=False,
    )
    sections = header_splitter.split_text(content)

    chunks: list[tuple[str, str]] = []
    for section in sections:
        # Build a "H1 › H2 › H3" breadcrumb from whichever header levels are present.
        levels = [section.metadata[key] for _, key in _MARKDOWN_HEADERS if key in section.metadata]
        # Leave out a top heading that only repeats the header.
        if embed_header and levels and _heading_repeats_header(levels[0], embed_header):
            levels = levels[1:]
        breadcrumb = " › ".join(levels)
        # The same lines build_text_documents prepends to each chunk.
        prefix = "\n".join(line for line in (embed_header, breadcrumb) if line)
        for chunk_text in _splitter(prefix).split_text(section.page_content):
            chunks.append((chunk_text, breadcrumb))
    return chunks


# ── Core write operations ─────────────────────────────────────────────────────
#
# Each add_* function below splits into two halves: a build_* function that
# turns its input into Documents without touching the database, and one shared
# commit_documents() that performs the only write. Keeping the halves separate
# is what lets a caller assemble a whole document — body and annotations — and
# commit it in a single atomic write. An ingest that fails part-way then leaves
# nothing behind at all, instead of a half-indexed document. See
# index_paper_file in jarvis/kb/mirror.py for the staged caller.


def commit_documents(
    documents: list[Document],
    store: Chroma | None = None,
    replace_source: str = "",
) -> list[str]:
    """
    Write staged documents to the knowledge base. Returns the new chunk IDs.

    All of it happens inside one write lock: when replace_source is set, the
    old entry's chunks are deleted and the new ones added together, so a
    re-ingest is never observable as "old entry gone, new entry not yet here".
    """
    s = store or get_store()
    try:
        with _kb_write_lock():
            if replace_source:
                existing = s._collection.get(where={"source": {"$eq": replace_source}})
                if existing["ids"]:
                    s.delete(existing["ids"])
            if not documents:
                return []
            # Chroma refuses a single write of more than 5,461 records, which
            # one very long document can reach. Batches stay under it.
            ids: list[str] = []
            for start in range(0, len(documents), _PAGE_SIZE):
                ids += s.add_documents(documents[start:start + _PAGE_SIZE])
            return ids
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to add documents: {exc}") from exc


def build_text_documents(
    content: str,
    doc_type: str,
    source: str,
    extra_metadata: dict | None = None,
    embed_header: str = "",
) -> list[Document]:
    """
    Chunk content into Documents ready for commit_documents(). Touches nothing.

    embed_header, when set, is put in front of the EMBEDDED text of every
    chunk, so any chunk of a long document says which document it is from.
    Papers pass their title. Notes with frontmatter pass their record summary
    (see frontmatter.record_header). Metadata is untouched by this; only what
    gets embedded changes.

    A chunk whose own text already holds the whole header, such as a paper's
    first chunk under its title, does not get it a second time. In the
    chunking benchmark, repeating the title cost retrieval quality (see
    docs/blog/posts/chunking-pdfs.md).
    """
    chunks = _split_markdown(content, embed_header)
    if not chunks:
        return []
    # Caller-supplied metadata first; the fields every filter and delete path
    # keys on go last, so nothing passed in can overwrite them.
    base_metadata = {
        **(extra_metadata or {}),
        "date_added": datetime.now(timezone.utc).isoformat(),
        "doc_type": doc_type,
        "source": source,
    }
    # Each chunk gets its own metadata dict (never a shared reference) carrying
    # its position and section breadcrumb. When a chunk sits under a heading, we
    # also prepend the breadcrumb to the embedded text so a search for the note
    # topic plus the section topic can match the chunk.
    header_words = _plain_words(embed_header)
    documents = []
    for index, (chunk_text, breadcrumb) in enumerate(chunks):
        metadata = {**base_metadata, "chunk_index": index, "section": breadcrumb}
        body = f"{breadcrumb}\n{chunk_text}" if breadcrumb else chunk_text
        # The header goes in front unless the chunk already says it.
        holds_header = bool(header_words) and header_words in _plain_words(chunk_text)
        page_content = f"{embed_header}\n{body}" if embed_header and not holds_header else body
        documents.append(Document(page_content=page_content, metadata=metadata))
    return documents


def build_annotation_documents(
    pdf_path: Path,
    source: str,
    title: str = "",
    file_path: str = "",
) -> list[Document]:
    """
    Extract highlights/typed comments from a PDF as Documents, one per
    annotation, ready for commit_documents(). Returns [] when the PDF has none.

    The embedded text is prefixed "[HIGHLIGHT p.N]" or "[USER NOTE p.N]" so
    retrieval (and the model reading the results) can tell user-marked
    passages apart from ordinary body prose. Metadata mirrors the parent
    PDF's body chunks (same source/file_path/doc_type) so deletes and
    re-ingests sweep annotations together with the body.
    """
    from .annotations import extract_annotations

    extracted = extract_annotations(pdf_path)
    if not extracted:
        return []

    documents = []
    for index, ann in enumerate(extracted):
        if ann["kind"] == "highlight":
            page_content = f"[HIGHLIGHT p.{ann['page']}] {ann['text']}".strip()
            if ann["note_text"]:
                page_content += f"\nUser note: {ann['note_text']}"
        else:
            page_content = f"[USER NOTE p.{ann['page']}] {ann['note_text']}"
        metadata = {
            "date_added": datetime.now(timezone.utc).isoformat(),
            "doc_type": "paper",
            "source": source,
            "title": title,
            "annotation_kind": ann["kind"],
            "page": ann["page"],
            "note_text": ann["note_text"],
            "chunk_index": index,
            "section": "",
        }
        if file_path:
            metadata["file_path"] = file_path
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def delete_by_metadata(
    key: str,
    value: str,
    store: Chroma | None = None,
) -> int:
    """Delete all chunks matching a metadata key=value pair. Returns count deleted."""
    s = store or get_store()
    try:
        with _kb_write_lock():
            result = s._collection.get(where={key: {"$eq": value}})
            ids = result["ids"]
            if ids:
                s.delete(ids)
            return len(ids)
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Delete failed: {exc}") from exc


# ── Search ────────────────────────────────────────────────────────────────────


def _reciprocal_rank_fusion(dense_ids: list[str], sparse_ids: list[str], c: int = 60) -> list[str]:
    """
    Fuse two chunk-id rankings: each id's score is the sum of 1/(c + rank)
    across whichever ranking(s) it appears in (rank is 1-based; absence from
    a ranking contributes 0 for that ranking). c=60 is the standard RRF
    damping constant — it keeps a low rank in one list from dominating.
    Returns ids sorted by fused score, descending.
    """
    scores: dict[str, float] = {}
    for ranking in (dense_ids, sparse_ids):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)


def _hybrid_search(query: str, fetch_k: int, filter_dict: dict | None, s: Chroma) -> list[Document]:
    """
    Combine dense (embedding) and sparse (BM25) retrieval over the SAME
    filtered candidate pool, fused by reciprocal rank fusion.

    Filters hold by construction: the where filter is applied when fetching
    the pool, and the dense query below uses the identical filter — so no id
    outside the filtered pool can ever be scored or returned.
    """
    get_kwargs: dict = {"include": ["documents", "metadatas"]}
    if filter_dict:
        get_kwargs["where"] = filter_dict
    pool = get_all(s._collection, **get_kwargs)
    pool_ids = pool["ids"]
    if not pool_ids:
        return []
    pool_lookup = {
        doc_id: Document(page_content=text, metadata=meta)
        for doc_id, text, meta in zip(pool_ids, pool["documents"], pool["metadatas"])
    }

    # Sparse ranking: BM25 rebuilt fresh per query over the SAME filtered
    # pool — cheap at personal-KB scale (tens of ms for thousands of chunks).
    tokenized_pool = [doc.lower().split() for doc in pool["documents"]]
    bm25 = BM25Okapi(tokenized_pool)
    scores = bm25.get_scores(query.lower().split())
    order = sorted(range(len(pool_ids)), key=lambda i: scores[i], reverse=True)
    sparse_ids = [pool_ids[i] for i in order[:fetch_k]]

    # Dense ranking: vector query through the identical where filter, so its
    # results are guaranteed to be a subset of the same filtered pool.
    query_vector = s._embedding_function.embed_query(query)
    query_kwargs: dict = {"query_embeddings": [query_vector], "n_results": fetch_k, "include": []}
    if filter_dict:
        query_kwargs["where"] = filter_dict
    dense_ids = s._collection.query(**query_kwargs)["ids"][0]

    fused_ids = _reciprocal_rank_fusion(dense_ids, sparse_ids)[:fetch_k]
    return [pool_lookup[doc_id] for doc_id in fused_ids if doc_id in pool_lookup]


def search(
    query: str,
    n_results: int = 5,
    doc_type: str | list[str] | None = None,
    annotation_kind: str | None = None,
    store: Chroma | None = None,
    rerank: bool = True,
    category: str | None = None,
    status: str | None = None,
    entity: str | None = None,
    fields: dict | None = None,
    tags: list[str] | None = None,
) -> list[Document]:
    """
    Semantic search with optional metadata filters. doc_type accepts a single
    type or a list of types (e.g. ["paper", "note"], matched with $in).

    Record filters — category/status/entity, plus `fields` for any custom
    frontmatter key (e.g. {"x_venue": "NeurIPS"}) — fold into one `where`
    clause joined with $and, so each one can only narrow the result.

    `tags` is the one exception: ChromaDB has no substring or list-contains
    operator, so tag filtering happens on the returned metadata AFTER
    re-ranking. That means a tag filter can only shrink the result set it is
    handed — ask for a larger n_results when filtering by tag.

    When cfg.hybrid is set (it is off by default), candidates come from _hybrid_search
    (dense + BM25 fused by reciprocal rank fusion) instead of plain
    similarity_search — this is what lets a query for an author's name or an
    acronym match a chunk that the embedding model alone would miss.

    When a reranker is configured and rerank=True, this fetches a wider pool of
    candidates (rerank_top_n) with the embedding model, then re-orders them with
    a cross-encoder and returns the top n_results. The cross-encoder scores each
    (query, chunk) pair jointly, which is far more accurate than the bi-encoder's
    independent embeddings — the right chunk is much more likely to land in the
    top few. Filters are applied by ChromaDB before re-ranking, so re-ranking
    never brings back a chunk the filters excluded.
    """
    s = store or get_store()
    conditions = []
    if doc_type:
        # A list of types becomes an $in filter; both the hybrid and the plain
        # branch below receive the same filter_dict, so the widening applies
        # to whichever retrieval path runs.
        if isinstance(doc_type, str):
            conditions.append({"doc_type": {"$eq": doc_type}})
        else:
            conditions.append({"doc_type": {"$in": list(doc_type)}})
    if annotation_kind:
        conditions.append({"annotation_kind": {"$eq": annotation_kind}})
    for field, value in (
        ("category", category), ("status", status), ("entity", entity),
        *(fields or {}).items(),
    ):
        if value:
            conditions.append({field: {"$eq": value}})

    filter_dict = None
    if len(conditions) == 1:
        filter_dict = conditions[0]
    elif len(conditions) > 1:
        filter_dict = {"$and": conditions}

    cfg = get_config()
    reranker = _get_reranker() if rerank else None
    fetch_k = max(n_results, cfg.rerank_top_n) if reranker else n_results

    try:
        if cfg.hybrid:
            candidates = _hybrid_search(query, fetch_k, filter_dict, s)
        else:
            candidates = s.similarity_search(query, k=fetch_k, filter=filter_dict)
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Search failed: {exc}") from exc

    if reranker is not None and len(candidates) > n_results:
        scores = reranker.predict([(query, doc.page_content) for doc in candidates])
        candidates = [
            doc for _, doc in
            sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        ]

    if tags:
        from .frontmatter import has_tag

        candidates = [
            doc for doc in candidates
            if all(has_tag(doc.metadata.get("tags", ""), tag) for tag in tags)
        ]

    return candidates[:n_results]


def custom_key_notes(store: Chroma | None = None) -> dict[str, list[str]]:
    """
    Return, for each custom frontmatter key, the notes that use it, by vault-relative path.

    Custom keys are the ones frontmatter.py does not know, stored with an x_
    prefix (venue: NeurIPS becomes x_venue). `kb doctor` lists a key that only
    one note uses, because that is what a typo looks like: "stauts: rejected"
    becomes x_stauts, and the note never matches a status filter.
    """
    s = store or get_store()
    notes_by_key: dict[str, set[str]] = {}
    try:
        result = get_all(s._collection, include=["metadatas"])
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to read metadata: {exc}") from exc
    for meta in result["metadatas"] or []:
        if meta.get("doc_type") != "note":
            continue
        for key in meta:
            if key.startswith("x_"):
                notes_by_key.setdefault(key, set()).add(meta.get("file_path", "?"))
    return {key: sorted(paths) for key, paths in notes_by_key.items()}


def metadata_value_counts(key: str, store: Chroma | None = None) -> dict[str, int]:
    """Distinct values of one metadata key with their chunk counts."""
    s = store or get_store()
    counts: dict[str, int] = {}
    try:
        result = get_all(s._collection, include=["metadatas"])
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to read metadata: {exc}") from exc
    for meta in result["metadatas"] or []:
        if key in meta:
            value = str(meta[key])
            counts[value] = counts.get(value, 0) + 1
    return counts


# ── Stats ─────────────────────────────────────────────────────────────────────


def count(store: Chroma | None = None) -> int:
    """Total number of chunks in the knowledge base."""
    s = store or get_store()
    try:
        return s._collection.count()
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Could not count chunks: {exc}") from exc


def count_unique_documents(
    doc_type: str,
    id_key: str,
    store: Chroma | None = None,
) -> int:
    """Count unique documents of a given type, de-duplicated by id_key metadata."""
    s = store or get_store()
    try:
        result = get_all(
            s._collection, where={"doc_type": {"$eq": doc_type}}, include=["metadatas"],
        )
    except Exception as exc:
        # Raise rather than return 0: "your knowledge base is empty" would be
        # alarming and wrong when the real answer is "it could not be read".
        raise _diagnose_kb_error(exc, f"Could not count {doc_type} documents: {exc}") from exc
    return len({m.get(id_key) for m in result["metadatas"] if m.get(id_key)})


def update_file_path(source: str, new_path: str, store: Chroma | None = None) -> int:
    """
    Point every chunk of one paper at its new file: file_path and the
    file:/// source both change. Returns the number of chunks updated.

    new_path must be absolute and is stored exactly as given. It is not
    resolved: papers are keyed on where they sit in papers_dir, so resolving
    a symlink would record a path outside the folder and the next sync would
    treat the paper as missing.
    """
    s = store or get_store()
    try:
        result = s._collection.get(where={"source": {"$eq": source}}, include=["metadatas"])
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to look up source: {exc}") from exc

    ids = result["ids"]
    if not ids:
        return 0

    new_source = Path(new_path).as_uri() if source.startswith("file:///") else source
    updated_metadatas = [
        {**meta, "file_path": new_path, "source": new_source} for meta in result["metadatas"]
    ]
    try:
        with _kb_write_lock():
            s._collection.update(ids=ids, metadatas=updated_metadatas)
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to update metadata: {exc}") from exc

    return len(ids)


def get_document_chunks(source: str, store: Chroma | None = None) -> list[Document]:
    """
    Fetch every chunk belonging to one document, in reading order.

    Body chunks come first (sorted by chunk_index), followed by annotation
    chunks (identified by the presence of annotation_kind metadata, also
    sorted by chunk_index) — this lets a caller page through the source text
    before hitting the highlights. Returns [] for an unknown source rather
    than raising, mirroring update_file_path.
    """
    s = store or get_store()
    try:
        result = s._collection.get(
            where={"source": {"$eq": source}}, include=["documents", "metadatas"]
        )
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to look up source: {exc}") from exc

    chunks = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(result["documents"], result["metadatas"])
    ]
    body_chunks = sorted(
        (doc for doc in chunks if "annotation_kind" not in doc.metadata),
        key=lambda doc: doc.metadata.get("chunk_index", 0),
    )
    annotation_chunks = sorted(
        (doc for doc in chunks if "annotation_kind" in doc.metadata),
        key=lambda doc: doc.metadata.get("chunk_index", 0),
    )
    return body_chunks + annotation_chunks


def update_metadata_fields(
    file_path: str,
    fields: dict,
    store: Chroma | None = None,
) -> int:
    """
    Set metadata fields on every chunk of one file, without touching content
    or re-embedding. Returns the number of chunks updated.

    This is the cheap half of refresh_vault: when only jarvis's interpretation
    of a file has moved on — not the file itself — there is nothing to
    re-embed, and rewriting the vectors would be pure cost plus a window where
    the note is missing from the index.
    """
    s = store or get_store()
    try:
        result = s._collection.get(
            where={"file_path": {"$eq": file_path}}, include=["metadatas"]
        )
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to look up file_path: {exc}") from exc

    ids = result["ids"]
    if not ids:
        return 0

    updated_metadatas = [{**m, **fields} for m in result["metadatas"]]
    try:
        with _kb_write_lock():
            s._collection.update(ids=ids, metadatas=updated_metadatas)
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"Failed to update metadata: {exc}") from exc

    return len(ids)


def list_documents(
    limit: int = 10_000,
    doc_type: str | list[str] = "paper",
    category: str | None = None,
    status: str | None = None,
    entity: str | None = None,
    store: Chroma | None = None,
) -> list[dict]:
    """
    De-duplicated list of indexed documents as metadata dicts, most recently
    added first, with a chunk_count per document.

    Papers are keyed by `source`; notes share `source="local"` and are keyed by
    `file_path` instead, so listing notes returns one entry per file rather
    than one entry for the entire vault.

    The default limit returns every document in a single-user KB in one call;
    callers wanting a short preview pass their own smaller limit.
    """
    s = store or get_store()
    conditions: list[dict] = []
    if isinstance(doc_type, str):
        conditions.append({"doc_type": {"$eq": doc_type}})
    else:
        conditions.append({"doc_type": {"$in": list(doc_type)}})
    for field, value in (
        ("category", category), ("status", status), ("entity", entity),
    ):
        if value:
            conditions.append({field: {"$eq": value}})
    where = conditions[0] if len(conditions) == 1 else {"$and": conditions}

    try:
        result = get_all(s._collection, where=where, include=["metadatas"])
    except Exception as exc:
        raise _diagnose_kb_error(exc, f"List failed: {exc}") from exc

    chunk_counts: dict[str, int] = {}
    first_meta: dict[str, dict] = {}
    for meta in result["metadatas"]:
        key = meta.get("file_path") if meta.get("doc_type") == "note" else meta.get("source")
        if not key:
            continue
        chunk_counts[key] = chunk_counts.get(key, 0) + 1
        if key not in first_meta:
            first_meta[key] = meta

    documents = [{**meta, "chunk_count": chunk_counts[key]} for key, meta in first_meta.items()]
    documents.sort(key=lambda d: d.get("date_added", ""), reverse=True)
    return documents[:limit]
