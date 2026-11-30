# Design document

## Purpose

jarvis makes an Obsidian vault and a folder of research papers searchable by
any MCP client, such as Claude Desktop, Claude Code or Google Antigravity.
It is a read-only knowledge server:

1. It mirrors two folders the user manages, the vault and `papers_dir`, into
   a local search index.
2. It exposes that index over MCP as read-only tools.
3. The client is the assistant. It holds the conversation, runs the model and
   schedules tasks. jarvis makes no LLM calls and holds no API keys.

Three rules shape everything below:

- **Files are the source of truth.** Every index entry comes from a file. Add
  a file to add a document, delete it to remove one. The index can always be
  rebuilt from disk.
- **jarvis only reads your folders.** It writes nothing outside `~/.jarvis/`
  and deletes no file anywhere. `tests/test_security.py` enforces this.
- **jarvis reads nothing outside those two folders.** Every MCP client sends
  what it reads to a cloud model. So everything inside the folders is treated
  as shareable, and nothing outside them is touched. Private notes belong in
  a separate folder outside the vault.

---

## Architecture

```
  vault/ ──────────────────┐                              ┌─ Claude Desktop
                           ├─► kb serve ──► Chroma index ◄─┤  jarvis-mcp (stdio)
  papers_dir/ (PDFs) ──────┘   (127.0.0.1)                 └─ Antigravity / any client
                               mirror sync
                               every sync_minutes
```

- `kb serve` is the one long-running process. It runs the Chroma server as a
  child and syncs both folders into it on a timer.
- `kb rebuild` and `kb doctor` are one-shot commands. They use the server
  when it is up and open the index files directly when it is down.
- `jarvis-mcp` (`jarvis.mcp.server:main`) is started and stopped by the MCP
  client over stdio. It only ever reaches the index through the server.

---

## Repository layout

```
├── jarvis/
│   ├── __init__.py          # switches off third-party telemetry before any import
│   ├── core/
│   │   ├── config.py        # ~/.jarvis/config.toml → Config; notes on unknown keys
│   │   ├── errors.py        # domain exceptions
│   │   ├── files.py         # owner-only folders, and the "is it really inside?" check
│   │   └── logs.py          # ~/.jarvis/logs/jarvis.log for every library module
│   ├── kb/
│   │   ├── mirror.py        # the two folders → the index (sync, move detection, rebuild)
│   │   ├── store.py         # chunk storage and retrieval (LangChain + ChromaDB)
│   │   ├── metadata.py      # paper title/authors/DOI/arXiv ID without an LLM
│   │   ├── convert.py       # PDF → Markdown (pymupdf4llm), reference-list removal
│   │   ├── annotations.py   # PDF highlights and typed notes (PyMuPDF)
│   │   ├── frontmatter.py   # note YAML frontmatter → flat record metadata
│   │   ├── serve.py         # `kb serve`, and the last-sync summary `kb doctor` shows
│   │   └── cli.py           # the `kb` command
│   └── mcp/
│       └── server.py        # `jarvis-mcp`: the read-only MCP tools
├── tests/                   # see docs/TESTING.md
└── docs/
    ├── DESIGN.md            # this file
    ├── TESTING.md
    ├── CHANGELOG.md
    ├── blog/posts/          # benchmark write-ups, with the code to rerun them
    └── examples/
        └── paper-digest-task.md    # a weekly digest prompt that uses has_paper
```

The docs site is built with MkDocs Material. Any `.md` file under
`docs/blog/posts/`, including in its subfolders, is treated as a blog post.

---

## Runtime file locations

Everything jarvis writes is under `~/.jarvis/`:

| Path | Contents |
|---|---|
| `~/.jarvis/config.toml` | User configuration. jarvis reads it and never rewrites it |
| `~/.jarvis/rag/` | The Chroma index (`rag_dir`), plus `.write.lock` for direct access |
| `~/.jarvis/state/serve_status.json` | `kb serve`'s pid, start time and last sync outcome, read by `kb doctor` |
| `~/.jarvis/state/server_token` | The secret every request to the index server must carry. Created once by `kb serve`, mode 0600 |
| `~/.jarvis/logs/serve.log` | `kb serve` log (also echoed to stderr) |
| `~/.jarvis/logs/chroma.log` | Output of the Chroma server child |
| `~/.jarvis/logs/jarvis.log` | Library warnings: the store, the mirror, metadata lookups, the MCP server |

`rag/`, `logs/` and `state/` are mode 0700, because the index holds the full
text of notes and papers and the logs name them. The permissions are
re-applied every time jarvis starts. Folders left by older versions
(`sessions/`, `drafts/`, `prompts/`) are neither read nor deleted.

---

## Configuration

Resolution order, later wins: defaults, then `~/.jarvis/config.toml`, then
environment variables.

The minimum config is the two folders:

```toml
[kb]
vault_path = "~/Documents/obsidian"
papers_dir = "~/Documents/papers"
```

jarvis runs with no file at all, but then the vault is `~/vault` and no
papers are indexed. `kb serve` and the client's launch of `jarvis-mcp` must
see the same values, which is why a file works better than environment
variables.

| Key | Default | Env var | Description |
|---|---|---|---|
| `[kb] vault_path` | `~/vault` | `VAULT_PATH` | Obsidian vault root |
| `[kb] papers_dir` | unset | `PAPERS_DIR` | Folder of PDFs, searched recursively. Unset means no papers |
| `[kb] sync_minutes` | `30` | — | Minutes between `kb serve` sync passes (at least 1) |
| `[rag] rag_dir` | `~/.jarvis/rag` | — | Index location |
| `[rag] embed_model` | `ibm-granite/granite-embedding-small-english-r2` | — | Embedding model. Changing it needs `kb rebuild`. See "Choosing the models" |
| `[rag] query_prefix` | `""` | — | Instruction put in front of queries only, for models trained with one (BGE: `"Represent this sentence for searching relevant passages: "`) |
| `[rag] chunk_tokens` / `chunk_overlap_tokens` | `256` / `32` | — | Chunk length and overlap, in the embedding model's tokens. A value above the model's limit is an error |
| `[rag] rerank_model` | `""` (off) | — | Cross-encoder re-ranker. See "Choosing the models" |
| `[rag] rerank_top_n` | `25` | — | Candidates fetched before re-ranking |
| `[rag] hybrid` | `false` | — | `true` adds BM25 keyword search. Must be a TOML boolean: a quoted `"false"` is an error |
| `[rag] server_port` | `8321` | — | Chroma server port, always on 127.0.0.1 |

**Unknown settings are named.** Any section or key jarvis does not read, such
as a typo or a setting from an older version, gets one line on stderr saying
it is ignored. It goes to stderr because stdout is the MCP channel inside
`jarvis-mcp`.

**`private_vault_dirs` stops jarvis.** Older versions kept named vault folders
out of the index. This one indexes the whole vault. So a config that still
sets `private_vault_dirs` (under `[kb]` or the old `[chat]`) raises
`ConfigError` at start-up, telling the user to move those notes outside the
vault and delete the setting. A warning would scroll past while the notes
went to the cloud.

---

## The mirror: `jarvis/kb/mirror.py`

The index mirrors two folders, and nothing else can add to it.

| Source | `doc_type` | `source` | `file_path` |
|---|---|---|---|
| `.md` files in the vault, outside dot-folders | `note` | `"local"` | vault-relative path |
| `.pdf` files under `papers_dir`, recursively | `paper` | `file://` URI | absolute path |

### Vault notes: `refresh_vault`

It builds a map of `file_path → (content_hash, meta_schema)` for the indexed
notes, scans the vault, and reconciles the two:

- a new file is indexed;
- a changed hash means delete and re-index;
- an older `meta_schema` is handled as described under "Records";
- a file that is gone is deleted from the index.

Dot-folders such as `.obsidian/` and `.trash/` are skipped. Otherwise
`.trash/` would keep deleted notes searchable.

### Papers: `refresh_papers`

Every indexed paper takes part. A paper whose file is no longer under
`papers_dir` (because the setting changed) counts as deleted, unless the same
bytes turn up inside the folder, which makes it a move. For each PDF on disk:

1. **Indexed at this path, same modification time:** skip without hashing.
   This keeps a pass over hundreds of PDFs cheap.
2. **Indexed, modification time changed:** wait until the file is stable,
   then hash it. Same hash: refresh `modified_at` only. Different hash:
   re-index. New highlights saved into a PDF land here.
3. **Not indexed at this path:** hash it. If the hash matches an entry whose
   file has vanished, it is a move, and `update_file_path` re-points `source`
   and `file_path` on every chunk without re-embedding. Otherwise it is new
   and gets indexed.

Entries whose file vanished and matched no new path are deleted.

`index_paper_file` builds the annotation chunks and the body chunks (without
the reference list), stamps every chunk with title, authors, DOI,
`arxiv_id`, `file_path`, `content_hash` and `modified_at`, and commits them
in one write with `replace_source`.

### Safety rules

- **A missing folder deletes nothing.** If the vault or `papers_dir` is not a
  directory (an unmounted drive, a moved folder), that pass is skipped with a
  warning, deletions included.
- **iCloud eviction is not deletion.** An evicted file appears only as a
  `.name.pdf.icloud` placeholder, and its entry is kept.
- **Half-written files wait.** `wait_for_stable` polls size and modification
  time. A PDF still being written by a sync client is left for the next pass.
- **One bad PDF doesn't stop a pass.** Indexing failures are logged per file.
- **Nothing outside the folders is read.** `resolves_inside()`
  (`jarvis/core/files.py`) follows symlinks and `..` and checks that the
  result is inside the folder. A note or PDF that is really a link to
  somewhere else is skipped, with a warning naming where it points. Symlinked
  folders are not followed at all (`rglob` does not follow them on Python
  3.12).
- **Paths are not resolved for keys.** A paper is keyed on the path where it
  sits under `papers_dir` (`absolute()`, not `resolve()`). Otherwise a PDF
  reached through a symlink inside the folder would look like it lives
  elsewhere and be re-indexed every pass. `update_file_path` stores a moved
  paper's new path as given, for the same reason.

### Rebuild: `rebuild_index`

It opens the raw client with `open_index_client` (the server when it is up,
the files directly only for a one-shot command). It builds a fresh
`knowledge_base_rebuild` collection by running `sync_all` against it, then
deletes the live collection and renames the new one into place.

- An interrupted rebuild leaves the old index as it was.
- It never reads the old collection. That is why it also fixes an index too
  damaged to open, and why anything not backed by a file is gone afterwards.
- The swap gives the collection a new id, so processes already connected
  need a restart. `kb serve`'s sync reconnects by itself after one failed
  pass.

A rebuild is also the only upgrade path from an older index, because
`get_store()` refuses one with an older `index_schema` tag (see "Knowledge
base storage").

---

## Paper metadata: `jarvis/kb/metadata.py`

`resolve_pdf_metadata(pdf_path)` takes the first answer for each field from:

1. **Identifiers.** The DOI is found by the regex `10\.\d{4,9}/\S+` over the
   first two pages. The arXiv ID comes from an arXiv DOI
   (`10.48550/arXiv.<id>`), otherwise from the first page, where arXiv's
   margin stamp (`arXiv:2411.01234v2 [cs.LG] …`) beats any other `arXiv:`
   mention, which may be a citation. Old-style IDs (`hep-th/9901001`) are
   recognised too. The version is dropped, so every version counts as the
   same paper.
2. **Crossref.** `GET api.crossref.org/works/<doi>` gives the canonical title
   and `"Given Family, …"` authors. Only the DOI is sent, with a generic
   User-Agent. Crossref's "polite pool" asks for a contact email, and jarvis
   never sends one. The timeout is 10 seconds.
3. **arXiv.** Used only when there is an arXiv ID and Crossref gave no title,
   so a published paper keeps its journal title. The `arxiv` package asks for
   that one ID and sends nothing else. This step exists because arXiv PDFs
   usually print no DOI and often have an empty embedded title.
4. **Embedded PDF metadata.** `title` and `author`, skipping placeholders
   such as "untitled".
5. **Filename.** The title of last resort.

Every step is best-effort and logged on failure, and a paper is always
indexed. There is no correction command: Crossref is usually right, and the
files are the source of truth.

---

## Privacy model

There is one rule: **jarvis reads nothing outside `vault_path` and
`papers_dir`.** Everything inside them is treated as shareable with the MCP
client's cloud model. There are no private folders inside the vault. Private
notes go in a separate folder, for example a second Obsidian vault. Every
MCP client is treated as a cloud model, including a local one.

- `resolves_inside(path, root)` (`jarvis/core/files.py`) is the single check.
  It follows symlinks and `..`, then tests whether the real path is inside
  the folder. It runs wherever a file is read: `refresh_vault` and
  `refresh_papers` for every file, `read_note` for the path it is given, and
  `reveal_in_finder` again just before calling `open`.
- `read_note` also refuses dot-folders, which hold app settings and
  Obsidian's bin of deleted notes. Its refusal carries no content.
- `reveal_in_finder` only accepts the `file_path` of an indexed document, so
  it can't be pointed at a system file.

**Why there are no private folders in the vault.** They used to be checked by
comparing folder names. That broke on macOS: APFS is case-insensitive and
`Path.resolve()` keeps the case it is given, so `read_note("PRIVATE/x.md")`
reached a note in `private/`. A note outside the folders jarvis reads can't
be reached by any spelling.

**Prompt injection.** Text from documents is untrusted input to the model.
Every tool result that contains document text, titles or frontmatter values
is wrapped between `BEGIN/END RETRIEVED DATA` markers, and the server
instructions tell the model to treat it as data. Any marker already inside
the text is defused first, so a document cannot close the fence early. That
is a mitigation. The real protection is that no tool can change anything.

**The index server needs a token.** The Chroma server listens on 127.0.0.1.
Any program on the machine can reach that, and so can a web page through DNS
rebinding. So the server refuses any request without the token in
`~/.jarvis/state/server_token`. Without it, a local program could read every
note or plant text in the index for the assistant to read.

---

## Knowledge base storage: `jarvis/kb/store.py`

There is one LangChain + ChromaDB collection (`knowledge_base`) with a flat
metadata schema, documented at the top of `store.py`. `get_store()` returns
the process-wide store.

**Staged writes.** The `build_*` functions only create `Document`s.
`commit_documents()` is the only write: an optional delete of the document's
previous version plus the add, under one lock. So a failure part-way leaves
the index as it was. There is never a body without its highlights, and never
an old entry deleted for a replacement that didn't arrive.

**Whole-collection reads go through `get_all()`.** It reads 5,000 records at
a time. A single fetch with metadata fails once an index passes about 32,700
chunks (roughly 1,000 papers), because SQLite refuses a query with more than
32,766 parameters. Fetches scoped to one document are fine.

**The compatibility check.** Every collection is tagged on creation with its
`embed_model` and `index_schema` (`INDEX_SCHEMA`, currently 4). `get_store()`
refuses a non-empty collection whose tags differ from the current ones and
names `kb rebuild` as the fix. An empty collection is re-tagged instead. The
model tag stops vectors from two different embedding models being compared.
Bump `INDEX_SCHEMA` whenever stored chunks change in a way old ones can't
follow. Version 4 means: no `visibility` field; no private, chat or digest
chunks; no reference-list chunks from papers; and no chunk that repeats its
header.

### Who owns the index

One process does: the Chroma server that `uv run kb serve` runs as a child.
`jarvis-mcp` and `kb serve`'s own sync connect to it over loopback. When it is
down they fail with the command to run.

One-shot `kb` commands call `allow_direct_index_access()` in `main()`. That
lets them open the index files themselves when the server is down. It is
safe because they exit within seconds. It also keeps `kb doctor` usable when
the server is the thing that is broken. `kb serve` itself never calls it.

**Why a server.** Before, every process opened its own `PersistentClient`.
Each process cached the vector index and never re-checked it. After the sync
rewrote a changed note, a long-lived reader still held the deleted ids, and
its next filtered query failed with `"Error finding id"`. Worse, a reader
that didn't touch a deleted id silently searched an out-of-date index until
it restarted. With one server, no reader holds its own copy.

**The server and its token.** The child is Chroma's Python server
(`uvicorn chromadb.app:app`), told through environment variables to persist
to `rag_dir` and require a token (`TokenAuthenticationServerProvider`). It is
not `chroma run`, Chroma's Rust server, because that cannot require
authentication. Chroma 1.x treats the Python server's dependencies
(`fastapi`, `opentelemetry-instrumentation-fastapi`) as development extras,
so jarvis lists them itself. `tests/test_serve.py` starts the real server, so
an upgrade that breaks it fails the suite.

- `kb serve` creates the token file once (`secrets.token_urlsafe(32)`,
  created 0600 in one step with `O_EXCL`) and reuses it, so a running MCP
  client keeps working across restarts. The token never appears in a command
  line or environment value.
- Clients read the same file and make an authenticated round trip when they
  connect. A wrong token fails at once with `ServerAuthError`, saying to
  restart `kb serve`.
- A refused token never leads to opening the files directly, because the
  server is still running and writing to them. Only "not running" (including
  "no token file yet") allows the direct path.

**Write lock.** The server handles one write at a time. So the advisory
`flock` on `<rag_dir>/.write.lock` (`_kb_write_lock`) only matters on the
direct path, where two one-shot `kb` commands could write to the same SQLite
file while the server is down.

## Retrieval pipeline: `jarvis/kb/store.py`

Everything runs locally, and no data leaves the machine. By default only the
dense search runs. Keyword search and re-ranking are options. They are off by
default because they did not pay for themselves in the benchmark (see
"Choosing the models").

```
INDEXING (§1)
  a vault note, or a PDF from papers_dir
        │
        ├─ chunk (in model tokens) ─► chroma.sqlite3   text + metadata
        │                                              (the data)
        └─ embed_model (Granite) ───► HNSW *.bin       the vectors
                                                       (derived, rebuildable)

RETRIEVAL (§2-3)
  query
    │
    ├─ embed_model embeds it ─► HNSW nearest neighbours ─► ranking A  semantic
    │
    └─ [hybrid = true only] BM25, built in memory over
       the same filtered pool ─────────────────────────► ranking B  keyword
                                       │
                 reciprocal rank fusion of A and B (when hybrid)
                                       │
                 [rerank_model set only] rerank_top_n candidates (25),
                 re-scored by the cross-encoder reading (query, chunk TEXT)
                                       │
                                 top n_results
```

BM25 is retrieval, not re-ranking: it is the keyword half of stage 2. The
cross-encoder never touches the vectors. It reads the candidates' text.

**1. Chunking, at index time.** `build_text_documents` splits content on
Markdown headers, then by size: 256 tokens with 32 overlap, counted in the
embedding model's own tokens. The model silently ignores anything past
`max_seq_length` tokens, and with character counts a dense chunk such as a
converted table ran past it. Each chunk's budget also leaves room for the
header and breadcrumb put in front of it, so the whole embedded text fits.

Each chunk stores its `chunk_index` and a `section` breadcrumb of the
headings above it. The breadcrumb goes in front of the embedded text, so a
query naming a document's topic and a section can match.

The caller can also pass an `embed_header`: a paper's title, or a note's
record summary (see "Records"). It goes in front of the embedded text of
every chunk, so a query on a paper's topic can match any part of it. Nothing
is said twice:

- A chunk whose own text already holds the whole header (a paper's first
  chunk, under its title heading) doesn't get it again.
- A top heading that repeats the header is left out of the breadcrumb.
  pymupdf4llm marks a paper's title as its top heading.
- The comparison ignores markup, accents and punctuation. A heading also
  counts as a repeat when it is a close match or a long piece of the header
  (`_heading_repeats_header`).

A paper's header is its title only, with no authors. The PDF prints the
authors under the title, so they are in the first chunk's own text, and
every chunk keeps them as metadata. In the chunking benchmark
([How to chunk PDFs](blog/posts/chunking-pdfs.md)), a `"{title} —
{authors}"` header plus a breadcrumb that repeated the title found the right
papers for 89.7% of realistic literature searches. The title once per chunk,
without authors, found 93.2%. A search such as "papers by Vaswani on
transformers" still works, because the surname matches the first chunk.

**2. Hybrid search (optional, `[rag] hybrid`).** `_hybrid_search` first
fetches the candidate pool, filtered by `doc_type` and any record filters. It
then ranks that same pool two ways:

- dense: the query embedded with `embed_model`, with `query_prefix` in front
  on the query side only;
- sparse: a BM25 index built in memory for each query with `rank-bm25`.

The two rankings are fused by reciprocal rank fusion
(`_reciprocal_rank_fusion`, `c=60`, matched by chunk id). An id's score is the
sum of `1/(c+rank)` over the rankings it appears in. Both halves work on the
already-filtered pool, so a filter can never be bypassed.

BM25 was meant for exact tokens such as `LoRA` or `Dr. Tanaka`. The current
embedder already gets every acronym and author query in the golden set
right, and hybrid lowered quality on the benchmarks. It is also slow:
fetching the pool and rebuilding BM25 costs about 45 ms per 1,000 chunks per
query, so over a second at 30,000 chunks.

**3. Re-ranking (optional, `[rag] rerank_model`).** A cross-encoder scores
each (query, chunk text) pair and reorders the candidates, returning the top
`n_results`. It runs after the metadata filters, so it never widens what a
query can return. It only runs when there are more than `n_results`
candidates, so it needs `n_results` below `rerank_top_n`.

The two stages exist because a cross-encoder reads the query and a passage
together. That is more accurate than comparing separate embeddings, but
nothing can be computed ahead of time. So the index narrows the search to
`rerank_top_n` candidates and the cross-encoder reads only those.

**4. When retrieval fails.** `_diagnose_kb_error()` maps three ChromaDB
failures to a `KBCorruptionError` with an actionable message. A generic
`RAGError` would just be paraphrased into something useless by the model.

- **The server isn't answering.** The message names `uv run kb serve`
  instead of describing a search failure.
- **`"Error finding id"`.** The index can't resolve an id it references.
  `kb doctor` checks the index, and `kb rebuild` recreates it from the files.
- **`"Collection [...] does not exist"`.** A client resolves a collection to
  an id once. `kb rebuild` swaps in a collection with a new id, so a process
  already connected still names the old one. Restarting that process fixes
  it, and `kb rebuild` says so when it finishes.

There is no reopen-and-retry inside a call. An earlier one never ran in
practice (every caller passed `store=`, which disabled it), yet its message
claimed a retry had failed and sent people to rebuild a healthy index. The
only reconnect is `kb serve`'s sync dropping its cached store after a failed
pass, so the next pass starts fresh.

`kb doctor` checks in order: open the store, count, run a test search. It
reports whether it reached the index through the server or directly, which
is the first thing to know when searches fail in the MCP client. On a badly
damaged index even `count()` can crash the process from inside ChromaDB's
Rust code, which Python can't catch. If `kb doctor` dies abruptly, that is
the diagnosis, not a bug in `kb doctor`.

### Which device the models run on

`pick_device()` (`store.py`) chooses where the embedder and any re-ranker
run, in this order:

1. `cuda`: PyTorch's name for NVIDIA GPUs, and also for AMD GPUs, which the
   ROCm build of PyTorch exposes through the same `torch.cuda` API. The log
   line names the real vendor, for example "AMD GPU (ROCm 7.2): …".
2. `xpu`: Intel GPUs.
3. `mps`: Apple Silicon.
4. CPU, with a warning, because indexing and search are much slower there.

`kb serve` logs the device at start-up.

A GPU only shows up with a matching PyTorch build. PyPI's default `torch` has
MPS on macOS and CUDA on Linux, but not ROCm or XPU. So `pyproject.toml` has
two extras that can't be combined, each pointing `torch` at the right
package index through `[tool.uv.sources]`:

- `uv sync --extra rocm` (AMD): pytorch.org's ROCm 7.2 index on Linux. On
  Windows, AMD's own ROCm wheels, for Radeon RX 7000/9000 and Ryzen AI,
  Python 3.12 only.
- `uv sync --extra xpu` (Intel): pytorch.org's XPU index.

The AMD and Intel setups have only been checked to install, not run on the
hardware. AMD GPUs outside ROCm's support list run on the CPU. (DirectML
could reach them, but it is in maintenance-only mode and
sentence-transformers doesn't support it.) The index URLs and ROCm version
change with each PyTorch release, so check them against PyTorch's and AMD's
install pages when upgrading torch.

### Choosing the models

The defaults (Granite small R2 embedder, dense search, no re-ranker,
256-token chunks) were chosen by benchmark in November 2026. They replaced
`BAAI/bge-small-en-v1.5` with hybrid search and the `ms-marco-MiniLM-L6-v2`
re-ranker. Re-run the benchmark before changing a default.

**Method.** jarvis's own indexing and `search()` were run on two public BEIR
datasets: SciFact (300 scientific claims, 5,183 abstracts) and NFCorpus (323
plain-language medical questions, 3,633 papers). Each document was indexed
as a paper with its title as `embed_header`. Scores are nDCG@10 per
document. Latency is one `search()` call, p95 after warm-up, on an M3 Max GPU
(MPS). As a check, bge-small on whole documents reproduced the published
MTEB scores (0.713 SciFact, 0.342 NFCorpus). The blog post
[Choosing the embedding model](blog/posts/choosing-the-embedding-model.md)
has every result, and the code to rerun it is in
`docs/blog/posts/embedding-benchmark/`.

**Embedders** (dense search, no re-ranker, 256-token chunks):

| model | params | download | SciFact | NFCorpus | indexing chunks/s |
|---|---|---|---|---|---|
| bge-small-en-v1.5 (old default) | 33M | 135 MB | 0.704 | 0.323 | 212 |
| bge-base-en-v1.5 | 109M | 439 MB | 0.736 | 0.341 | 105 |
| **granite-embedding-small-english-r2** | 48M | 99 MB | 0.743 | 0.336 | 154 |
| granite-embedding-english-r2 | 149M | 302 MB | 0.751 | 0.340 | 60 |
| Qwen3-Embedding-0.6B | 596M | 1.2 GB | 0.699 | 0.329 | 14 |

**Search modes** (granite small):

| mode | SciFact | NFCorpus | p95 |
|---|---|---|---|
| **dense** | 0.743 | 0.336 | ~40–65 ms |
| dense + MiniLM-L6 re-ranker (old) | 0.728 | 0.336 | ~140 ms |
| hybrid | 0.701 | 0.329 | ~400–500 ms |
| hybrid + MiniLM-L6 (old default pipeline) | 0.709 | 0.333 | ~490–630 ms |

**Re-rankers** on granite small: ms-marco-MiniLM-L6 and L12,
bge-reranker-base and mxbai-rerank-base-v1 all scored at or below no
re-ranker on average. The two that helped were too slow:
gte-reranker-modernbert-base (0.757 / 0.346, p95 641 ms) and
bge-reranker-v2-m3 (0.753 / 0.339, p95 1.5 s).

**Decision rule.** Among configurations with a search p95 under 0.5 s, take
the cheapest one within 0.01 nDCG@10 of the best, averaged over both
datasets. Granite small, dense, no re-ranker averages 0.539. Granite R2
averages 0.546, which is within 0.01 but costs 2.5 times as much to index,
so the smaller model wins.

**Other findings.**

- Search cost barely depends on the embedder. Dense search at 30,000 chunks
  takes 56–68 ms for every model tested.
- Chunking by tokens instead of characters raised nDCG@10 slightly (+0.003
  to +0.009) and made about 10% fewer chunks.
- Qwen3 was too slow to index for its quality.
- EmbeddingGemma was not tested, because its download requires every user to
  accept a licence first.

**Caveats.** BEIR measures paper retrieval, not personal notes. The golden set
in `tests/test_retrieval_quality.py` covers notes, acronyms and author names,
and the default gets all 23 of its queries right with dense search alone.
Absolute timings will differ on other GPUs. The ranking of the options
should not.

### Retrieval improvements not built

These were considered and left out to keep retrieval simple. Each has a
condition for revisiting it. The golden set in
`tests/test_retrieval_quality.py` is how to tell whether that condition is
met.

- **A stronger re-ranker.** Revisit if cross-encoders get faster, or users
  accept searches of about 0.6 s. `gte-reranker-modernbert-base` added 0.014
  nDCG@10 on SciFact.
- **Multi-query expansion.** It needs an LLM call per search, and jarvis
  makes none. The MCP client already rephrases queries across tool calls.
  Revisit only if there is evidence that relevant chunks are missing from the
  candidate pool.
- **Diversity re-ranking (MMR).** Revisit if top results are dominated by
  near-duplicate chunks of one document. The cheaper first fix would be a
  cap on chunks per document.
- **Score thresholds.** Similarity scores are poorly calibrated and depend on
  the corpus. Revisit only if irrelevant results clearly pollute answers.

---

## Records: `jarvis/kb/frontmatter.py`

A vault note can be a record of any kind the user decides, such as a job
application with an outcome. jarvis reads whatever frontmatter a note has and
makes it filterable. The well-known keys `type`/`category`, `status`, `entity`, `date` and `tags`
map onto named metadata fields, because those are worth a filter. Every other
scalar key is stored as `x_<key>`, so a new record type needs no code change.

**The `x_` prefix is a security boundary.** A `.md` file can arrive in the
vault from anywhere. Without the prefix, a note with `doc_type: paper` or a
`source` in its frontmatter would overwrite jarvis's own fields, and could
pass itself off as a paper and get past a filter. The merge order backs this
up. `index_vault_file` and `build_text_documents` apply the caller's metadata
first and jarvis's own fields (`doc_type`, `source`, `file_path`,
`content_hash`, `meta_schema`) after, so jarvis wins any collision.

**Parsing is best-effort.** Only `yaml.safe_load` is used, since frontmatter
is untrusted input. Malformed YAML logs a warning and gives no metadata, but
the note is still indexed from its text. Losing a note over a stray colon
would be worse than losing its filters. Nested values are skipped with a
warning.

**Tags** are stored as `"|a|b|c|"`. ChromaDB has no list-contains operator,
so membership is a substring test. The separators at both ends stop
`|remote|` from matching `|remote-first|`.

**The record header is embedded with every chunk.** `record_header()` builds
a string such as `"job_application · Acme Bio · rejected"` and passes it as
the `embed_header`, the same way papers pass their title. That is what lets
"jobs I was rejected from" match a record whose body never uses those words.

A record is still a `note`, with a `category`. So `refresh_vault`'s delete
logic and every search filter on `doc_type` work unchanged.

**Migration uses a version marker.** Every note is stamped with
`meta_schema`, with or without frontmatter, so a plain note doesn't look out
of date on every pass. When a note's marker is behind, `refresh_vault`
re-indexes it only if it has a frontmatter block, since only then do its
body and record header change. Otherwise `update_metadata_fields` updates the
marker in place, with no re-embedding.

jarvis enforces no vocabulary, so a typo such as `stauts: rejected` becomes
its own key, `x_stauts`, which never matches a filter. `kb doctor` lists
every custom key that only one note uses, with that note's path, because
that is what such a typo looks like. `kb_stats` shows the model the record
types and statuses in use, so it filters with real values instead of
guessing.

---

## Annotations: `jarvis/kb/annotations.py`

macOS Preview and Foxit Reader both save standard annotation objects (ISO
32000) into each page's `/Annots` array. So one reader, PyMuPDF's
`page.annots()`, covers both apps.

- **Highlights.** Highlight, underline, squiggly and strikeout annotations
  are all treated as highlights, in any colour. Each stores `/QuadPoints`
  marking the covered glyphs. The text is every word whose bounding-box
  centre falls inside one of those rectangles, in reading order, so
  highlights across several lines work.
- **Typed notes** live in the annotation's `/Contents`. Sticky notes and text
  boxes become `kind="comment"` chunks. A comment typed onto a highlight is
  attached to that highlight as `note_text`.
- **Freehand drawings** (Ink) are not extracted. They store strokes, not
  text.
- Indexed chunks start with `[HIGHLIGHT p.N]` or `[USER NOTE p.N]`, so search
  results show which passages the user marked.

`index_paper_file` builds annotation chunks alongside the body and commits
them in the same write. They are kept even when the body fails to convert,
so a scanned PDF still keeps its highlights. Saving new annotations into a
PDF changes its hash, so the next sync re-indexes it.

---

## PDF conversion: `jarvis/kb/convert.py`

`pdf_to_markdown(pdf_path) -> str` converts with pymupdf4llm. It is fast,
rule-based and downloads no ML models. It replaced marker-pdf, which was far
slower, at the cost of lower fidelity on complex layouts and equations. It
returns a string, so there are no intermediate `.md` files.

A PDF with no extractable text, typically a scanned PDF with no OCR text
layer, raises `ConversionError` instead of indexing an empty document. There
is no OCR fallback. Images are not extracted, since nothing uses them.

`drop_reference_list(markdown) -> str` removes a paper's reference list
before it is chunked. A reference list is full of other papers' titles, so
it matched many searches without answering any. In the chunking benchmark
(259 arXiv papers, see [How to chunk PDFs](blog/posts/chunking-pdfs.md)) it
was about a sixth of the text and 15% of the top search results.

- The list starts at the last heading named "References" or "Bibliography".
  The heading may be bold, numbered, or have one word in front, as in
  "Bibliographical References". If there is no such heading, a line holding
  only one of those words counts.
- The list ends at the next heading of any level, so an appendix after it is
  kept. Ending only at a heading of the same level would catch more lists,
  because pymupdf4llm sometimes turns each reference into its own heading.
  But on the benchmark papers that rule also deleted an appendix and a
  table, so jarvis uses the cautious one.
- Only papers are affected. Vault notes keep any "References" section, since
  the user wrote it.

---

## MCP server: `jarvis/mcp/server.py`

It is built on the official SDK's `MCPServer`, over stdio. There are seven
tools, all marked `read_only_hint`:

| Tool | Returns |
|---|---|
| `search_kb(query, kinds, n_results ≤ 20, category, status, entity, tags, fields)` | Full matching passages, each with title, absolute file path, record fields or authors and DOI link, and for papers the source to pass to `get_document` |
| `get_document(source, page)` | A paper's chunks in reading order, 15 per page. `source="local"` is refused, because every note shares it, with a pointer to `read_note` |
| `read_note(path)` | One vault file from disk, by relative or absolute path. Refused if its real path is outside the vault or in a dot-folder |
| `list_documents(kind, limit ≤ 50, category, status, entity)` | Papers or notes, newest first |
| `kb_stats()` | Counts, and the record types and statuses in use (fenced as retrieved data, since they come from frontmatter) |
| `has_paper(doi, arxiv_id, title)` | Whether an indexed paper matches any of the given identifiers, with its file path, DOI link, `get_document` source and which identifier matched |
| `reveal_in_finder(path)` | Runs `open -R` (macOS) on an indexed document whose real path is still inside the vault or papers folder. Arguments are passed as a list, with no shell |

**No write tools.** There is no add, remove, edit or move. Text from papers
and notes is untrusted input to the model, and with nothing writable an
injected instruction has nothing to change. Retrieved text is also fenced,
as described under "Privacy model".

**Errors.** Expected failures raise the SDK's `ToolError`, which the client
sees as `is_error=True` with the message. A `KBCorruptionError` is prefixed
`KNOWLEDGE BASE ERROR — relay this to the user verbatim`, and the server
instructions tell the model not to paraphrase it or keep searching.

**Process shape.** The client keeps the server running, so it never calls
`allow_direct_index_access()`. Importing the module doesn't import
`jarvis.kb.store`, so the handshake is fast and the embedding model loads on
the first tool call. stdout is the JSON-RPC channel. Config notes go to
stderr, and while serving the SDK points file descriptor 1 at stderr, so a
stray `print` from a library can't corrupt the stream. Anything printed to
stdout before `server.run()` would still break the handshake.

**When `kb serve` is down**, the client still connects and lists the tools,
because the handshake needs no index. Each tool call fails with the "start
`uv run kb serve`" error. `get_store()` caches only a successful connection,
so once the server is up the next call works without restarting the client.

**How `has_paper` decides.** jarvis does the matching, not the model. A
paper matches when any identifier given matches:

- **DOI**, after `normalise_doi()` (`jarvis/kb/metadata.py`) strips a `doi:`
  prefix or doi.org link and lower-cases it.
- **arXiv ID**, after `normalise_arxiv_id()` accepts an ID, an `arXiv:`
  mention or an arxiv.org link and drops the version. An arXiv DOI
  (`10.48550/arXiv.<id>`) is also checked as an arXiv ID.
- **Title**, compared as lower-cased words, so case, punctuation and spacing
  don't matter.

An identifier that can't be parsed is a `ToolError`, not a silent "no
match". A paper is still missed if its PDF prints neither identifier and its
title is worded differently, for example a journal PDF of a paper the model
knows as a preprint. The "no match" reply says to try `search_kb`.

**Finding new papers is the client's job.** MCP clients have their own
literature connectors, which do this more reliably than jarvis's own arXiv
and bioRxiv fetcher did. They call `has_paper` to skip what the user already
has. `docs/examples/paper-digest-task.md` is a weekly digest prompt built on
this.

---

## `kb serve`: `jarvis/kb/serve.py`

1. Prints the resolved config.
2. Creates the server token if it doesn't exist yet. Starts Chroma's server
   (`uvicorn chromadb.app:app --host 127.0.0.1 --port <server_port>`) as a
   child, run from the owner-only `rag_dir`, with its output going to
   `chroma.log`. Waits until the server answers an authenticated request. A
   child that exits at once is reported as "is another `kb serve` already
   using the port?".
3. Opens the store, so an outdated index or a changed embedding model stops
   start-up with a clear error.
4. Loops: `run_sync()`, then `Event.wait(sync_minutes * 60)`. SIGINT and
   SIGTERM set the event. The loop also stops if the Chroma child dies.
5. On exit, terminates the child, and kills it after 10 seconds.

`run_sync()` never raises. It records `{at, ok, counts | error}` in
`serve_status.json`, and on failure drops the cached store so the next pass
reconnects. `kb doctor` reads that record through `last_sync()`. There is one
periodic job, so a plain loop is enough: `Event.wait` is both the sleep and
the shutdown signal.

---

## The `kb` CLI: `jarvis/kb/cli.py`

| Command | What it does |
|---|---|
| `serve` | The long-running process above. Syncs at start-up and every `sync_minutes`, so restarting it is how to sync now. Never uses direct index access |
| `rebuild` | Runs `rebuild_index` after a y/N prompt that names both folders and says no file is touched |
| `doctor` | Checks whether `kb serve` answers, how its last sync went, whether the index opens with the right model, the paper, note and chunk counts, a test search, custom frontmatter keys only one note uses, and the log path. The index checks run in a child process. Exits non-zero on any failure |

There are only three commands on purpose. Listing papers and notes, counts,
and the record types and statuses in use come from the `list_documents` and
`kb_stats` MCP tools, so the assistant can answer those questions. `rebuild`
and `doctor` call `allow_direct_index_access()`, so they work whether or not
the server is running.

---

## Error handling: `jarvis/core/errors.py`

```
JarvisError
├── RAGError          Vector store failures
│   ├── KBCorruptionError   unresolvable id, or a collection replaced by kb rebuild
│   └── ServerAuthError     the index server refused this process's token
├── ConfigError       config.toml asks for something unsafe (private_vault_dirs, a quoted boolean)
└── ConversionError   PDF → Markdown produced no text (scanned PDF)
```

Nothing is caught silently. Every handler either surfaces the error, logs it
before carrying on, or is narrow expected control flow. In particular:

- `refresh_vault` and `refresh_papers` raise if they can't read the map of
  indexed files. Treating it as empty would re-index everything and get
  deletions wrong.
- Metadata lookups, single-PDF failures and a failed sync pass are logged
  with the real exception, then the next file or interval carries on.
- Every store read and write goes through `_diagnose_kb_error`. Counts raise
  rather than report 0.

---

## What was removed, and why

jarvis used to be a full assistant: a FastAPI web app with an agent loop over
Ollama, Anthropic and OpenRouter, chat sessions, a drafts editor, a scheduled
LLM-scored digest, and LLM-based paper metadata. MCP clients now do all of
that, so it was removed in PR #5. Privacy became one rule (every client is
treated as cloud), and the old write commands became file operations in
Finder and Obsidian.

The old code is on the `archive/pre-mcp-simplification` branch, cut from
`main` at `c231389` (PR #4) just before the removal. It includes its own
DESIGN.md describing every removed part. Nothing on it is maintained.
