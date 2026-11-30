# Testing

## Running tests

```bash
# Install dev dependencies first (once)
uv sync --group dev

# Run all tests
uv run pytest

# Run a single test file
uv run pytest tests/test_mirror.py

# Run a single test by name
uv run pytest tests/test_mirror.py::test_a_moved_paper_is_repointed_without_re_embedding
```

The suite needs nothing running, no network and no secrets.

## Continuous integration

[`.github/workflows/tests.yml`](../.github/workflows/tests.yml) runs `uv run pytest` on GitHub Actions, on `ubuntu-latest` with Python 3.12.
It runs on pushes to `main` and on pull requests that target `main`.
Feature branches are not tested until they open a pull request.

Two caches keep a run to a couple of minutes:

- uv's dependency cache, keyed on `uv.lock`. The torch download that comes with `sentence-transformers` then happens once per lockfile change.
- `~/.cache/huggingface`, which holds the embedding model and the re-ranker (about 190 MB together). The cache key names both models. If you change either model in the config, change the key too. Otherwise CI keeps restoring the old models and downloads the new one on every run.

There are no integration tests against live services, because jarvis makes no LLM calls.

## Test infrastructure

### A dedicated ChromaDB store

KB tests use a real ChromaDB store at `tests/.chroma/` (gitignored).
They open it directly, not through `kb serve`.
Each test gets its own `test_<uuid8>` collection from the `store` fixture in `tests/conftest.py`, and the collection is deleted at teardown.
This keeps tests isolated from each other, and the store folder persists between runs.

Every KB function under test receives the store as a `store=` argument, never through the `get_store()` singleton.
A test that goes through the raw client (such as `rebuild_index`) forces the server connection to fail, so it can never touch a real running index.

### Real models, not mocks

KB tests use the real default embedding model, `ibm-granite/granite-embedding-small-english-r2`.
It is built by the same `build_embeddings()` helper production uses, so the query prefix and normalisation match real retrieval.
The model loads once per test session.
Re-ranking is off by default, so only tests that use the `rerank_on` fixture load the cross-encoder, `cross-encoder/ms-marco-MiniLM-L6-v2`.
Both models download once to `~/.cache/huggingface/` and load from there afterwards. On CI, which has no GPU, they run on the CPU.

Why not mock them?
A fake embedding that returns zeros or random vectors would hide the failures that matter.
ChromaDB filters, LangChain's batching and search ranking all depend on real vectors.
You also cannot see what the re-ranker does without running it.
The general policy is to pay a one-off setup cost rather than test against a mock that hides how the real thing behaves.

### What is real and what is mocked

Real: embeddings, the re-ranker, ChromaDB, PyMuPDF and pymupdf4llm.
PDF fixtures (annotated pages, scanned-like pages) are generated inside the tests with PyMuPDF, so no binary fixtures are committed.
The MCP tests talk to the server through the MCP SDK's in-process `Client`.
The mirror tests sync real files in `tmp_path`.

Mocked, at real system boundaries only:

- the arXiv lookup (`_arxiv_client.results`, stubbed with real `arxiv.Result` objects);
- the Crossref API (`requests.get`, stubbed with responses shaped like the real payload);
- `open -R` in `reveal_in_finder`, so no Finder windows open.

One shortcut: `test_mirror.py` replaces `wait_for_stable` with an instant stub.
In production it polls a file for about two seconds to make sure a sync client has finished writing it, but a file a test wrote is already complete.
The one test marked `real_settle` runs the real poll.

### Retrieval-quality benchmark

`test_retrieval_quality.py` checks how good retrieval is, not only that it runs.
It indexes a small corpus of papers and notes once per module.
Then it runs a fixed set of 23 golden queries through the real `search()` with the default settings.
It checks that hit-rate@5 and MRR@5 stay above a floor.
A broken query prefix or chunker drops the scores well below that floor, and the file is also a place to watch retrieval accuracy while tuning.

The corpus includes acronym and name queries (`LoRA`, `BERT`, `Dr. Tanaka`) and author queries (`"papers by Vaswani"`).
Its papers are laid out like converted PDFs: a title heading with the author line under it.
They are indexed with the title as their header, as `index_paper_file` does, so an author query can only match that one author line.

The thresholds are a regression floor with some margin, not the current best score.
On a corpus this small the pipeline scores almost perfectly.
Only raise the thresholds as far as they stay stable when queries are reworded.

### Choosing the models

The default embedder, search mode, re-ranker setting and chunk size come from a one-off benchmark on public datasets (SciFact, NFCorpus), run through jarvis's own pipeline.
The method, results and decision rule are in [DESIGN.md](DESIGN.md#choosing-the-models).
The benchmark is not part of the test suite.
Its code and raw results are in `docs/blog/posts/embedding-benchmark/`.
The blog post [Choosing the embedding model](blog/posts/choosing-the-embedding-model.md) explains how to rerun it.

## What is tested

The suite has 212 tests.

| File | Module | What it tests |
|---|---|---|
| `test_mirror.py` | `jarvis/kb/mirror.py` | Syncing the index with the vault and papers folders, on real files. Notes added, changed and deleted. Symlinks out of a folder skipped with a warning. Dot-folders such as `.trash/` skipped. Frontmatter becomes filterable metadata. Papers skipped when unchanged, re-indexed when changed, and re-pointed without re-embedding when moved. A missing folder or an iCloud placeholder deletes nothing. A file still being written waits for the next pass. The reference list is left out. Each chunk is embedded with the title but never the authors. Crossref and arXiv metadata. `rebuild_index` keeps only file-backed entries and tags the collection with the current `index_schema`. |
| `test_store.py` | `jarvis/kb/store.py` | Staged writes. Filters, including through re-ranking. `list_documents`, `update_file_path` and chunk ordering. The guard that refuses an index built with another model or an older `index_schema`. Re-ranking, hybrid search and RRF. Section breadcrumbs and the embed header, added once per chunk. `KBCorruptionError` messages. Whole-index fetches past SQLite's parameter limit (33,000 records). Chunks measured in model tokens, never over the model limit. The GPU choice. `get_store` and its server connection: direct access only for one-shot commands, no fallback when the token is refused, telemetry off. |
| `test_mcp_server.py` | `jarvis/mcp/server.py` | Through the SDK's in-process `Client`: exactly seven tools, all read-only. Nothing from outside the vault is ever returned. Results are fenced as retrieved data, and a document cannot close the fence early. `read_note` refuses hidden folders, `../` paths and symlinks out of the vault. `get_document` refuses notes. `KBCorruptionError` is passed on word for word. `has_paper` matches by DOI, title or arXiv ID and never counts a note. `reveal_in_finder` refuses anything that is not an indexed file inside the vault. |
| `test_metadata.py` | `jarvis/kb/metadata.py` | Finding a DOI and an arXiv ID in a PDF. Mapping Crossref's response. The Crossref request sends no email and escapes the DOI. The fallback order Crossref, arXiv, embedded metadata, filename. Failures fall through to the next source, and an unreadable PDF still resolves. |
| `test_kb_cli.py` | `jarvis/kb/cli.py` | `kb doctor`: a healthy report, a probe that crashes, corruption and open failures (non-zero exit), an empty index, whether `kb serve` is running, a failed last sync (non-zero exit), and custom frontmatter keys only one note uses. `kb rebuild` does nothing without a yes. |
| `test_serve.py` | `jarvis/kb/serve.py` | The sync status file. A failed sync is recorded rather than raised, and the next pass reconnects. The last-sync line that `kb doctor` shows. Start-up explains a Chroma child that exits at once. The real index server, started on a free port: no token is refused, the right token works, a wrong one raises `ServerAuthError`. |
| `test_security.py` | the whole package | A scan of every module's code. The file-writing calls must match a reviewed allowlist, all inside `~/.jarvis`, and nothing deletes a file. Folders under `~/.jarvis` are made 0700. The server token is created 0600 and kept across restarts. |
| `test_config.py` | `jarvis/core/config.py` | Defaults, parsing and `~` expansion. `private_vault_dirs` stops start-up with the fix. Unknown keys are named on stderr (never stdout, which carries the MCP protocol) without echoing secrets. A quoted boolean is an error. Environment overrides. The README's example config loads cleanly, and every `uv run` command it names exists. |
| `test_frontmatter.py` | `jarvis/kb/frontmatter.py` | Known keys mapped to named fields and the block stripped from the body. Unknown keys kept as `x_<key>`. A note's frontmatter cannot overwrite `doc_type`, `source` or `file_path`. Tags stored as `"|a|b|c|"` for exact matching. Malformed YAML logs a warning and keeps the note. `record_header` and `display_tags`. |
| `test_annotations.py` | `jarvis/kb/annotations.py` | Highlights and typed comments read from PDFs annotated inside the test, including comments attached to highlights. |
| `test_pdf_convert.py` | `jarvis/kb/convert.py` | Real pymupdf4llm conversion. `ConversionError` for a PDF with no text layer. `drop_reference_list` with each common heading style. It keeps an appendix after the list, removes only the last such heading, and leaves text with no reference list unchanged. |
| `test_retrieval_quality.py` | `jarvis/kb/store.py` | The golden-set benchmark described above: hit-rate@5 and MRR@5. |

## What is not tested automatically

| What | Why, and how it was checked |
|---|---|
| The `serve()` loop in `jarvis/kb/serve.py` | It is process plumbing: start the server, wait until it answers, loop. Each piece it calls is tested, and the server itself runs as a real child process in `test_serve.py`. The loop was checked by hand against a throwaway vault, papers folder and port: start-up, first sync, a moved file picked up, `kb rebuild` while serving, and Ctrl-C stopping the Chroma child too. |
| `main()` in `jarvis/mcp/server.py` over real stdio | The tools are tested in-process. The stdio launch was checked by connecting `mcp.Client` to `jarvis-mcp` as a subprocess, which is what a desktop client does. |
| A real MCP client (Claude Desktop, Antigravity) | It needs the desktop app. Checked by hand: search a paper, read a note, reveal a file, and ask for a file outside the vault, which must be refused. |
