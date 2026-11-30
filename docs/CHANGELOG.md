# Jarvis

### NEW FUNCTIONALITY

- jarvis now runs its models on any laptop GPU: Apple Silicon, NVIDIA, AMD
  or Intel (PR #6). AMD and Intel need their own PyTorch build, installed with
  `uv sync --extra rocm` or `uv sync --extra xpu`. `kb serve`'s log names the
  device, and warns when it falls back to the CPU.

- Added the `has_paper` tool, so your MCP client can check whether you
  already have a paper before recommending it (PR #6). It takes a DOI, an
  arXiv ID or a title, and a match on any one counts. DOIs are compared
  ignoring case, arXiv IDs ignoring the version, and titles ignoring case and
  punctuation. A match comes back with the file path and the source to pass
  to `get_document`.

- Jarvis is now a read-only knowledge server for MCP clients (Claude
  Desktop, Google Antigravity, Claude Code, …). The client is the assistant;
  jarvis makes no LLM calls and holds no API keys (PR #5):
  - Added `jarvis-mcp`, started by the client, with seven read-only tools:
    `search_kb`, `get_document`, `read_note`, `list_documents`, `kb_stats`,
    `fetch_recent_papers` and `reveal_in_finder`. Results show each file's
    absolute path and, for papers, a DOI link.
  - The index now mirrors two folders: the vault (minus private folders) and
    a new `papers_dir`. Save a PDF there to add it, delete it to remove it.
    Moving or renaming a PDF is followed without re-indexing.
  - Paper title and authors come from Crossref using the DOI printed in the
    PDF (only the DOI is sent), then the PDF's own metadata, then the filename.
  - `kb serve` replaces `kb server` + `jarvis-sync`: one process runs the
    index and syncs both folders every `sync_minutes`.
  - `kb rebuild` recreates the whole index from the two folders. It is also
    the fix for an index too damaged to open, since it never reads the old one.
  - Upgrading is one command: `kb rebuild` drops every entry not backed by a
    file (arXiv-URL papers, PDFs outside `papers_dir`, digests, chat history,
    private notes). `kb doctor` previews that list first, with a DOI link for
    each paper in case you want to save its PDF into `papers_dir`.
  - `jarvis-mcp` needs `kb serve` running, because it only ever connects to
    the index server. When the server is down the tools say how to start it,
    and they recover by themselves once it's up, without restarting the client.
  - The minimum config is two lines under `[kb]`: `vault_path` and
    `papers_dir`. There are no API keys.
  - The weekly digest is now a scheduled task in your MCP client, using
    `fetch_recent_papers`. A ready-to-paste prompt is in
    `docs/examples/weekly-digest-task.md`.
  - Obsidian's `.trash/` and other dot-folders are no longer indexed.

- Added `uv run kb server`, which now owns and manages the knowledge base.
  It must be run alongside `jarvis-sync` and the webapp.
  The `kb` commands do not need it as they read the index directly from the database.
  This fixes the bug where chat searches failing with "the index is likely damaged: run
  `uv run kb reindex`" when nothing was damaged. Every process opened
  its own copy of the knowledge base without any synchronisation process
  which causes stale index in the copy kept by the webapp when `jarvis-sync` rewrote
  them (PR #4).

- Turned off third-party telemetry. HuggingFace usage reporting was on
  by default and was never disabled (PR #4).

- The knowledge-base directory is now created with `0700` permission (PR #4).

- Added the ability to stop a reply while it is being generated (PR #3).

- `Ctrl-C` on `uv run webapp` now cancels every live turn on the way out
  (PR #3).

- Added an indicator for compaction, which used to happen invisibly (PR #3).

- Update Jarvis into a general assistant and introduced OpenRouter (PR #1):
  - Added support to use OpenRouter instead of just Anthropic or Ollama.
    Model can be switched mid conversation and a real time cost is shown.
    The model picker reads the list of models from the config file.
    Thus, new models can be added without restarting the webapp (PR #1).
  - Added support to store schema for vault notes.
  - Added support for agent to write documents into a folder outside of
    the vault, and ui to reveal the location for user to manually copy to their
    vault or wherever they want. 
    Agents can suggest changes to the document which must be approved or rejected
    by the user ala git diff style.
  - Added a document (latex, md, txt, csv) editor to the webapp. Editor is
    provided by CodeMirror API. Documents can be previewed in the webapp and 
    exported into PDF file when needed.
  - Added version history for documents. Every earlier version is kept and can
    be restored from the editor. Restoring is itself undoable.
  - Added automatic clean up of the draft folder. Documents untouched for 30
    days are swept, unless marked to keep.

- Added new CLI commands to inspect what is indexed and what is available
  (PR #1): `kb schema`, `kb list --notes`, `kb models`, `kb drafts`.

- Webapp prints its configuration on startup, and ⋮ → Show config… shows the
  same thing in the UI. API keys show as set or not set, not their value (PR #1). 

- Prompts used to instruct agent on how to behave and how to summarise and select
  papers for paper digest are now editable from the UI. 
  Default prompts now exist in the repo and are copied to
  `~/.jarvis/prompts/` on first run. 
  In the UI, ⋮ → Edit prompts… edits the copy, and a
  revert button puts the default back (PR #1).

### BREAKING CHANGES

- Upgrading from the previous release takes four steps (PR #6):
  1. Run `uv run kb rebuild` once. This release changes the embedding model,
     the chunk size and the text stored for each paper, so jarvis refuses to
     use an older index and says so until it is rebuilt. The rebuild also
     drops every entry that no file backs: papers added by arXiv URL or from
     outside `papers_dir`, digests, chat history and private notes. The code
     that served those is gone too: the `visibility` filters, the `digest`
     and `chat` document types, `kb doctor`'s report of unbacked entries, and
     the one-time arXiv-ID upgrade.
  2. Set `papers_dir` under `[kb]` if you keep papers. The old
     `[sync] pdf_watch_dir` is no longer read, and without `papers_dir` no
     papers are indexed.
  3. Delete the config keys that jarvis names on stderr as ignored. Old
     sections and keys (`[chat]`, `[sync]`, `[rag] chunk_size`,
     `chunk_overlap`, …) are no longer read from anywhere. A
     `private_vault_dirs` line stops jarvis until you delete it. Also delete
     any `[rag] embed_model`, `query_prefix`, `hybrid` or `rerank_model`
     line you set before: those are still read, so they would keep the old
     setup instead of the new defaults.
  4. Restart `kb serve`, then your MCP client, so both use the new server
     token.

- `kb` has three commands: `serve`, `rebuild` and `doctor` (PR #6). `kb sync`,
  `kb list`, `kb stats`, `kb schema` and `kb status` are removed. To sync
  now, restart `kb serve`, which syncs as soon as it starts. `kb doctor` now
  shows how the last sync went and the paper, note and chunk counts. It also
  lists any custom frontmatter key that only one note uses, which is how a
  typo like `stauts:` shows up. It exits non-zero if the last sync failed or
  the index has a problem. To list papers or notes, ask your MCP client: the
  `list_documents` and `kb_stats` tools do that.

- The default embedding model is now
  `ibm-granite/granite-embedding-small-english-r2` instead of
  `BAAI/bge-small-en-v1.5` (PR #6). On the SciFact benchmark of scientific
  claims it scores 0.743 nDCG@10 against 0.704, and searches stay around
  50 ms. Keyword (hybrid) search and re-ranking are now off by default. On
  top of the new model both lowered quality, and hybrid search added 300 to
  500 ms to every search. Both can be turned back on under `[rag]` with
  `hybrid = true` and `rerank_model = "<cross-encoder>"`. The method and
  results are in docs/DESIGN.md, "Choosing the models".

- Chunks are now sized in the embedding model's tokens (PR #6).
  `[rag] chunk_tokens` (default 256) and `chunk_overlap_tokens` (default 32)
  replace the character-based `chunk_size` and `chunk_overlap`.

- Removed private vault folders (PR #6). jarvis now indexes every note in
  `vault_path`, and only ever reads inside `vault_path` and `papers_dir`.
  Keep private notes in a separate folder outside the vault.

- `hybrid = "false"` in quotes is now an error, because it used to be read
  as true (PR #6).

- The index server now requires a token (PR #6). Before, other programs on
  your Mac, and web pages using DNS rebinding, could read or change the whole
  index on 127.0.0.1. `kb serve` now runs Chroma's Python server instead of
  `chroma run`, because `chroma run` cannot require a token. The token is
  created once in `~/.jarvis/state/server_token`, readable only by you.

- Removed the `fetch_recent_papers` tool and the arXiv and bioRxiv fetchers
  behind it (PR #6). Your MCP client's own connectors (for example PubMed,
  alphaXiv or bioRxiv) find new papers more reliably. Ask the client to call
  `has_paper` to skip the ones you already have. A scheduled task that calls
  `fetch_recent_papers` will now fail, so change its prompt.
  `docs/examples/paper-digest-task.md`, which uses the alphaXiv and bioRxiv
  MCP servers and `has_paper`, replaces `docs/examples/weekly-digest-task.md`.

- The previous version of jarvis, the full assistant with its own web UI, is
  archived on the `archive/pre-mcp-simplification` branch. It was cut from
  `main` at `c231389` (PR #4), just before this change, and is kept for
  reference only (PR #5).

- Removed everything the MCP client now does (PR #5). Your old
  `~/.jarvis/sessions/`, `~/.jarvis/drafts/` and `~/.jarvis/prompts/` folders
  are left untouched:
  - The webapp: chat, sessions, model picker, cost display, prompt editor,
    drafts, the document editor, PDF export. Removed with it: the
    Ollama/Anthropic/OpenRouter providers, and `[chat]`, `[auth]`,
    `[models]`, `[openrouter]` and `[drafts]` config.
  - All LLM work inside jarvis: summary-mode papers, LLM title/author
    inference, figure captioning, and the scheduled digest pipeline
    (`run-digest`, `[digest]` config).
  - Write commands: `kb add`, `kb add-digest`, `kb remove`, `kb clear`,
    `kb set-meta`, `kb update-path`. Files are the source of truth instead.
  - Other commands: `kb index-vault` (now `kb sync`), `kb reindex` (now
    `kb rebuild`), `kb server` (now `kb serve`), `kb sync-status` (now
    `kb status`), `kb models`, `kb drafts`, `jarvis-sync`, `webapp` and
    `convert-pdf`.

- Entries not backed by a file are dropped by `kb rebuild`: papers added by
  arXiv URL or from outside `papers_dir`, weekly digest documents, and indexed
  chat history. They stay searchable until you rebuild (PR #5).

- Private vault folders are no longer indexed at all, instead of being
  filtered per provider. Every MCP client sends what it reads to a cloud
  model, so the only safe place for a private note is outside the index.
  Private notes are deleted from the index on the first sync (PR #5).

- Config moved to `[kb]`: `vault_path`, `private_vault_dirs`, `papers_dir`
  (was `[sync] pdf_watch_dir`) and `sync_minutes` (was
  `vault_refresh_minutes`). The old locations still work and print a note.
  Settings that no longer do anything are named once at start-up (PR #5).

- Remove vault chat access via terminal to simplify codebase and deprecate 
    features that are hardly used (PR #1).

- Chat tools renamed to make naming reflect more of a general assistant (PR #1):
  - `retrieve_papers` + `search_notes` became one `search_kb`
  - `list_papers` became `list_documents`. 
  - Update `~/.jarvis/system_prompt.md` if you have one naming the old tools.
    The built in prompt was rewritten but an override is left alone.

- Webapp routes renamed (PR #1):
  - `/papers`, `/papers/meta`, `/papers/remove` became 
    `/documents*`, with `?kind=notes`. This will break any bookmarks if any.

- Removed skills as nothing was using it (PR #1). 

### MAJOR CHANGES

- Each chunk of a paper is now embedded with the paper's title exactly once,
  and without its authors (PR #6). Before, every chunk got the title and
  authors in front, plus a headings line that repeated the title. Now a chunk
  whose own text already holds the title gets nothing added, and a top
  heading that repeats the title is left out of the headings line. On
  literature searches over 1,000 arXiv papers, the right paper came up in
  the top 10 for 93.2% of searches instead of 89.7%, and indexing was about
  20% faster. The authors stay in the paper's first chunk, where the PDF
  prints them, and in every chunk's metadata, so searches such as "papers by
  Vaswani on transformers" still find the paper. The benchmark is in
  docs/blog/posts/chunking-pdfs.md.

- Papers' reference lists are no longer indexed (PR #6). A reference list is
  full of other papers' titles, so it matched many searches without answering
  any of them. In a benchmark on 259 arXiv papers, it was about a sixth of
  the text and 15% of the top 10 search results. Leaving it out helped find
  the answer within a paper. The list is found by its "References" or
  "Bibliography" heading, and an appendix after it is kept. The benchmark is
  in docs/blog/posts/chunking-pdfs.md.

- All three providers now stream every request This is what makes a
  turn interruptible, since closing the connection is the only stop generating
  signal Ollama, Anthropic and OpenRouter offer (PR #3). 

- Knowledge base writes are now all or nothing (PR #3). 

- Paper digest are turned off by default in a switch to make Jarvis more general
  assistant. Feature can be turned back on through config file (PR #1).

- Sessions store conversation transcript in a model agnostic format (PR #1).
  This enable model switching within each session without losing context.
  When switching model within a session, the existing one is converted to
  the format accepted by the model before loaded. 

- Functions that do privacy checks now no longer checking whether provider is
  Anthropic. A new generic `is_cloud_provider` function replaces it. 
  An unknown provider is by default treated as a cloud provider (PR #1). 

- Introduced new config to support changes introduced for making Jarvis more of
  a general assistant (PR #1): `[drafts]`, `[openrouter]`, 
  `[models]`, `[chat]`, `[auth]`.

- Simplify changelog (PR #2).

### MINOR CHANGES

- PDF export from the editor no longer gives up after a minute. The ceiling on
  one LaTeX or pandoc run (`[drafts] compile_timeout_seconds`) is now 180
  seconds, since the first Markdown export on a machine spends minutes building
  a font cache before it even starts on the document (PR #1).

- The PDF button now shows how long an export has been running, and is disabled
  while it runs so a second click cannot stack another LaTeX run on the first.
  After 20 seconds the counter also says why a first export can take minutes
  (PR #1).

- Fix a test in `test_security.py` that had quietly stopped testing anything.
  Its fake provider did not accept the new `cancel` argument, so the webapp
  caught the `TypeError` in its crash handler and the test carried on passing
  (PR #3).

- Dropped the stale `docs/TODO.md` and `docs/ROADMAP.md` references from the
  repository tree in `DESIGN.md` (PR #3).

- Change the header bar on the UI so it is more readable (PR #1).
  The header now shows which model is currently used by the session.
  If `openrouter/auto` model is used, then the model name that is handling
  the prompt is showed (PR #1).

- Further UI polish (PR #1):
  - Dropped the vault path from the header.
  - The header's ⋮ button is replaced with a plain wrench icon.
  - Dropped the trailing "…" from every item in the ⋮ menu.
  - The editor toggle button now reads "Show editor" / "Hide editor"
    instead of "Editor" / "Hide editor".
  - Remove some captions from the prompt editor page.
  - Add icons to the UI header's next to cost and model name.
  - Add explicit "USD" next to cost.

### BUG FIXES

- Fix search and sync failing outright once an index passed about 32,700
  chunks, roughly 1,000 papers (PR #6). Fetching every chunk's metadata in one
  request hit SQLite's limit of 32,766 query parameters. Large fetches are now
  read in pages, and large writes are batched under Chroma's per-write limit.

- Fix the end of long chunks never being embedded (PR #6). Chunks were cut by
  character count, so dense text such as tables could run past the model's
  512-token limit, and the rest was silently ignored. Chunks are now measured
  in the model's tokens, with the title and section header counted too.

- Fix notes and PDFs that are links to files outside the vault or papers
  folder being indexed and sent to the MCP client (PR #6). They are now
  skipped with a warning naming where they point. `reveal_in_finder` checks
  the same thing before opening Finder.

- Fix a document being able to end the "retrieved data" fence early by
  printing the closing marker itself (PR #6). `kb_stats` now fences the
  record types and statuses it lists, since they come from notes.

- Fix the Crossref lookup asking for the wrong work when a DOI contains `?`,
  `#` or `%` (PR #6). The DOI is now escaped in the URL.

- Fix the logs and the `kb serve` status file being readable by other users
  (PR #6). `~/.jarvis/logs/` and `~/.jarvis/state/` are now owner-only, like
  the index.

- Fix a moved PDF inside a symlinked subfolder of `papers_dir` being recorded
  at the link's target and indexed twice (PR #6).

- Fix `kb_stats` reporting 0 documents when the count could not be read
  (PR #6). It now shows the error.

- Fix "server not running" and "collection was rebuilt" being reported as
  generic failures by deletes, listings and path updates (PR #6).

- Fix arXiv preprints you already have not being recognised as yours
  (PR #6). Papers could only be matched by DOI or exact title. arXiv PDFs
  rarely print a DOI, and an arXiv PDF without embedded metadata was indexed
  under its filename, so neither matched. Jarvis now reads the arXiv ID that
  arXiv stamps on each PDF and stores it, so `has_paper` can match on it.

- Fix arXiv preprints being titled by their filename, e.g. `2411.01234v2`
  (PR #6). When a PDF has an arXiv ID but no Crossref title, the title and
  authors now come from arXiv. Only the ID is sent.

- Fix re-adding a document leaving you with nothing when the add process failed 
  part way. Re-adding deletes the old entry and indexes the new one, and
  those used to be two separate writes, so a failure or a stop in between wiped
  the old entry without putting the new one in. They now happen in 
  one write (PR #3).

- Fix errors being silently swallowed in thirteen places. Exceptions were
  caught but not logged, making troubleshooting almost impossible.
  Introduced a logger in `~/.jarvis/logs/jarvis.log` and printing errors out
  now to help troubleshooting (PR #1).

- Fix a stale database index reported as index corruption. This used to tell 
  the user to rebuild the whole database when in actual fact an `index-vault`
  to update it is all that is needed (PR #1). 

- Fix `kb reindex` could not run on a database store that is too corrupt to 
  read. New `kb reindex --from-storage` was introduced to fix corrupt HNSW index
  by using the chunked text (either full doc or LLM summary) stored in sqlite.
  That way, the rechunking or the expensive LLM summary doesn't need to be
  repeated when reindexing (PR #1).

- Fix `kb doctor` died without output instead of diagnosing when the index was badly
  corrupt (PR #1). 
