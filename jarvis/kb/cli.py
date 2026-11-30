"""
kb — the jarvis command line.

The index mirrors two folders you manage yourself: your Obsidian vault and
your papers folder. There is no add or remove command: save a file there to
add it, delete the file to remove it. `kb serve` syncs both folders when it
starts and every `sync_minutes` after that. MCP clients reach the index
through jarvis-mcp, which they start themselves.

Subcommands:
  serve     Run the index server and keep it in sync (leave running)
  rebuild   Recreate the whole index from the two folders
  doctor    Check that everything works: kb serve, the last sync, the index,
            and frontmatter keys that look like typos

Examples:
  uv run kb serve
  uv run kb doctor
"""

import argparse
import sys

from jarvis.core.errors import ConfigError
from jarvis.kb.store import allow_direct_index_access


# ── Rebuild ───────────────────────────────────────────────────────────────────


def _print_counts(counts: dict[str, int]) -> None:
    print(
        f"  notes:  +{counts['notes_added']} new, ~{counts['notes_updated']} changed, "
        f"-{counts['notes_deleted']} removed\n"
        f"  papers: +{counts['papers_added']} new, ~{counts['papers_updated']} changed, "
        f"→{counts['papers_moved']} moved, -{counts['papers_deleted']} removed"
    )


def cmd_rebuild() -> None:
    """Rebuild from files after a confirmation that says exactly what is lost."""
    from jarvis.core.config import get_config
    from .mirror import rebuild_index

    cfg = get_config()
    print(
        "This rebuilds the index from scratch, from:\n"
        f"  vault:  {cfg.vault_path}  (every .md file in it)\n"
        f"  papers: {cfg.papers_dir or '— none (no papers_dir set)'}\n"
        "Only the index changes; no file anywhere is touched."
    )
    if input("Rebuild? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return
    counts = rebuild_index(cfg)
    print("Done:")
    _print_counts(counts)
    print(
        "\nThe rebuilt index is a new collection, so restart `kb serve` (if it is\n"
        "running) and your MCP client before using them."
    )


# ── Doctor ────────────────────────────────────────────────────────────────────

# Everything that touches the vector index runs here, in a child process.
# Reading a damaged index does not raise — it terminates the process by signal
# (SIGBUS from a corrupt HNSW header, SIGSEGV from a bad pointer), which no
# Python handler can intercept. Running it in a child is what turns "the
# command vanished with no output" into a diagnosis the user can act on.
_DOCTOR_PROBE = """
import json
from jarvis.core.config import get_config
from jarvis.core.errors import RAGError
from jarvis.kb.store import (
    _server_client, allow_direct_index_access, count, count_unique_documents, custom_key_notes,
    get_store, search,
)

result = {"opened": False, "count": None, "papers": None, "notes": None, "lone_keys": {},
          "search_ok": None, "error": None, "via_server": None}
try:
    try:
        _server_client(get_config().server_port)
        result["via_server"] = True
    except Exception:
        result["via_server"] = False
    # Doctor has to work when the server is the broken thing.
    allow_direct_index_access()
    store = get_store()
    result["opened"] = True
    result["count"] = count(store)
    if result["count"]:
        result["papers"] = count_unique_documents("paper", "source", store)
        result["notes"] = count_unique_documents("note", "file_path", store)
        result["lone_keys"] = {key: paths[0] for key, paths in custom_key_notes(store).items()
                               if len(paths) == 1}
        try:
            search("diagnostic probe query", n_results=1, store=store, rerank=False)
            result["search_ok"] = True
        except RAGError as exc:
            result["search_ok"] = False
            result["error"] = str(exc)
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
print("DOCTOR_RESULT " + json.dumps(result))
"""

_INDEX_UNREADABLE = """\
✗ The vector index is damaged beyond reading.
  Probing it killed a child process outright (signal {signal}), which means the
  index file itself is unreadable — not a Python-level error that could be
  caught and reported.

  Nothing is lost: every entry comes from a file in your vault or papers
  folder. Recover with:
      uv run kb rebuild

  That builds a fresh index from the files and swaps it in, without ever
  reading the damaged one."""


def _run_doctor_probe() -> "dict | None":
    """Run the probe in a child. Returns its result, or None if the child died."""
    import json
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-c", _DOCTOR_PROBE], capture_output=True, text=True
    )
    for line in completed.stdout.splitlines():
        if line.startswith("DOCTOR_RESULT "):
            return json.loads(line[len("DOCTOR_RESULT "):])
    # No result line: the child died before it could report. A negative
    # returncode is the signal that killed it.
    print(f"   (probe exited with code {completed.returncode})", file=sys.stderr)
    if completed.stderr.strip():
        print("   " + completed.stderr.strip().splitlines()[-1], file=sys.stderr)
    return None


def cmd_doctor() -> None:
    """
    Check that everything works, and say what to do about anything that does not.

    In order: whether `kb serve` is running, how its last sync went, whether
    the index opens (which checks the version and the embedding model), how
    many papers, notes and chunks it holds, whether a real search works
    (which detects a corrupted index), and which custom frontmatter keys only
    one note uses, since that is what a typo looks like. Exits non-zero on
    any failure, so it can be used in scripts.
    """
    from .serve import LOG_DIR, last_sync

    print("Checking knowledge base...", flush=True)
    result = _run_doctor_probe()

    if result is None:
        print(_INDEX_UNREADABLE.format(signal="SIGBUS/SIGSEGV"), file=sys.stderr)
        sys.exit(1)

    # kb serve and its last sync.
    if result.get("via_server"):
        print("✓ kb serve is running (jarvis-mcp uses it)")
    elif result.get("via_server") is False:
        print("• kb serve is NOT running — checked the index files directly.\n"
              "  jarvis-mcp needs it: uv run kb serve")
    sync_ok, sync_line = last_sync()
    print(f"{'✓' if sync_ok else '✗'} {sync_line}")

    # The index itself.
    if not result["opened"]:
        print(f"✗ Failed to open store: {result['error']}", file=sys.stderr)
        sys.exit(1)
    print("✓ Store opened (built by this version, embedding model matches)")
    if not result["count"]:
        print("• The knowledge base is empty. Start `uv run kb serve`, which indexes\n"
              "  your folders when it starts, or run `uv run kb rebuild`.")
    else:
        print(f"✓ {result['papers']} papers · {result['notes']} notes · {result['count']} chunks")
        if result["search_ok"] is False:
            print(f"✗ Search failed:\n  {result['error']}", file=sys.stderr)
            sys.exit(1)
        print("✓ Search probe succeeded")

    # Frontmatter keys that only one note uses. jarvis enforces no vocabulary,
    # so a typo such as "stauts: rejected" becomes a key of its own, and the
    # note never matches a status filter.
    lone_keys = result.get("lone_keys") or {}
    if lone_keys:
        print("• Frontmatter keys used by only one note. Check for typos:")
        for key, path in sorted(lone_keys.items()):
            print(f"    {key.removeprefix('x_')}:  in {path}")

    print(f"\nLog: {LOG_DIR / 'serve.log'}")
    if not sync_ok:
        sys.exit(1)


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kb",
        description="jarvis: mirror your vault and papers into a searchable index for MCP clients.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    sub.add_parser("serve", help="Run the index server and keep it in sync (leave running)")
    sub.add_parser("rebuild", help="Recreate the whole index from the vault and papers folders")
    sub.add_parser("doctor", help="Check kb serve, the last sync, the index and frontmatter keys")

    args = parser.parse_args()

    if args.command == "serve":
        # Long-lived: it runs the server itself and must never fall back to
        # opening the index files directly.
        from .serve import serve

        serve()
        return

    # Every other command is one-shot: it does its work and exits. That is
    # what makes it safe to open the index files directly when the server is
    # not running — and it keeps `kb doctor` usable at exactly the moment the
    # server is the thing that is broken.
    allow_direct_index_access()

    dispatch = {
        "rebuild": cmd_rebuild,
        "doctor":  cmd_doctor,
    }
    try:
        dispatch[args.command]()
    except ConfigError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
