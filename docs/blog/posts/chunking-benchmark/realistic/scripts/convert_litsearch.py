"""Convert the LitSearch library's PDFs to Markdown with jarvis's own pdf_to_markdown(), once, and cache the result.

Each PDF is converted in
its own short-lived Python process, several at a time. A process that runs
past the per-file time limit is killed and the PDF is logged as failed, so
one bad file cannot stall the run.

Writes:
1. md/litsearch/<file stem>.md, the Markdown as jarvis would index it
   (before any reference removal, which the benchmark does itself).
2. results/convert_litsearch.json: seconds, pages and characters per PDF, and failures.
Re-running skips PDFs whose Markdown is already cached.

Usage: python -I convert_litsearch.py [WORKERS] [SECONDS_PER_FILE]
"""
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set REALISTIC_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("REALISTIC_BENCH_DIR", Path.home() / "jarvis-realistic-benchmark"))
OUT_DIR = BASE / "md/litsearch"


def convert_one(pdf: Path) -> None:
    """Convert one PDF (run in a child process) and print its timing as one JSON line."""
    warnings.filterwarnings("ignore")
    import pymupdf
    from jarvis.kb.convert import pdf_to_markdown

    start = time.perf_counter()
    markdown = pdf_to_markdown(pdf)
    seconds = time.perf_counter() - start
    with pymupdf.open(pdf) as doc:
        pages = doc.page_count
    (OUT_DIR / f"{pdf.stem}.md").write_text(markdown)
    print(json.dumps({"seconds": seconds, "pages": pages, "chars": len(markdown)}))


def run_child(stem: str, per_file_limit: int) -> tuple[str, dict]:
    """Convert one PDF in a child process. Returns its timing, or {"error": reason}."""
    pdf = BASE / "downloads/pdfs" / f"{stem}.pdf"
    try:
        done = subprocess.run([sys.executable, "-I", __file__, "--one", str(pdf)],
                              capture_output=True, text=True, timeout=per_file_limit)
    except subprocess.TimeoutExpired:
        return stem, {"error": f"conversion took longer than {per_file_limit} s, so it was stopped"}
    if done.returncode != 0:
        last_line = (done.stderr.strip().splitlines() or ["no error output"])[-1]
        return stem, {"error": f"conversion failed: {last_line}"}
    return stem, json.loads(done.stdout.strip().splitlines()[-1])


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    per_file_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    library = json.loads((BASE / "data/litsearch_library.json").read_text())["papers"]
    stems = [p["arxiv"].replace("/", "_") for p in library]
    results_path = BASE / "results/convert_litsearch.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"papers": {}, "failures": {}}
    todo = [s for s in stems if not (OUT_DIR / f"{s}.md").exists()]
    print(f"{len(stems)} PDFs in the library, {len(todo)} still to convert, {workers} at a time", flush=True)

    started = time.time()
    with ThreadPoolExecutor(workers) as executor:
        futures = [executor.submit(run_child, stem, per_file_limit) for stem in todo]
        for done, future in enumerate(as_completed(futures), 1):
            stem, result = future.result()
            if "error" in result:
                results["failures"][stem] = result["error"]
                print(f"failed {stem}: {result['error']}", flush=True)
            else:
                results["papers"][stem] = result
            if done % 50 == 0:
                results_path.write_text(json.dumps(results, indent=1))
                print(f"{done} of {len(todo)} done in {time.time() - started:.0f} s", flush=True)
    results_path.write_text(json.dumps(results, indent=1))
    total = sum(r["seconds"] for r in results["papers"].values())
    pages = sum(r["pages"] for r in results["papers"].values())
    print(f"done: {len(results['papers'])} converted, {len(results['failures'])} failed, {pages} pages, "
          f"{total:.0f} s of conversion ({total / max(pages, 1):.3f} s per page), "
          f"{time.time() - started:.0f} s wall clock", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        convert_one(Path(sys.argv[2]))
    else:
        main()
