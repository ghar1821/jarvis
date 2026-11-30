"""Convert every downloaded PDF to Markdown once and cache it, timing each conversion.

Usage: python convert.py MODE
  layout  jarvis's own pdf_to_markdown() (pymupdf4llm with its layout model, the default)
  nohf    pymupdf4llm layout mode with page headers and footers left out
  legacy  pymupdf4llm without the layout model (its older rule-based mode)
Writes md/<MODE>/<arxiv id>.md and results/convert_<MODE>.json (seconds and pages per paper).
"""
import json, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set CHUNK_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
mode = sys.argv[1]
import pymupdf, pymupdf4llm
from jarvis.kb.convert import pdf_to_markdown

if mode == "legacy":
    pymupdf4llm.use_layout(False)

out_dir = BASE / "md" / mode
out_dir.mkdir(parents=True, exist_ok=True)
timings = {}
for pdf in sorted((BASE / "pdfs").glob("*.pdf")):
    aid = pdf.stem
    start = time.perf_counter()
    try:
        if mode == "layout":
            md = pdf_to_markdown(pdf)
        elif mode == "nohf":
            md = pymupdf4llm.to_markdown(str(pdf), header=False, footer=False)
        else:
            md = pymupdf4llm.to_markdown(str(pdf))
    except Exception as exc:
        print("failed", aid, exc, flush=True)
        continue
    seconds = time.perf_counter() - start
    with pymupdf.open(pdf) as doc:
        pages = doc.page_count
    timings[aid] = {"seconds": seconds, "pages": pages, "chars": len(md)}
    (out_dir / f"{aid}.md").write_text(md)
total = sum(t["seconds"] for t in timings.values())
pages = sum(t["pages"] for t in timings.values())
print(f"{mode}: {len(timings)} PDFs, {pages} pages, {total:.0f} s total, {total / pages:.3f} s per page")
(BASE / "results" / f"convert_{mode}.json").write_text(json.dumps(timings, indent=1))
