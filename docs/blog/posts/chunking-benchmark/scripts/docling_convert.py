"""Convert a subset of PDFs with Docling, and chunk them with Docling's HybridChunker.

Usage: python docling_convert.py IDS_FILE
OCR is off (arXiv PDFs have a text layer); table structure recognition is on.
Writes md/docling/<id>.md, md/docling_chunks/<id>.json (HybridChunker chunks, 256
Granite tokens), and results/convert_docling.json (seconds and pages per paper).
"""
import json, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set CHUNK_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
ids = Path(sys.argv[1]).read_text().split()

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained("ibm-granite/granite-embedding-small-english-r2"), max_tokens=256)
chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

(BASE / "md/docling").mkdir(parents=True, exist_ok=True)
(BASE / "md/docling_chunks").mkdir(parents=True, exist_ok=True)
timings = {}
# The first conversion loads the models; convert one paper untimed first.
converter.convert(str(BASE / "pdfs" / f"{ids[0]}.pdf"))
for aid in ids:
    pdf = BASE / "pdfs" / f"{aid}.pdf"
    start = time.perf_counter()
    try:
        result = converter.convert(str(pdf))
    except Exception as exc:
        print("failed", aid, exc, flush=True)
        continue
    seconds = time.perf_counter() - start
    doc = result.document
    md = doc.export_to_markdown()
    t1 = time.perf_counter()
    chunks = [{"text": c.text, "headings": (c.meta.headings or []), "contextualized": chunker.contextualize(c)}
              for c in chunker.chunk(doc)]
    chunk_seconds = time.perf_counter() - t1
    timings[aid] = {"seconds": seconds, "chunk_seconds": chunk_seconds, "pages": len(result.pages), "chars": len(md)}
    (BASE / "md/docling" / f"{aid}.md").write_text(md)
    (BASE / "md/docling_chunks" / f"{aid}.json").write_text(json.dumps(chunks))
    print(aid, f"{seconds:.1f}s", len(result.pages), "pages", len(chunks), "chunks", flush=True)
total = sum(t["seconds"] for t in timings.values()); pages = sum(t["pages"] for t in timings.values())
print(f"docling: {len(timings)} PDFs, {pages} pages, {total:.0f} s, {total / pages:.2f} s per page")
(BASE / "results/convert_docling.json").write_text(json.dumps(timings, indent=1))
