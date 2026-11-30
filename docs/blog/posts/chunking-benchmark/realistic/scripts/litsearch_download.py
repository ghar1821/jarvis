"""Download the LitSearch library's arXiv metadata and PDFs from export.arxiv.org.

Works through data/litsearch_selection.json: all target papers first, then the
distractors in their listed order, until the library holds LIBRARY_SIZE PDFs.
A failed download is logged and the next distractor takes its place.

Sends a generic User-Agent and waits 3.5 seconds between requests.
Writes:
1. downloads/pdfs/<arXiv id with "/" replaced by "_">.pdf
2. data/litsearch_arxiv_meta.json: {arXiv id: {title, authors, abstract, published}}
3. data/litsearch_library.json: the papers that made it in, with failures listed.
Re-running skips what is already on disk.

Usage: python -I litsearch_download.py WORK_DIR
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

base = Path(sys.argv[1])
USER_AGENT = {"User-Agent": "retrieval-benchmark/0.1 (research script)"}
PAUSE_SECONDS = 3.5
ATOM = {"a": "http://www.w3.org/2005/Atom"}

selection = json.loads((base / "data/litsearch_selection.json").read_text())
library_size = selection["library_size"]
pdf_dir = base / "downloads/pdfs"
pdf_dir.mkdir(parents=True, exist_ok=True)
meta_path = base / "data/litsearch_arxiv_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}


def pdf_path(arxiv_id: str) -> Path:
    return pdf_dir / f"{arxiv_id.replace('/', '_')}.pdf"


def fetch(url: str) -> bytes:
    """GET a URL, retrying twice after a pause when arXiv says it is busy."""
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers=USER_AGENT)
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < 2:
                print(f"arXiv answered {exc.code}; waiting 60 s before retrying {url}", flush=True)
                time.sleep(60)
                continue
            raise
    raise RuntimeError("unreachable")


def fetch_metadata(arxiv_ids: list[str]) -> None:
    """Fill meta for these ids from the arXiv API, 100 per request."""
    todo = [i for i in arxiv_ids if i not in meta]
    for start in range(0, len(todo), 100):
        batch = todo[start:start + 100]
        xml = fetch("https://export.arxiv.org/api/query?max_results=200&id_list=" + ",".join(batch))
        for entry in ET.fromstring(xml).findall("a:entry", ATOM):
            entry_id = entry.find("a:id", ATOM)
            title = entry.find("a:title", ATOM)
            if entry_id is None or title is None or "/abs/" not in entry_id.text:
                continue
            arxiv_id = re.sub(r"v\d+$", "", entry_id.text.split("/abs/", 1)[1])
            summary = entry.find("a:summary", ATOM)
            published = entry.find("a:published", ATOM)
            meta[arxiv_id] = {
                "title": " ".join(title.text.split()),
                "authors": ", ".join(" ".join(a.find("a:name", ATOM).text.split())
                                     for a in entry.findall("a:author", ATOM)),
                "abstract": " ".join((summary.text or "").split()) if summary is not None else "",
                "published": published.text if published is not None else "",
            }
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"metadata: {len(meta)} papers so far", flush=True)
        time.sleep(PAUSE_SECONDS)


def download_pdf(arxiv_id: str) -> str:
    """Download one PDF. Returns "" on success or a reason for the failure."""
    out = pdf_path(arxiv_id)
    if out.exists() and out.stat().st_size > 10_000:
        return ""
    if arxiv_id not in meta:
        return "no arXiv metadata (the API did not return this id)"
    try:
        data = fetch(f"https://export.arxiv.org/pdf/{arxiv_id}")
    except Exception as exc:
        time.sleep(PAUSE_SECONDS)
        return f"download failed: {exc}"
    time.sleep(PAUSE_SECONDS)
    if not data.startswith(b"%PDF"):
        return f"the response is not a PDF (it starts with {data[:20]!r})"
    out.write_bytes(data)
    return ""


targets = [t["arxiv"] for t in selection["targets"]]
distractors = [d["arxiv"] for d in selection["distractors"]]
started = time.time()

# Metadata for the targets and a first slice of distractors, then more as needed.
fetch_metadata(targets + distractors[:700])

library, failures = [], {}
for arxiv_id in targets:
    reason = download_pdf(arxiv_id)
    if reason:
        failures[arxiv_id] = reason
        print(f"target {arxiv_id}: {reason}", flush=True)
    else:
        library.append({"arxiv": arxiv_id, "role": "target"})
    if len(library) % 50 == 0:
        print(f"{len(library)} PDFs in the library after {time.time() - started:.0f} s", flush=True)

next_distractor = 0
while len(library) < library_size and next_distractor < len(distractors):
    arxiv_id = distractors[next_distractor]
    next_distractor += 1
    if arxiv_id not in meta:
        fetch_metadata(distractors[next_distractor - 1:next_distractor + 199])
    reason = download_pdf(arxiv_id)
    if reason:
        failures[arxiv_id] = reason
        print(f"distractor {arxiv_id}: {reason}", flush=True)
    else:
        library.append({"arxiv": arxiv_id, "role": "distractor"})
    if len(library) % 50 == 0:
        print(f"{len(library)} PDFs in the library after {time.time() - started:.0f} s", flush=True)
    # Save progress now and then, so an interrupted run still leaves a usable list.
    if next_distractor % 25 == 0:
        (base / "data/litsearch_library.json").write_text(json.dumps({"papers": library, "failures": failures}, indent=1))

(base / "data/litsearch_library.json").write_text(json.dumps({"papers": library, "failures": failures}, indent=1))
print(f"done: {len(library)} PDFs ({sum(p['role'] == 'target' for p in library)} targets), "
      f"{len(failures)} failures, {time.time() - started:.0f} s", flush=True)
