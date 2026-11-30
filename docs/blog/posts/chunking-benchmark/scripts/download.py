"""Download the chosen papers' PDFs and arXiv metadata from export.arxiv.org.

Waits 3.5 seconds between requests and sends a generic User-Agent.
PDFs go to pdfs/<arxiv id>.pdf; titles and authors go to data/arxiv_meta.json.
"""
import json, os, time, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set CHUNK_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
UA = {"User-Agent": "chunk-benchmark/0.1 (research script)"}
papers = json.loads((BASE / "data/selection.json").read_text())
ids = [p["id"] for p in papers]

def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

meta_path = BASE / "data/arxiv_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
ns = {"a": "http://www.w3.org/2005/Atom"}
todo = [i for i in ids if i not in meta]
for start in range(0, len(todo), 100):
    batch = todo[start:start + 100]
    xml = fetch("https://export.arxiv.org/api/query?max_results=200&id_list=" + ",".join(batch))
    for entry in ET.fromstring(xml).findall("a:entry", ns):
        aid = entry.find("a:id", ns).text.rsplit("/abs/", 1)[1].rsplit("v", 1)[0]
        meta[aid] = {"title": " ".join(entry.find("a:title", ns).text.split()),
                     "authors": ", ".join(a.find("a:name", ns).text for a in entry.findall("a:author", ns))}
    meta_path.write_text(json.dumps(meta, indent=1))
    time.sleep(3.5)
print(f"metadata for {len(meta)} of {len(ids)} papers")

failed = []
for n, aid in enumerate(ids):
    out = BASE / "pdfs" / f"{aid}.pdf"
    if out.exists() and out.stat().st_size > 10000:
        continue
    try:
        data = fetch(f"https://export.arxiv.org/pdf/{aid}")
        if not data.startswith(b"%PDF"):
            raise ValueError("response is not a PDF")
        out.write_bytes(data)
    except Exception as exc:
        failed.append(aid)
        print("failed", aid, exc, flush=True)
    if n % 20 == 0:
        print(n, aid, flush=True)
    time.sleep(3.5)
print("failed:", failed)
