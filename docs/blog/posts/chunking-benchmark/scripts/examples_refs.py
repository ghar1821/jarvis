"""Print questions where a references chunk ranks in the top 3 of a search scoped to the right paper (jarvis_256)."""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
from bench import BASE, store_module, config_module, Config, chromadb, looks_like_references
from langchain_core.documents import Document

ids = (BASE / "data/docling40.txt").read_text().split()[:30]
sel = [p for p in json.loads((BASE / "data/selection.json").read_text()) if p["id"] in ids]
meta = json.loads((BASE / "data/arxiv_meta.json").read_text())
tmp = tempfile.mkdtemp(dir=BASE / "tmp")
config_module._config = Config(rag_dir=Path(tmp))
client = chromadb.PersistentClient(path=tmp, settings=store_module._chroma_settings())
store = store_module.open_collection(client, "examples")
for p in sel:
    m = meta[p["id"]]
    md = (BASE / "md/layout" / f"{p['id']}.md").read_text()
    docs = store_module.build_text_documents(md, "paper", p["id"], embed_header=f"{m['title']} — {m['authors']}")
    store_module.commit_documents(docs, store=store)
shown = 0
for p in sel:
    for q in p["questions"]:
        hits = store_module.search(q["question"], n_results=3, store=store, rerank=False, fields={"source": p["id"]})
        for rank, d in enumerate(hits, 1):
            if looks_like_references(d.metadata["section"], d.page_content) and shown < 5:
                shown += 1
                print(f"\n{p['id']} Q: {q['question']}\n rank {rank}, section {d.metadata['section']!r}\n {d.page_content[:350]!r}")
                break
