"""Count chunks per semantic-chunking threshold on a few papers, to match jarvis's 256-token chunk count."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
from bench import BASE, store_module, config_module, Config
config_module._config = Config(rag_dir=BASE / "tmp")
ids = (BASE / "data/pilot20.txt").read_text().split()[:6]
meta = json.loads((BASE / "data/arxiv_meta.json").read_text())
mds = [(BASE / "md/layout" / f"{i}.md").read_text() for i in ids]
print("jarvis_256", sum(len(bench.chunks_jarvis(md, "T")) for md in mds))
for th in [float(x) for x in sys.argv[1:]]:
    print(th, sum(len(bench.chunks_semantic(md, "T", th)) for md in mds), flush=True)
