"""Pick the Qasper test papers and questions used by the chunking benchmark.

Writes data/selection.json: one entry per paper with its arXiv id, title and
usable questions. A question is usable when at least one annotator marked it
answerable and cited text evidence (not only a figure or table).
"""
import json, os, random, sys
from pathlib import Path
import pyarrow.parquet as pq

# Downloads, converted Markdown, temporary indexes and new results go in this work folder,
# outside the repository. Set CHUNK_BENCH_DIR to put it somewhere else.
BASE = Path(os.environ.get("CHUNK_BENCH_DIR", Path.home() / "jarvis-chunk-benchmark"))
N_PAPERS = int(sys.argv[1]) if len(sys.argv) > 1 else 250

rows = pq.read_table(BASE / "data/qasper/test/0000.parquet").to_pylist()
papers = []
n_q_total = n_q_unans = n_q_float = 0
for row in rows:
    qas = row["qas"]
    questions = []
    for i, question in enumerate(qas["question"]):
        n_q_total += 1
        evidence_sets = []
        any_answerable = False
        for ans in qas["answers"][i]["answer"]:
            if ans["unanswerable"]:
                continue
            any_answerable = True
            text_ev = [e for e in ans["evidence"] if e.strip() and not e.startswith("FLOAT SELECTED")]
            if text_ev:
                evidence_sets.append(text_ev)
        if not any_answerable:
            n_q_unans += 1
            continue
        if not evidence_sets:
            n_q_float += 1
            continue
        questions.append({"qid": qas["question_id"][i], "question": question, "evidence_sets": evidence_sets})
    if questions:
        papers.append({"id": row["id"], "title": row["title"], "questions": questions})

print(f"test split: {len(rows)} papers, {n_q_total} questions; {n_q_unans} unanswerable, "
      f"{n_q_float} with only figure/table evidence; {len(papers)} papers have usable questions")
random.Random(13).shuffle(papers)
chosen = sorted(papers[:N_PAPERS], key=lambda p: p["id"])
print(f"chosen {len(chosen)} papers with {sum(len(p['questions']) for p in chosen)} questions")
(BASE / "data/selection.json").write_text(json.dumps(chosen, indent=1))
