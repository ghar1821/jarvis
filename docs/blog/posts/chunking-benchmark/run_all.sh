#!/usr/bin/env bash
# Runs the whole PDF chunking benchmark from the blog post, step by step.
#
# Usage, from the repository root:
#     bash docs/blog/posts/chunking-benchmark/run_all.sh
#
# Everything the benchmark downloads or makes goes in a work folder outside the repository:
# ~/jarvis-chunk-benchmark by default, or wherever CHUNK_BENCH_DIR points.
# That includes about 260 arXiv PDFs (roughly 300 MB), their Markdown, temporary indexes and results.
#
# Downloading the PDFs takes about 20 minutes, because arXiv asks scripts to wait between requests.
# The benchmark runs take about 2.5 hours on a laptop GPU.
# The GPU jobs run one after another on purpose, so they don't slow each other down and spoil the timings.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
scripts="$here/scripts"
export CHUNK_BENCH_DIR="${CHUNK_BENCH_DIR:-$HOME/jarvis-chunk-benchmark}"
work="$CHUNK_BENCH_DIR"
mkdir -p "$work/data" "$work/pdfs" "$work/results" "$work/tmp"
echo "work folder: $work"

# The lists of papers used for the Docling comparison and for picking semantic-chunking thresholds.
cp "$here/data/docling40.txt" "$here/data/pilot20.txt" "$work/data/"

# 1. Download Qasper's test split.
# Qasper's main branch needs a loading script that new versions of `datasets` refuse to run,
# so this takes the Parquet copy that Hugging Face keeps on another branch.
uv run --with huggingface-hub hf download allenai/qasper --repo-type dataset \
  --revision refs/convert/parquet --include "qasper/test/*" --local-dir "$work/data"

# 2. Pick 260 papers and their usable questions, with a fixed random seed.
uv run --with pyarrow python -I "$scripts/prep.py" 260

# 3. Download the PDFs and the titles and authors from arXiv.
uv run python -I "$scripts/download.py"

# 4. Convert every PDF to Markdown once, in three ways:
#    jarvis's own conversion, the same without page headers and footers,
#    and pymupdf4llm's older mode without its layout model.
for mode in layout nohf legacy; do
  uv run python -I "$scripts/convert.py" "$mode"
done

# 5. Run the chunking strategies on the jarvis conversion.
uv run --with chonkie==1.7.0 python -I "$scripts/bench.py" --md layout --name main --strategies \
  jarvis_256,noprefix_256,titleonly_256,crumbonly_256,jarvis_128,jarvis_512,jarvis_1024,jarvis_256_ov0,noheadings_256,norefs_256,sentence_256,small2big_128_512,late_256,semantic_t25,semantic_t60

# 6. The combinations, run in a second session with an improved References detector.
uv run python -I "$scripts/bench.py" --md layout --name round2 --strategies \
  jarvis_256,noprefix_256,titleonly_256,crumbonly_256,norefs_256,noprefix_norefs_256,noprefix_512

# 7. The current method and "no prefix" on the two other conversions.
uv run python -I "$scripts/bench.py" --md nohf --name parser_nohf --strategies jarvis_256,noprefix_256
uv run python -I "$scripts/bench.py" --md legacy --name parser_legacy --strategies jarvis_256,noprefix_256

# 8. Docling on 40 papers: convert, then run the same methods and Docling's own chunker.
uv run --with docling==2.150.1 python -I "$scripts/docling_convert.py" "$work/data/docling40.txt"
uv run python -I "$scripts/bench.py" --md docling --papers "$work/data/docling40.txt" --name docling_subset \
  --strategies jarvis_256,noprefix_256,docling_hybrid
uv run python -I "$scripts/bench.py" --md layout --papers "$work/data/docling40.txt" --name docling_subset_pymupdf \
  --strategies jarvis_256,noprefix_norefs_256

# 9. Print the tables, with each strategy compared to the current method.
uv run python -I "$scripts/summarise.py" jarvis_256 "$work/results/main.json" > "$work/results/summary_main.txt"
uv run python -I "$scripts/summarise.py" jarvis_256 "$work/results/round2.json" \
  "$work/results/parser_nohf.json" "$work/results/parser_legacy.json" > "$work/results/summary_round2_parsers.txt"
cat "$work/results/summary_main.txt" "$work/results/summary_round2_parsers.txt"
