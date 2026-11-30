#!/usr/bin/env bash
# Runs the realistic-search benchmark from the blog post: what to put in front of each chunk, tested on
# LitSearch (literature searches written by researchers), Qasper, SciFact and NFCorpus.
#
# Usage, from the repository root:
#     bash docs/blog/posts/chunking-benchmark/realistic/run_all.sh
#
# It needs the Qasper papers from the main chunking benchmark first, so run
# docs/blog/posts/chunking-benchmark/run_all.sh before this (at least its download and conversion steps).
#
# Everything this downloads or makes goes in a work folder outside the repository:
# ~/jarvis-realistic-benchmark by default, or wherever REALISTIC_BENCH_DIR points.
# That includes 1,000 arXiv PDFs (about 1.6 GB), which take about 80 minutes to download,
# because arXiv asks scripts to wait between requests. The benchmark itself takes about 1.5 hours on a laptop GPU,
# and stops after 10 hours whatever happens.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
scripts="$here/scripts"
export REALISTIC_BENCH_DIR="${REALISTIC_BENCH_DIR:-$HOME/jarvis-realistic-benchmark}"
work="$REALISTIC_BENCH_DIR"
mkdir -p "$work/data" "$work/downloads" "$work/results" "$work/logs" "$work/md" "$work/tmp"
echo "work folder: $work"

# 1. Download the LitSearch queries and the corpus they search.
uv run --with huggingface-hub hf download princeton-nlp/LitSearch --repo-type dataset --local-dir "$work/downloads/hf"

# 2. Find which corpus papers are on arXiv, so their PDFs can be downloaded.
uv run --with pyarrow python -I "$scripts/litsearch_ids.py" "$work"

# 3. Choose the queries and a library of 1,000 papers: every target paper, plus distractors (fixed seed).
uv run --with pyarrow python -I "$scripts/litsearch_select.py" "$work" 1000

# 4. Download the library's PDFs and their titles and authors from arXiv.
uv run python -I "$scripts/litsearch_download.py" "$work"

# 5. Convert the PDFs, run every variant on every dataset, and write results/summary.txt.
uv run python -I "$scripts/run_phase2.py"
cat "$work/results/summary.txt"
