#!/usr/bin/env bash
# Runs the second round of the embedding model benchmark from the blog post, one job at a time, then prints the tables.
#
# It uses the same scripts as the first round: benchmark.py and scale.py in this folder.
# The jobs run one after another on purpose: they share the GPU, so running two at once spoils the timings.
#
# Usage, from the repository root:
#     bash docs/blog/posts/embedding-benchmark/run_round2.sh [output folder]
#
# The output folder defaults to bench-results-more/ in the current folder.
# A job whose result file already exists is skipped, so an interrupted run can be resumed.
# The models add up to about 8 GB of downloads, and the runs take about two hours on a laptop GPU.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
harness="$here"
out="${1:-bench-results-more}"
mkdir -p "$out"

# Runs one job unless its result file already exists.
# The first argument names the job; the second is the script; the rest are passed to it.
run() {
  local name=$1 script=$2
  shift 2
  if [[ -f "$out/$name.json" ]]; then
    echo "skipping $name: $out/$name.json already exists"
    return
  fi
  echo "running $name ($(date +%H:%M))"
  uv run --with datasets --with rank-bm25 python "$harness/$script" "$@" --out "$out/$name.json" > "$out/$name.log" 2>&1
}

# A check that this machine reproduces the earlier score for jarvis's current default (SciFact nDCG@10 0.7426).
run sanity_scifact_granite-small benchmark.py --dataset scifact \
  --embed-model ibm-granite/granite-embedding-small-english-r2 --variants dense:off

for dataset in scifact nfcorpus; do
  # Models with no special prompts, or whose query prompt benchmark.py picks up from the model itself.
  run "${dataset}_mdbr-leaf-ir" benchmark.py --dataset $dataset --embed-model MongoDB/mdbr-leaf-ir --variants dense:off
  run "${dataset}_granite-97m-multilingual-r2" benchmark.py --dataset $dataset --embed-model ibm-granite/granite-embedding-97m-multilingual-r2 --variants dense:off
  run "${dataset}_granite-311m-multilingual-r2" benchmark.py --dataset $dataset --embed-model ibm-granite/granite-embedding-311m-multilingual-r2 --variants dense:off
  run "${dataset}_gte-modernbert-base" benchmark.py --dataset $dataset --embed-model Alibaba-NLP/gte-modernbert-base --variants dense:off
  run "${dataset}_arctic-embed-m-v1.5" benchmark.py --dataset $dataset --embed-model Snowflake/snowflake-arctic-embed-m-v1.5 --variants dense:off
  run "${dataset}_arctic-embed-l-v2.0" benchmark.py --dataset $dataset --embed-model Snowflake/snowflake-arctic-embed-l-v2.0 --variants dense:off
  run "${dataset}_mxbai-embed-large-v1" benchmark.py --dataset $dataset --embed-model mixedbread-ai/mxbai-embed-large-v1 --variants dense:off
  run "${dataset}_bge-m3" benchmark.py --dataset $dataset --embed-model BAAI/bge-m3 --variants dense:off

  # Models that also define a document prompt: once as jarvis runs them today (query prompt only), once with both.
  run "${dataset}_DenseOn_queryonly" benchmark.py --dataset $dataset --embed-model lightonai/DenseOn --variants dense:off
  run "${dataset}_DenseOn_withdoc" benchmark.py --dataset $dataset --embed-model lightonai/DenseOn --variants dense:off \
    --document-prefix "document: "
  run "${dataset}_modernbert-embed-base_queryonly" benchmark.py --dataset $dataset --embed-model nomic-ai/modernbert-embed-base \
    --variants dense:off --query-prefix "search_query: "
  run "${dataset}_modernbert-embed-base_withdoc" benchmark.py --dataset $dataset --embed-model nomic-ai/modernbert-embed-base \
    --variants dense:off --query-prefix "search_query: " --document-prefix "search_document: "
done

# Search time on an index of 30,000 chunks, for the two models that scored at least as well as the default.
run scale30k_DenseOn scale.py --embed-model lightonai/DenseOn --size 30000
run scale30k_mxbai-embed-large-v1 scale.py --embed-model mixedbread-ai/mxbai-embed-large-v1 --size 30000

uv run python "$here/table_round2.py" "$out"
uv run python "$here/compare_round2.py" "$out"
