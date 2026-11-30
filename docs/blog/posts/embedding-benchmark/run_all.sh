#!/usr/bin/env bash
# Runs the whole benchmark from the blog post, one job at a time, then prints the tables.
#
# The jobs run one after another on purpose.
# They share the GPU, so running two at once would slow both and spoil the timings.
#
# Usage, from the repository root:
#     bash docs/blog/posts/embedding-benchmark/run_all.sh [output folder]
#
# The output folder defaults to bench-results/ in the current folder.
# A job whose result file already exists is skipped, so an interrupted run can be resumed.
# The full sweep downloads about 4 GB of models and takes a few hours on a laptop GPU.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-bench-results}"
mkdir -p "$out"

# Runs one benchmark job unless its result file is already there.
# The first argument names the job; the rest go to benchmark.py or scale.py.
run() {
  local name=$1 script=$2
  shift 2
  if [[ -f "$out/$name.json" ]]; then
    echo "skipping $name: $out/$name.json already exists"
    return
  fi
  echo "running $name ($(date +%H:%M))"
  uv run --with datasets --with rank-bm25 python "$here/$script" "$@" --out "$out/$name.json" > "$out/$name.log" 2>&1
}

embedding_models=(
  BAAI/bge-small-en-v1.5
  BAAI/bge-base-en-v1.5
  ibm-granite/granite-embedding-small-english-r2
  ibm-granite/granite-embedding-english-r2
  Qwen/Qwen3-Embedding-0.6B
)

# 1. Every embedding model, each with dense and hybrid search, with and without the MiniLM re-ranker.
for model in "${embedding_models[@]}"; do
  for dataset in scifact nfcorpus; do
    run "v2_${dataset}_${model#*/}_tokens256" benchmark.py --dataset "$dataset" --embed-model "$model" --variants all
  done
done

# 2. Every re-ranker on top of the two Granite models, with dense search.
rerankers="dense:off"
for reranker in cross-encoder/ms-marco-MiniLM-L6-v2 cross-encoder/ms-marco-MiniLM-L12-v2 \
                BAAI/bge-reranker-base Alibaba-NLP/gte-reranker-modernbert-base \
                BAAI/bge-reranker-v2-m3 mixedbread-ai/mxbai-rerank-base-v1; do
  rerankers="$rerankers,dense:$reranker"
done
for model in ibm-granite/granite-embedding-small-english-r2 ibm-granite/granite-embedding-english-r2; do
  for dataset in scifact nfcorpus; do
    run "rr_${dataset}_${model#*/}" benchmark.py --dataset "$dataset" --embed-model "$model" --variants "$rerankers"
  done
done

# 3. Search time on an index of 30,000 chunks, about the size of 1,000 papers.
for model in "${embedding_models[@]}"; do
  run "scale30k_${model#*/}" scale.py --embed-model "$model" --size 30000
done

uv run python "$here/summarise.py" "$out"
