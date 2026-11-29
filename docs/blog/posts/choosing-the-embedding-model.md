---
date: 2026-11-29
categories:
  - Design decisions
---

# Choosing the embedding model

jarvis now embeds notes and papers with **IBM's Granite small R2**
(`ibm-granite/granite-embedding-small-english-r2`) and searches with plain
dense search: no keyword search and no re-ranker. On two public benchmarks
of scientific papers, this finds the right papers more often than the old
setup did, and each search is about ten times faster. This post describes
how the setup was chosen, shows every result, and explains how to rerun
the benchmark yourself.

<!-- more -->

## What was wrong with the old setup

Before this change, every search did three things:

1. Found the chunks closest in meaning to the question, using the
   embedding model `BAAI/bge-small-en-v1.5`.
2. Ran a keyword search as well, and merged the two lists. This was meant
   to catch exact words, such as acronyms and author names.
3. Passed the top 25 results to a second model, a re-ranker, which scored
   them again and put them in a new order.

This had four problems.

**The embedding model was picked for being cheap, not good.** Newer models
of about the same size find the right papers more often.

**The keyword search got slower as the library grew.** On every search, it
loaded every chunk in the library and rebuilt its keyword index from
scratch. With 5,000 chunks, a search took about a quarter of a second. With
32,000 chunks, about 1,000 papers, it took a second and a half. Beyond that,
search crashed.

**The extra steps cost time but did not improve results.** As the results
below show, with a good embedding model, keyword search and the re-ranker
both made results slightly worse. They also made each search up to ten
times slower.

**Some text could never be found.** jarvis splits each document into
chunks, and the model can only read so much of a chunk. It skips the rest
without saying so. The old code kept chunks short by counting letters.
That works for normal sentences, but the model doesn't measure length in
letters. A table or an equation full of numbers and symbols looks much
longer to the model than a sentence with the same number of letters. So
the end of those chunks was skipped, and nothing in it could be found by a
search. In one test, 52 chunks skipped end of their chunks this way.

Published leaderboards could not unniversally decide which model works best. They
disagree with each other, and they rarely say what hardware their benchmark
figures came from. So I measured jarvis's own search instead.

## How it was tested

The test used two datasets from [BEIR](https://github.com/beir-cellar/beir),
a standard set of retrieval benchmarks. Both are close to what jarvis users
search:

- **SciFact:** 300 scientific claims, searched against 5,183 paper abstracts.
- **NFCorpus:** 323 plain-language medical questions, searched against 3,633
  papers.

Each dataset lists which papers answer each query. The test ran the same
code jarvis runs on your library, not a simplified copy of it:

1. Every paper was split into chunks by the same code jarvis uses. That
   code uses two standard LangChain splitters. The first splits the text
   at its headings. The second splits long sections at blank lines, then
   at line breaks, then between words. jarvis also puts the paper's title
   in front of every chunk.
2. The chunks were saved to the index the same way jarvis saves them.
3. Every query went through the same search function jarvis uses.

One part of jarvis was left out. The datasets are plain text, not PDFs.
So the step that turns a PDF into text was skipped, and so were the
highlights and notes jarvis indexes from a PDF. The abstracts also have no
headings, so the heading split did nothing.

Each setup got two kinds of measure:

- **Quality:** mainly nDCG@10. It scores how near the top of the first 10
  results the right papers are. It runs from 0 (none of them) to 1 (all of
  them, in the best order). "Average" below is the mean over the two
  datasets.
- **Cost:** how long a search takes (p95, the time 95% of searches beat),
  how fast indexing runs, how much memory it uses and how big the download
  is.

The models ran on the GPU of a MacBook Pro with an M3 Max (Apple's Metal
backend). Other GPUs will give different absolute times, but the ranking of
the models should hold.

The rule for picking a winner was fixed before the results came in:

1. A search must stay under **0.5 seconds** (p95).
2. Among the setups that pass, take the **cheapest** one whose average
   score is within **0.01** of the best.

The second rule exists because a gain smaller than 0.01 is within the noise
of a 300-query benchmark. It is not worth paying for in indexing time.

## The pick

Granite small R2, dense search, no re-ranker, 256-token chunks was the best performer

| | Old setup | **New setup** |
|---|---|---|
| Embedding model | bge-small-en-v1.5 | **granite-embedding-small-english-r2** |
| Search | hybrid + MiniLM re-ranker | **dense only** |
| Chunks | 1,024 characters | **256 tokens** |
| SciFact nDCG@10 | 0.689 | **0.743** |
| NFCorpus nDCG@10 | 0.329 | **0.336** |
| Average | 0.509 | **0.539** |
| Search time, p95 | 632 ms | **64 ms** |
| Indexing speed | 192 chunks/s | **155 chunks/s** |
| Model download | 135 MB | **99 MB** |

**Dense search** means searching by meaning. When jarvis indexes a
document, the embedding model turns each chunk into a long list of numbers
that sums up what the chunk is about. When you search, your question is
turned into a list of numbers the same way. jarvis then returns the chunks
whose numbers are closest to the question's. That way a chunk can match
even when it uses different words, such as "heart attack" for a question
about "myocardial infarction". "Dense only" means jarvis does nothing else:
no keyword search on top, and no second model re-ordering the results.

**Chunks** are the pieces jarvis cuts each document into before
embedding them. jarvis first splits a document at its headings, so a
chunk never mixes two sections. It then cuts each section into chunks of
at most 256 tokens. It makes each cut at a paragraph break where it can,
otherwise at a line break, otherwise between two words. Each chunk repeats
the last 32 tokens of the one before it, so a sentence on the boundary
isn't lost. Finally, the paper's title and the headings above the chunk
are put in front of it.

**A token** is the unit an embedding model reads text in. Before the model
sees any text, it breaks the text into tokens. A common word, such as
"cell", is one token. A rare word, a long number or a symbol is broken
into several smaller tokens. In ordinary English, 256 tokens is about 180
words, or one long paragraph.

**Sizing chunks by tokens is better** because tokens are what the model
actually counts. Each model can only read a fixed number of tokens at a
time, and silently ignores anything past that. When chunks are measured in
tokens, jarvis knows exactly how much of the model's limit each chunk
uses. So every chunk fits, and the model reads all of it. This matters
most for tables and equations, which break into many more tokens than
ordinary sentences of the same length.

## All the results

### Every embedding model, with and without extra re-ranker and keyword search

The models were chosen to fit how jarvis runs. jarvis runs on the user's
own computer, not on a server, and has to work on an ordinary laptop or
desktop. So every model had to:

- run on a personal computer's GPU, whether it is from Apple, NVIDIA, AMD
  or Intel;
- index a library of about 1,000 papers in minutes, not hours;
- answer a search in under half a second;
- download freely, without an account or a licence to accept;
- load with the standard sentence-transformers library, without running
  extra code from the model's authors.

That rules out the models at the top of public leaderboards. Those have
billions of parameters, tens to hundreds of times more than the models
here. On a laptop they would take hours to index a library, and some only
run as paid cloud services. Even Qwen3-Embedding-0.6B, the largest model
tested here, already takes about 40 minutes to index 1,000 papers. The
criteria also rule out Google's EmbeddingGemma, a well-regarded small
model, because downloading it needs an account and accepting a licence.

This is why the scores below look modest. They are the best that small
models can do, not the best any model can do. NFCorpus is also hard for
every model. Half of its queries are two words or fewer, such as
"avocados", "amnesia" or "airport scanners". A typical query
also has 16 relevant papers, so it is hard to put all of them in the top
10.

Five embedding models were each tried with four search setups: dense or
hybrid search, each with and without the MiniLM re-ranker. Every run used
256-token chunks, except the rows marked "1,024 chars", which use the old
character chunks.


| Average | Embedding model | Search | Re-ranker | SciFact | NFCorpus | p95 | Chunks/s |
|---|---|---|---|---|---|---|---|
| **0.545** | granite-embedding-english-r2 | dense | off | **0.751** | 0.340 | 49 ms | 60 |
| **0.539** | **granite-embedding-small-english-r2 (picked)** | **dense** | **off** | **0.743** | **0.336** | **64 ms** | **155** |
| 0.538 | bge-base-en-v1.5 | dense | off | 0.736 | **0.341** | 47 ms | 106 |
| 0.533 | granite-embedding-english-r2 | dense | MiniLM | 0.728 | 0.337 | 151 ms | 60 |
| 0.532 | granite-embedding-small-english-r2 | dense | MiniLM | 0.728 | 0.336 | 163 ms | 155 |
| 0.528 | bge-base-en-v1.5 | dense | MiniLM | 0.716 | 0.339 | 137 ms | 106 |
| 0.526 | granite-embedding-english-r2 | hybrid | MiniLM | 0.715 | 0.338 | 641 ms | 60 |
| 0.523 | bge-base-en-v1.5 | hybrid | MiniLM | 0.706 | 0.339 | 594 ms | 106 |
| 0.522 | granite-embedding-english-r2 | hybrid | off | 0.717 | 0.328 | 521 ms | 60 |
| 0.521 | granite-embedding-small-english-r2 | hybrid | MiniLM | 0.709 | 0.333 | 632 ms | 155 |
| 0.517 | bge-small-en-v1.5 | dense | MiniLM | 0.704 | 0.331 | 123 ms | 213 |
| 0.515 | bge-small-en-v1.5 | hybrid | MiniLM | 0.698 | 0.332 | 620 ms | 213 |
| 0.515 | granite-embedding-small-english-r2 | hybrid | off | 0.701 | 0.329 | 502 ms | 155 |
| 0.514 | Qwen3-Embedding-0.6B | dense | off | 0.699 | 0.329 | 65 ms | 13 |
| 0.514 | bge-small-en-v1.5 | dense | off | 0.704 | 0.323 | 46 ms | 213 |
| 0.513 | Qwen3-Embedding-0.6B | dense | MiniLM | 0.695 | 0.330 | 184 ms | 13 |
| 0.512 | bge-small-en-v1.5, 1,024 chars | dense | MiniLM | 0.697 | 0.327 | 155 ms | 192 |
| 0.512 | Qwen3-Embedding-0.6B | hybrid | MiniLM | 0.689 | 0.335 | 800 ms | 13 |
| 0.512 | bge-base-en-v1.5 | hybrid | off | 0.700 | 0.324 | 490 ms | 106 |
| *0.509* | *bge-small-en-v1.5, 1,024 chars (the old setup)* | *hybrid* | *MiniLM* | *0.689* | *0.329* | *632 ms* | *192* |
| 0.509 | bge-small-en-v1.5, 1,024 chars | dense | off | 0.702 | 0.316 | 48 ms | 192 |
| 0.502 | Qwen3-Embedding-0.6B | hybrid | off | 0.685 | 0.318 | 572 ms | 13 |
| 0.493 | bge-small-en-v1.5 | hybrid | off | 0.672 | 0.313 | 480 ms | 213 |
| 0.489 | bge-small-en-v1.5, 1,024 chars | hybrid | off | 0.674 | 0.304 | 509 ms | 192 |

The size of each model, and the most memory a run used:

| Embedding model | Parameters | Download | Peak memory |
|---|---|---|---|
| bge-small-en-v1.5 | 33 million | 135 MB | 1.9–2.7 GB |
| granite-embedding-small-english-r2 | 48 million | 99 MB | 1.4–1.8 GB |
| bge-base-en-v1.5 | 109 million | 439 MB | 1.9–2.0 GB |
| granite-embedding-english-r2 | 149 million | 302 MB | 1.9–2.1 GB |
| Qwen3-Embedding-0.6B | 596 million | 1,207 MB | 3.9 GB |

Three things stand out.

**Hybrid search made every model worse.** It lowered the score with all
five embedding models and added 300 to 500 ms to every search. Keyword
search was there to catch acronyms and author names. On jarvis's own test
queries for exactly those cases (`tests/test_retrieval_quality.py`),
Granite small with plain dense search gets all 23 right without it.

**The MiniLM re-ranker made the strong models worse.** It helped bge-small
a little, but it lowered the score of every model that beat bge-small. A
re-ranker can only re-order what it is given. When the embedding model is
already better at ordering than the re-ranker, re-ranking just scrambles
good results.

**Token chunks beat character chunks.** For bge-small, 256-token chunks
raised the average score by 0.004 to 0.006 over 1,024-character chunks, in
all four setups.

### Re-rankers on top of Granite small

MiniLM is a very small re-ranker, so six others were tried on top of
Granite small, all with dense search.

| Average | Re-ranker | SciFact | NFCorpus | p95 |
|---|---|---|---|---|
| **0.551** | Alibaba-NLP/gte-reranker-modernbert-base | **0.756** | 0.346 | 641 ms |
| 0.546 | BAAI/bge-reranker-v2-m3 | 0.753 | 0.339 | 1,498 ms |
| 0.542 | mixedbread-ai/mxbai-rerank-base-v1 | 0.722 | **0.361** | 602 ms |
| **0.539** | **none (picked)** | **0.743** | **0.336** | **42 ms** |
| 0.534 | cross-encoder/ms-marco-MiniLM-L12-v2 | 0.732 | 0.335 | 204 ms |
| 0.532 | cross-encoder/ms-marco-MiniLM-L6-v2 | 0.728 | 0.336 | 139 ms |
| 0.521 | BAAI/bge-reranker-base | 0.724 | 0.319 | 496 ms |

The highest score of the whole benchmark is here: Granite small with
gte-reranker-modernbert, at 0.551. But it breaks the 0.5 s limit. Every
re-ranker that raised the score broke it, and the fast ones lowered the
score.

mxbai-rerank gave mixed results: it was the best of all on NFCorpus and
worse than no re-ranker on SciFact.

The same comparison on Granite R2 gave the same picture on SciFact. Its
score with no re-ranker was 0.751, with gte-modernbert 0.758 (554 ms) and
with bge-reranker-v2-m3 0.758 (1,293 ms). Its NFCorpus run was stopped
before it finished.

(The "none" row here is 0.539 with a p95 of 42 ms. In the first table, the
same setup shows a p95 of 64 ms. They are two separate runs, and search
times vary a little from run to run.)

### Search time on a large index

The benchmark corpora hold a few thousand chunks each. A library of about
1,000 papers holds about 30,000, so search time was also measured on
indexes of that size.

With plain dense search, a search on 30,000 chunks took 56 to 68 ms
(median) for every model, even Qwen3. Adding the MiniLM re-ranker took that
to 130 to 160 ms.

Hybrid search, as the old code ran it, got slower as the index grew. It
fetched every chunk and rebuilt the keyword index on every single search:

| Chunks | Hybrid search | Hybrid search + re-ranker |
|---|---|---|
| 5,000 | 227 ms | 337 ms |
| 20,000 | 959 ms | 1,094 ms |
| 32,000 | 1,485 ms | 1,656 ms |
| 33,000 | crashed | crashed |

The crash was a real bug. Fetching more than about 32,700 chunks in one go
goes over a limit in SQLite, the database under ChromaDB, and fails with
"too many SQL variables". So any library past roughly 1,000 papers could
not be searched with hybrid search at all, and some other commands failed
too. jarvis now fetches large collections in pages, and a test covers it.

## Why not the top scorer?

**Why not Granite R2, the best within the limit?** It scored 0.545, 0.006
above Granite small. That is under the 0.01 margin, so it counts as a tie.
But it indexes at 60 chunks a second against Granite small's 155. Indexing
30,000 chunks takes about 8 minutes with Granite R2 and about 3 with Granite
small. Granite small is also a third of the download.

**Why not a re-ranker, for the best score overall?** The best one adds
0.012, and every search goes from about 50 ms to about 640 ms. jarvis
answers an AI assistant, which often runs several searches for one
question. Over half a second per search adds up.

**Why not Qwen3-Embedding-0.6B?** It is the most talked-about small
embedding model, but here it scored below bge-base and Granite. It also
indexed at 13 chunks a second (about 40 minutes for 30,000 chunks) and
needed a 1.2 GB download.

## What changed in jarvis

- **The defaults** are now `embed_model =
  "ibm-granite/granite-embedding-small-english-r2"`, `query_prefix = ""`,
  `hybrid = false` and `rerank_model = ""`. Hybrid search and re-ranking are
  still there, if you turn them on in `[rag]`.
- **Chunks are measured in tokens.** `[rag] chunk_tokens` (256) and
  `chunk_overlap_tokens` (32) replace `chunk_size` and `chunk_overlap`. The
  title and section headings jarvis puts in front of each chunk count
  toward the limit. So the model always reads the whole chunk.
- **The models run on the GPU.** That covers Apple, NVIDIA, AMD (through
  ROCm) and Intel. AMD and Intel need a matching PyTorch build: install with
  `uv sync --extra rocm` or `uv sync --extra xpu`. Those two paths have only
  been checked to install, not run on real AMD or Intel hardware.
- **Large libraries work.** Collections past about 32,700 chunks no longer
  crash.

A new embedding model makes the vectors in an existing index unusable. jarvis
notices this, and `kb doctor` tells you to run `uv run kb rebuild`. If your
`~/.jarvis/config.toml` still sets `embed_model`, `query_prefix`, `hybrid` or
`rerank_model`, those lines keep the old setup: delete them to get the new
defaults.

## Limits of this test

- Every number comes from one machine, an M3 Max. A different GPU gives
  different times, though the order of the models should hold.
- Two datasets is not many, and neither is your own library. SciFact and
  NFCorpus are biomedical papers with short queries. A library of
  mathematics or humanities papers might rank the models differently.
- The scores come from 300 to 323 queries per dataset. A difference of
  0.005 is noise.

## Rerunning the benchmark

The code and every raw result are next to this post, in
[`embedding-benchmark/`](embedding-benchmark/benchmark.py). Run these from
the repository root.

| File | What it does |
|---|---|
| [`benchmark.py`](embedding-benchmark/benchmark.py) | Indexes one dataset with one embedding model and scores any number of search setups on it. |
| [`scale.py`](embedding-benchmark/scale.py) | Times searches on an index padded to a given number of chunks. |
| [`summarise.py`](embedding-benchmark/summarise.py) | Prints the two comparison tables above from a folder of results. |
| [`run_all.sh`](embedding-benchmark/run_all.sh) | Runs the whole sweep, one job at a time, then prints the tables. |
| `results/` | The raw JSON of every run, including the score of every single query. |

To score one setup:

```bash
uv run --with datasets python docs/blog/posts/embedding-benchmark/benchmark.py \
    --dataset scifact \
    --embed-model ibm-granite/granite-embedding-small-english-r2 \
    --variants "dense:off,hybrid:cross-encoder/ms-marco-MiniLM-L6-v2" \
    --out scifact.json
```

To rerun everything (about 4 GB of models, a few hours on a laptop GPU):

```bash
bash docs/blog/posts/embedding-benchmark/run_all.sh bench-results
```

To print the tables from the results published here:

```bash
uv run python docs/blog/posts/embedding-benchmark/summarise.py \
    docs/blog/posts/embedding-benchmark/results
```

The scripts use your working copy of jarvis, but build everything in a
temporary folder. They never touch your own index or config.

### Which code made which result

The benchmark ran while the change was being made, so the results came
from two versions of jarvis:

- **The 256-token rows** (`v2_*_tokens256.json`, `rr_*.json` and
  `scale30k_*.json`) were measured with token chunking copied into the
  benchmark. That token chunking is what jarvis now does, so the scripts
  here reproduce these rows on today's code.
- **The 1,024-character rows**, the hybrid-search timings and the crash
  (`v2_*_bge-small_chars.json`, `scifact_*.json`, `nfcorpus_*.json`,
  `scidocs_rerank.json` and `scale_check.json`) came from jarvis as it was
  before the change, at commit `a770fd1`. jarvis no longer chunks by
  characters or crashes past 32,700 chunks, so these rows can't be
  reproduced on today's code.

Before any comparison, the scoring itself was checked. bge-small, with
dense search and each abstract embedded whole (no chunking), scored 0.713
on SciFact and 0.342 on NFCorpus (`scifact_dense_nochunk.json` and
`nfcorpus_dense_nochunk.json`). The scores published for this model on the
MTEB leaderboard are about 0.713 and 0.341. So the benchmark scores the
same way the leaderboard does.

The adapted scripts were checked the same way. `benchmark.py` on today's
code gives Granite small 0.7426 on SciFact with dense search and 0.7276
with MiniLM, the same as the published results.
