---
date: 2026-11-29
categories:
  - Design decisions
---

# Choosing the embedding model

jarvis now embeds notes and papers with **IBM's Granite small R2**
(`ibm-granite/granite-embedding-small-english-r2`) and uses plain dense
search, with no keyword search and no re-ranker. On two public benchmarks
of scientific papers, this finds the right papers more often than the old
setup, and each search is about ten times faster. This post shows how the
setup was chosen, every result, and how to rerun the benchmark.

The benchmark ran in two rounds. The first tested five models and picked
Granite small R2. The second tested eleven more. One of them, LightOn's
DenseOn, scored a little higher than Granite small, but by a margin close
to the noise of the test, so the default has not changed yet.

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

**The extra steps cost time but did not improve results.** With a good
embedding model, keyword search and the re-ranker both made results
slightly worse, and made each search up to ten times slower.

**Some text could never be found.** jarvis splits each document into
chunks, and the model only reads a fixed amount of each chunk. It silently
ignores the rest. The old code measured chunks in letters, but the model
measures text in tokens (explained [below](#the-pick)). A table or an
equation full of numbers and symbols is many more tokens than a sentence
with the same number of letters. So the end of such a chunk was ignored,
and no search could find what was in it. In one test, 52 chunks lost their
ends this way.

Published leaderboards could not settle which model works best for jarvis.
They disagree with each other, and they rarely say what hardware their
timings came from. So I measured jarvis's own search instead.

## How it was tested

The test used two datasets from [BEIR](https://github.com/beir-cellar/beir),
a standard set of retrieval benchmarks. Both are close to what jarvis users
search:

- **SciFact:** 300 scientific claims, searched against 5,183 paper abstracts.
- **NFCorpus:** 323 plain-language medical questions, searched against 3,633
  papers.

Each dataset lists which papers answer each query. The test ran jarvis's
own code, not a simplified copy. Every paper was split into chunks by
jarvis's chunking code, with the paper's title in front of every chunk.
The chunks were saved to the index the way jarvis saves them, and every
query went through jarvis's search function.

The datasets are plain text, not PDFs. So the test skipped the step that
turns a PDF into text, and the highlights and notes jarvis indexes from a
PDF. The abstracts also have no headings, so splitting at headings did
nothing.

Each setup got two kinds of measure:

- **Quality**, mainly nDCG@10. It scores how near the top of the first 10
  results the right papers are, from 0 (none of them) to 1 (all of them,
  in the best order). "Average" below is the mean over the two datasets.
- **Cost**: search time (p95, the time 95% of searches beat), indexing
  speed, peak memory and download size.

The models ran on the GPU of a MacBook Pro with an M3 Max (Apple's Metal
backend). Other GPUs will give different times, but the ranking of the
models should hold.

The rule for picking a winner was fixed before the results came in:

1. A search must stay under **0.5 seconds** (p95).
2. Among the setups that pass, take the **cheapest** one whose average
   score is within **0.01** of the best.

The second rule exists because a gain smaller than 0.01 is within the noise
of a 300-query benchmark. It is not worth paying for in indexing time.

## The pick

The rule picked Granite small R2 with dense search, no re-ranker and
256-token chunks. It did not have the top score. It was the cheapest setup
within 0.01 of the best one that kept searches under 0.5 seconds (see
[Why not the top scorer?](#why-not-the-top-scorer)).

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
that sums up what the chunk is about. Your question is turned into numbers
the same way, and jarvis returns the chunks whose numbers are closest. So a
chunk can match even when it uses different words, such as "heart attack"
for a question about "myocardial infarction". "Dense only" means no keyword
search on top and no second model re-ordering the results.

**Chunks** are the pieces jarvis cuts each document into before embedding
them. jarvis first splits a document at its headings, so a chunk never
mixes two sections. It then cuts each section into chunks of at most 256
tokens, at a paragraph break where it can, otherwise at a line break,
otherwise between two words. Each chunk repeats the last 32 tokens of the
one before it, so a sentence on the boundary isn't lost. The paper's title
and the headings above the chunk go in front of it.

**A token** is the unit an embedding model reads text in. A common word,
such as "cell", is one token. A rare word, a long number or a symbol
breaks into several tokens. In ordinary English, 256 tokens is about 180
words, or one long paragraph. Each model reads a fixed number of tokens
and ignores the rest. Because jarvis measures chunks in tokens, and counts
the title and headings too, every chunk fits and the model reads all of
it.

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
tested here, takes about 40 minutes to index 1,000 papers. The download
rule also ruled out Google's EmbeddingGemma in the first round, because it
needs an account and a licence. The
[second round](#a-second-round-eleven-more-models) dropped that rule.

So the scores below are the best small models can do, not the best any
model can do. NFCorpus is also hard for every model. Half of its queries
are two words or fewer, such as "avocados", "amnesia" or "airport
scanners". A typical query also has 16 relevant papers, so it is hard to
put all of them in the top 10.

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
search was there to catch acronyms and author names. jarvis's own test
queries (`tests/test_retrieval_quality.py`) include exactly those cases,
and Granite small with plain dense search gets all 23 right without it.

**The MiniLM re-ranker made the strong models worse.** It helped bge-small
a little, but lowered the score of every model that beat bge-small. A
re-ranker can only re-order what it is given. When the embedding model
already orders results better, re-ranking just scrambles them.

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

The highest score of the first round is here: Granite small with
gte-reranker-modernbert, at 0.551. But it breaks the 0.5 s limit. Every
re-ranker that raised the score broke the limit, and the fast ones lowered
the score. mxbai-rerank was mixed: the best of all on NFCorpus, but worse
than no re-ranker on SciFact.

The same comparison on Granite R2 gave the same picture on SciFact: 0.751
with no re-ranker, 0.758 with gte-modernbert (554 ms) and 0.758 with
bge-reranker-v2-m3 (1,293 ms). Its NFCorpus run was stopped before it
finished.

The "none" row has a p95 of 42 ms here and 64 ms in the first table. They
are two separate runs, and search times vary a little between runs.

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

The crash was a real bug. Fetching more than about 32,700 chunks at once
goes over a limit in SQLite, the database under ChromaDB, and fails with
"too many SQL variables". So hybrid search could not run at all on a
library past roughly 1,000 papers, and some other commands failed too.
jarvis now fetches whole collections in pages, and a test covers it.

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

## A second round: eleven more models

The first round only allowed models that anyone could download without an
account. The second round dropped that rule and looked for other strong
small models. Every other rule stayed: a laptop GPU, about 600 million
parameters or fewer, searches under half a second, no extra code from the
model's authors, and a licence that allows use.

The method was the same: SciFact and NFCorpus, through jarvis's own
chunking and search, with 256-token chunks and plain dense search. As a
check, Granite small was rerun on SciFact first. It scored 0.7425, against
0.7426 in the first round, so the two rounds compare directly. Its
indexing speed was about 10% lower this time, so speed differences of
about 10% are noise.

Some models expect a short instruction in front of each query, and some in
front of each document too. jarvis can add one in front of queries
(`[rag] query_prefix`), but not in front of documents. So the two models
that define a document instruction were run twice: as jarvis would run
them today, and with the document instruction.

All sixteen models, with dense search and no re-ranker:

| Average | Model | Parameters | Licence | Download | SciFact | NFCorpus | Chunks/s |
|---|---|---|---|---|---|---|---|
| **0.553** | **lightonai/DenseOn** | 149 million | Apache-2.0 | 600 MB | 0.749 | **0.356** | 61 |
| 0.552 | lightonai/DenseOn, with its document instruction | 149 million | Apache-2.0 | 600 MB | 0.749 | 0.355 | 61 |
| 0.545 | granite-embedding-english-r2 (first round) | 149 million | Apache-2.0 | 302 MB | **0.751** | 0.340 | 60 |
| 0.541 | mixedbread-ai/mxbai-embed-large-v1 | 335 million | Apache-2.0 | 671 MB | 0.731 | 0.351 | 36 |
| 0.539 | granite-embedding-small-english-r2 (first round, the default) | 48 million | Apache-2.0 | 99 MB | 0.743 | 0.336 | 155 |
| 0.538 | bge-base-en-v1.5 (first round) | 109 million | MIT | 439 MB | 0.736 | 0.341 | 106 |
| 0.527 | Alibaba-NLP/gte-modernbert-base | 149 million | Apache-2.0 | 302 MB | 0.742 | 0.312 | 63 |
| 0.517 | Snowflake/snowflake-arctic-embed-m-v1.5 | 109 million | Apache-2.0 | 437 MB | 0.705 | 0.329 | 108 |
| 0.514 | Qwen3-Embedding-0.6B (first round) | 596 million | Apache-2.0 | 1,207 MB | 0.699 | 0.329 | 13 |
| 0.514 | bge-small-en-v1.5 (first round) | 33 million | MIT | 135 MB | 0.704 | 0.323 | 213 |
| 0.513 | MongoDB/mdbr-leaf-ir | 23 million | Apache-2.0 | 92 MB | 0.697 | 0.328 | 306 |
| 0.510 | Snowflake/snowflake-arctic-embed-l-v2.0 | 568 million | Apache-2.0 | 2,293 MB | 0.696 | 0.323 | 36 |
| 0.494 | nomic-ai/modernbert-embed-base | 149 million | Apache-2.0 | 600 MB | 0.685 | 0.303 | 62 |
| 0.494 | nomic-ai/modernbert-embed-base, with its document instruction | 149 million | Apache-2.0 | 600 MB | 0.685 | 0.302 | 61 |
| 0.488 | ibm-granite/granite-embedding-311m-multilingual-r2 | 312 million | Apache-2.0 | 658 MB | 0.698 | 0.279 | 60 |
| 0.480 | BAAI/bge-m3 | 568 million | MIT | about 2,300 MB | 0.665 | 0.295 | 36 |
| 0.474 | ibm-granite/granite-embedding-97m-multilingual-r2 | 97 million | Apache-2.0 | 220 MB | 0.677 | 0.271 | 141 |

Every model answered searches in under 70 ms (p95) on these datasets. With
30,000 chunks in the index, a search with DenseOn took 70 ms (median),
against 60 ms for Granite small. bge-m3's download size is an estimate: its
cached folder measured 4,564 MB, but that includes a second copy of the
weights in an older file format, which a fresh download skips.

DenseOn scores highest, mostly because of NFCorpus, the harder of the two
datasets. On SciFact it is about level with the Granite models.

Bigger is not better here. The three largest models (arctic-embed-l,
bge-m3 and Qwen3) all scored below Granite small, and all index at least
four times slower. IBM's two multilingual Granite models also scored well
below their English-only siblings.

Document instructions made no difference. For both DenseOn and
modernbert-embed, adding one changed the average by less than 0.001. So
jarvis doesn't need a setting for them.

### Is DenseOn's lead real?

The scores come from 300 SciFact and 323 NFCorpus queries, so small
differences can be luck. To check, each comparison was repeated 5,000 times
on random resamples of the queries. A difference counts as real when the
middle 95% of those repeats are all on the same side of zero.

| Comparison | Difference in average | 95% range |
|---|---|---|
| DenseOn against Granite small | +0.013 | +0.001 to +0.025 |
| DenseOn against Granite R2 | +0.007 | −0.005 to +0.019 |
| Granite R2 against Granite small | +0.006 | −0.004 to +0.016 |
| mxbai-embed-large against Granite small | +0.002 | −0.012 to +0.016 |
| DenseOn with its document instruction, against without | −0.001 | −0.009 to +0.007 |

DenseOn's lead over Granite small only just counts as real: the range
nearly touches zero. Its lead over Granite R2, and Granite R2's lead over
Granite small, could both be luck.

### What this means for the default

By the decision rule, Granite small no longer qualifies:

- DenseOn is now the best, at 0.553.
- Granite small, at 0.539, is 0.013 below it, just outside the 0.01 margin.
- Two models are within 0.01 of the best: DenseOn itself and Granite R2.
  They index at the same speed, about 60 chunks a second. Granite R2 is half
  the download and needs no query instruction, so the rule as written would
  pick **Granite R2**.

Both would make indexing about 2.5 times slower than Granite small: about 8
minutes for 1,000 papers instead of about 3. And neither lead over Granite
small is clearly more than noise. So the default stays Granite small R2 for
now. A third dataset, or more realistic search questions, would show
whether DenseOn's lead holds up before jarvis pays for it in indexing time.

### Models that were not tested

- **google/embeddinggemma-300m.** Downloading it needs a Hugging Face
  account that has accepted Google's terms on the model's page, and that
  access had not yet been granted. It also uses Google's Gemma Terms of
  Use, not an open-source licence. Commercial use is allowed, but users
  must follow Google's prohibited-use policy and pass the same terms on.
  Every jarvis user would have to accept them too.
- **Snowflake/snowflake-arctic-embed-m-v2.0.** It needs its authors' own code
  to load.
- **jinaai/jina-embeddings-v5-text-nano.** It needs its authors' own code to
  load, and its licence forbids commercial use.
- **Octen-Embedding-0.6B and opensearch-neural-embed-v1.** Both are built on
  the same base as Qwen3-Embedding-0.6B, which indexed at only 13 chunks a
  second, about 40 minutes for 1,000 papers.
- **LiquidAI/LFM2.5-Embedding-350M.** It needs its authors' own code and has
  a custom licence.

## What changed in jarvis

The defaults in `[rag]` are now `embed_model =
"ibm-granite/granite-embedding-small-english-r2"` and `query_prefix = ""`.
Hybrid search and re-ranking were both removed. Hybrid search made every
model worse, and no re-ranker improved results while keeping a search under
half a second.

Chunks are measured in the embedding model's tokens. `[rag] chunk_tokens`
(256) and `chunk_overlap_tokens` (32) replace `chunk_size` and
`chunk_overlap`. The title and headings in front of each chunk count
toward the limit, so the model always reads the whole chunk.

The models run on the GPU: Apple (MPS), NVIDIA, AMD and Intel. AMD and
Intel need a matching PyTorch build, installed with `uv sync --extra rocm`
or `uv sync --extra xpu`. Those two have only been checked to install, not
run on real AMD or Intel hardware.

Collections past about 32,700 chunks no longer crash, because jarvis reads
whole collections in pages.

A later benchmark on full PDFs, described in
[How to chunk PDFs](chunking-pdfs.md), changed what goes in front of each
chunk and what gets indexed. jarvis now leaves a paper's reference list out
of the index. Each chunk carries the paper's title exactly once, and the
headings above it without repeating the title. The authors stay in the
paper's metadata and in the first chunk's own text.

An index built with an older embedding model or chunk layout can't be
reused. jarvis refuses to open it and tells you to run `uv run kb rebuild`.
If your `~/.jarvis/config.toml` still sets `embed_model` or `query_prefix`,
those lines keep the old setup. Delete them to get the new defaults.
`hybrid`, `rerank_model` and `rerank_top_n` lines are no longer read.

## Limits of this test

- Every number comes from one machine, an M3 Max. A different GPU gives
  different times, though the order of the models should hold.
- Two datasets is not many, and neither is your own library. SciFact and
  NFCorpus are biomedical papers with short queries. A library of
  mathematics or humanities papers might rank the models differently.
- The scores come from 300 to 323 queries per dataset. A difference of
  0.005 is noise.
- The test used paper abstracts, not full PDFs. The
  [chunking benchmark](chunking-pdfs.md) tests full PDFs.

## Rerunning the benchmark

The code and every raw result are next to this post, in
[`embedding-benchmark/`](embedding-benchmark/benchmark.py). Run these from
the repository root.

| File | What it does |
|---|---|
| [`benchmark.py`](embedding-benchmark/benchmark.py) | Indexes one dataset with one embedding model and scores any number of search setups on it. `--document-prefix` puts an instruction in front of every chunk. |
| [`scale.py`](embedding-benchmark/scale.py) | Times searches on an index padded to a given number of chunks. |
| [`old_search.py`](embedding-benchmark/old_search.py) | The hybrid search and re-ranking the two scripts above compare. jarvis no longer has either, so this copy keeps those runs repeatable. Hybrid search needs `rank-bm25`, added with `--with rank-bm25`. |
| [`summarise.py`](embedding-benchmark/summarise.py) | Prints the first round's two comparison tables from a folder of results. |
| [`run_all.sh`](embedding-benchmark/run_all.sh) | Runs the whole first round, one job at a time, then prints its tables. |
| [`run_round2.sh`](embedding-benchmark/run_round2.sh) | Runs the whole second round the same way. |
| [`table_round2.py`](embedding-benchmark/table_round2.py) | Prints the table of all sixteen models. |
| [`compare_round2.py`](embedding-benchmark/compare_round2.py) | Compares pairs of models query by query, with the 95% ranges. |
| `results/` and `results-round2/` | The raw JSON of every run in each round, including the score of every single query. |

To score one setup:

```bash
uv run --with datasets --with rank-bm25 python docs/blog/posts/embedding-benchmark/benchmark.py \
    --dataset scifact \
    --embed-model ibm-granite/granite-embedding-small-english-r2 \
    --variants "dense:off,hybrid:cross-encoder/ms-marco-MiniLM-L6-v2" \
    --out scifact.json
```

To rerun everything (about 4 GB of models, a few hours on a laptop GPU):

```bash
bash docs/blog/posts/embedding-benchmark/run_all.sh bench-results
```

To rerun the second round (about 8 GB of models, about two hours):

```bash
bash docs/blog/posts/embedding-benchmark/run_round2.sh bench-results-round2
```

To print the tables from the results published here:

```bash
uv run python docs/blog/posts/embedding-benchmark/summarise.py \
    docs/blog/posts/embedding-benchmark/results
uv run python docs/blog/posts/embedding-benchmark/table_round2.py \
    docs/blog/posts/embedding-benchmark/results-round2
uv run python docs/blog/posts/embedding-benchmark/compare_round2.py \
    docs/blog/posts/embedding-benchmark/results-round2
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
- **The second round** (`results-round2/`) ran on today's code, with the
  current `benchmark.py` and `scale.py`.

The scoring itself was checked before any comparison. bge-small, with
dense search and each abstract embedded whole (no chunking), scored 0.713
on SciFact and 0.342 on NFCorpus (`scifact_dense_nochunk.json` and
`nfcorpus_dense_nochunk.json`). The MTEB leaderboard publishes about 0.713
and 0.341 for this model, so the benchmark scores the way the leaderboard
does. On today's code, `benchmark.py` gives Granite small 0.7426 on
SciFact with dense search and 0.7276 with MiniLM, the same as the
published results.
