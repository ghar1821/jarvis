---
date: 2026-11-29
categories:
  - Design decisions
---

# How to chunk PDFs

Before jarvis can search a paper, it cuts the paper into chunks. This post
tests a dozen ways of doing that on 259 research papers. It then checks the
main finding with realistic literature searches, on a library of 1,000 more.
What it found:

- **How the text is cut barely matters.** Chunk size, overlap and cleverer
  cutting methods made no real difference, or made things worse.
- **The reference list should be left out of the index.** It is full of
  other papers' titles, so it matches many searches without answering any.
- **What goes in front of each chunk matters.** jarvis used to put the
  paper's title and authors in front of every chunk, then the headings above
  it, which repeated the title. On realistic searches, the best option put
  the title in every chunk exactly once, with the headings and no author
  list. It found the papers a search was looking for 93.2% of the time,
  against 89.7% for the old way.

jarvis now leaves out the reference list and uses that best option.

<!-- more -->

## Why test this

The [embedding model benchmark](choosing-the-embedding-model.md) used paper
abstracts: short, clean text with no headings, tables or reference lists.
Real PDFs are messier. jarvis turns each PDF into text with
[pymupdf4llm](https://github.com/pymupdf/pymupdf4llm). Before this
benchmark, it then cut that text into chunks like this:

1. It splits the paper at its headings, so a chunk never mixes two sections.
2. It cuts each section into chunks of at most 256 tokens (about 180 words).
   A token is a word or a piece of a word, as the embedding model counts
   them. It cuts at a paragraph break where it can, otherwise at a line
   break, otherwise between two words. Each chunk repeats the last 32 tokens
   of the one before it.
3. Before embedding a chunk, it put two lines in front of it: the paper's
   title and authors, and the headings above the chunk. For example:
   "Attention Is All You Need — Ashish Vaswani, Noam Shazeer, …" and then
   "Model Architecture › Attention".

Published studies mostly support this design. The largest independent one
([Caspari et al., 2026](https://arxiv.org/html/2608.16586)) found that plain
fixed-size chunks with the title in front beat cleverer methods. A study of
"semantic" chunking, which cuts where the topic seems to change, found it
lost to fixed-size chunks on real documents, including research papers
([Vectara, 2024](https://arxiv.org/html/2410.13070v1)). Studies of chunk size
disagree, from about 200 tokens
([Chroma, 2024](https://www.trychroma.com/research/evaluating-chunking)) to
384–512 tokens for chemistry papers
([ChemQuests, 2025](https://arxiv.org/html/2506.17277)). Most found that
overlap between chunks adds nothing.

None of those studies used a small embedding model on scientific PDFs, the
way jarvis does. So I measured it.

## How it was tested

The first test used [Qasper](https://huggingface.co/datasets/allenai/qasper),
a set of questions about research papers in natural language processing.
People read each paper and marked the paragraphs that answer each question.
The papers are on arXiv, so the real PDFs could be downloaded.

- **The library:** 259 papers, all indexed together, the way a user's
  library would be. One more paper was picked, but arXiv no longer had its
  PDF.
- **The questions:** 825. Questions marked unanswerable, and questions
  answered only by a figure or table, were left out.
- **The code:** jarvis's own PDF conversion, chunking, indexing and search,
  with the default embedding model (Granite small R2) on the M3 Max's GPU.

Each chunking method got three scores:

- **Right paper in the top 10:** the share of questions where a chunk from
  the right paper is among the first 10 results.
- **Answer found:** how much of the marked answer text appears in the
  results. To be fair to bigger chunks, every method gets the same amount
  of returned text: the first 2,500 tokens (about 1,800 words), or 1,000
  tokens where the table says so. Text from the wrong paper uses up that
  amount but earns nothing.
- **Answer found within the paper:** the same, but with the search limited
  to the right paper. This measures how good the chunks are, apart from
  telling papers apart.

The answer text and the PDF's text never match exactly. So both were
reduced to plain lower-case words, and an answer word counted as found when
it sat in a run of 5 words that also appears in the results. As a check, I
searched for each answer in the whole converted paper. On average, 96% of
the answer text could be found, so the PDF conversion keeps almost all of
the text. What it loses is mostly maths.

To tell real differences from luck, each result was compared with the old
method on the same questions. The comparison was repeated 2,000 times on
random resamples of the papers. A difference counts as real when 95% of the
repeats agree on its direction.

## Cutting the text differently made no difference

The first run compared ways of cutting the text, all with the old title,
author and heading lines in front. "Better" and "worse" mark differences
from the old method that pass the test for being real.

| Method | Chunks | Right paper in top 10 | Answer found (1,000 / 2,500 tokens) | Answer found within the paper | Time to index |
|---|---|---|---|---|---|
| Old method (256 tokens) | 14,152 | 0.322 | 0.144 / 0.207 | 0.757 | 134 s |
| 128-token chunks | 29,459 | 0.245 (worse) | 0.110 / 0.153 (worse) | 0.743 | 168 s |
| 512-token chunks | 7,859 | 0.335 | 0.145 / 0.201 | 0.740 | 164 s |
| 1,024-token chunks | 5,390 | 0.356 (better) | 0.144 / 0.202 | 0.727 (worse) | 227 s |
| No overlap between chunks | 13,944 | 0.315 | 0.142 / 0.204 | 0.756 | 149 s |
| No splitting at headings | 13,583 | 0.338 | 0.141 / 0.196 | 0.739 (worse) | 125 s |
| Whole sentences packed into chunks | 13,461 | 0.309 | 0.136 / 0.197 | 0.746 | 211 s |
| Semantic chunking, few cuts | 19,003 | 0.303 (worse) | 0.132 / 0.192 (worse at 2,500) | 0.729 (worse) | 890 s |
| Semantic chunking, many cuts | 28,906 | 0.270 (worse) | 0.112 / 0.172 (worse) | 0.736 (worse) | 791 s |
| Small chunks searched, bigger chunks returned | 29,949 | 0.275 (worse) | 0.119 / 0.166 (worse) | 0.742 | 187 s |
| Late chunking | 14,152 | 0.183 (worse) | 0.050 / 0.078 (worse) | 0.603 (worse) | 688 s |

"Time to index" covers cutting and embedding all 259 papers. Search took
under 20 ms (p95) with every method.

- **Chunk size.** 128 tokens is clearly worse. 1,024 tokens finds the right
  paper a little more often but finds less of the answer within it. 512 is
  no different from 256. 256 is a sensible middle.
- **Overlap** makes no difference, as most published studies found. It
  could be dropped, for 1.5% fewer chunks.
- **Splitting at headings** helps a little within a paper, so it stays.
- **Semantic chunking** is worse, and about 50 times slower to cut. Granite
  rates neighbouring sentences of a paper as very similar, so it struggles
  to find good places to cut.
- **Late chunking** embeds a long stretch of the paper in one go and then
  splits the result into chunks. It failed badly here. Granite is trained to
  sum up a text with one special token, not by averaging over all the
  words, and late chunking needs the averaging.

## Leaving out the reference list helps

The reference list is about a sixth of a paper's text. It is full of other
papers' titles, so it matches many questions without answering any. With
the old method, 15% of all top-10 results were reference-list chunks.

For example, on one paper, the question "what dataset was used?" ranked a
chunk of the reference list first, even with the search limited to that
paper. It began: "[19] I. Feinerer... Text mining infrastructure in R".

Leaving the reference list out raised "answer found within the paper" from
0.757 to 0.790 (next table). Finding it is easy. 258 of the 259 papers have
a heading such as "References" or "Bibliographical References". The last
one has the word on a line of its own. The cost is that jarvis can no
longer answer "which papers did this paper cite?".

## The lines in front of each chunk hurt on these questions

A second run tested what goes in front of each chunk, and leaving out the
reference list. These rows all come from that run, so they compare
directly. The old method scored 0.320 here, against 0.322 in the first run.
That small difference is noise.

| Method | Right paper in top 10 | Answer found | Answer found within the paper | Time to index |
|---|---|---|---|---|
| Old method | 0.320 | 0.206 | 0.757 | 131 s |
| Title only in front, no authors | 0.330 | 0.208 | 0.759 | 117 s |
| Headings only in front | 0.371 | 0.228 | 0.757 | 109 s |
| Nothing in front | 0.484 | 0.288 | 0.790 | 91 s |
| Reference list left out | 0.328 | 0.213 | 0.790 | 109 s |
| **Nothing in front, reference list left out** | **0.485** | **0.294** | **0.824** | **77 s** |
| Nothing in front, 512-token chunks | 0.473 | 0.281 | 0.758 | 109 s |

Turning the PDFs into text is the same for every method: 358 seconds, or
about 0.14 seconds per page. It is not included in "time to index".

On these questions, the best method embeds each chunk on its own and leaves
out the reference list. Compared with the old method, it finds the right
paper in the top 10 for 49% of questions instead of 32%. It returns 43% more
of the answer text (0.294 against 0.206). Within a paper, it finds 82% of
the answer text instead of 76%. It also makes 16% fewer chunks, and indexing
takes 77 seconds instead of 131. All four differences are real by the test
above.

The title, authors and headings were there so that a chunk deep in a paper
still says what the paper is about. Here, that backfired, for two reasons:

- **They take up a lot of each chunk.** They averaged 68 tokens, in chunks
  whose own text averages 182 tokens. So about a quarter of what the model
  embeds is the same few lines, repeated on every chunk of the paper.
  Author lists are often long, with six or more names.
- **The title is often in there twice.** pymupdf4llm usually marks a
  paper's title as its top heading. The headings line then starts with the
  title again, in bold. A typical example is `**Enhancing Sentence Relation
  Modeling...** › **References**`.

A likely effect, though this benchmark did not measure it directly, is that
every chunk of a paper ends up looking alike. A question then matches the
paper's shared lines, not the passage that answers it, and the top results
fill up with chunks from the same few papers.

This seems to contradict the published studies, which found the title
helps. But they tested the title alone. Here, the title alone made no
difference either way. What hurt was the whole set of lines: authors, a
doubled title and headings.

Qasper's questions are not how people search a library, though (see
[Limits of this test](#limits-of-this-test)). So the next test checked this
result with realistic searches, and it came out differently.

## Checking with realistic searches

[LitSearch](https://arxiv.org/abs/2407.18940) is a set of literature
searches about natural language processing papers. A typical one is "Are
there any research papers on methods to compress large-scale language
models using task-agnostic knowledge distillation techniques?". Some were
written by the authors of the papers they look for. Others were made from
sentences in other papers that cite them. Each lists the papers that answer
it.

- **The library:** 1,000 arXiv papers. That is every paper the searches look
  for (436), plus 564 others. Half of those are papers the 436 cite, so they
  cover the same topics. The other half are random papers from the same
  collection.
- **The searches:** the 465 whose answers are all in the library.
- **The setup:** the reference list was left out of every paper, and every
  variant cut the papers at exactly the same places. Only the text in front
  of each chunk differed.

Seven variants were compared. In all of them, the paper's own text still
holds its title and authors once, in the first chunk, because the PDF
prints them there.

- **A, the old prefix:** title and authors, then the headings.
- **B, nothing in front.**
- **C, title only.**
- **D, headings only,** leaving out the top heading when it repeats the
  title.
- **E, the title, then the headings without the repeated title.** No
  authors. The first chunk ends up with the title twice: once in front, and
  once in its own text.
- **F, nothing in front, plus one extra "card" chunk per paper** with its
  title, all its authors and its abstract.
- **G, the same as E, but with the title exactly once in every chunk.** A
  chunk whose own text already holds the whole title, usually the first
  chunk, gets no title added in front.

The score is the share of the papers a search is looking for that come up
among the first 5 or 10 papers in the results. The same test for real
differences was used, resampling the searches.

| Variant | Papers found in the top 5 | Papers found in the top 10 | Time to index 1,000 papers |
|---|---|---|---|
| A, the old prefix | 0.843 | 0.897 | 665 s |
| B, nothing in front | 0.820 | 0.894 | 424 s |
| C, title only | 0.840 | 0.909 | 480 s |
| D, headings only | 0.841 | 0.895 | 480 s |
| E, title and headings, no repeated title | 0.858 | 0.926 (better) | 519 s |
| F, nothing in front, plus a card chunk | 0.823 | 0.894 | 433 s |
| **G, as E, with the title exactly once in every chunk** | **0.856** | **0.932 (better)** | 517 s |

E and G beat the old prefix, by 0.029 and 0.035 in the top 10. The other
variants are level with it, including nothing in front. The difference
between G and E (0.006) is within noise. Searches took under 35 ms (p95)
with every variant.

The kind of search decides whether plain chunks win. On the 194 searches
written by the papers' own authors, plain chunks (B) beat the old prefix by
0.052. On the 271 made from citing sentences, they lost by 0.042. G beat
the old prefix on both, by 0.041 and 0.031. It also did better on the 123
broad searches, by 0.057, and on the 342 specific ones, by 0.028. All of
these differences pass the test.

On Qasper, the same variants gave the opposite picture. There, plain chunks
(B) found the right paper in the top 10 for 49% of questions. Every variant
with a title line did worse: G managed 37%, E 36% and the old prefix 33%.

On paper abstracts, it makes no difference. With SciFact and NFCorpus from
the [embedding benchmark](choosing-the-embedding-model.md), removing the
title changed the score by −0.003 and −0.007. Neither difference passes
the test.

### Searching by author

The author list was in front of every chunk partly so that a search for an
author's name finds their papers. The Qasper test checked that with
each paper's first two authors, comparing the old prefix with nothing in
front:

- Searching by title worked perfectly either way, because the title is in
  the first chunk of the paper's own text.
- On the whole library, searching by authors got slightly worse without the
  prefix. The first right result sat a little lower (a score of 0.308
  instead of 0.335, on a 0 to 1 scale), but the paper turned up in the top
  10 more often (44% instead of 39%).
- On a library of 40 papers converted with Docling, the score dropped more:
  from 0.76 to 0.48.
- With pymupdf4llm's older mode, which finds fewer headings, it fell from
  0.32 to 0.12.

The realistic test searched for each paper in both libraries in four ways:
its full title, its first author's name with a few words from the title
(such as "Xinya Du Ask Question Reading Comprehension"), "papers by" the
first author's surname on the title's topic, and its first two authors'
names alone. The table shows how often the paper came up in the top 10. A
search for the full title found the paper every time, with every variant.

| Variant | Name and title words (LitSearch / Qasper) | "Papers by" surname on a topic | Two author names alone |
|---|---|---|---|
| A, the old prefix | 0.940 / 0.985 | 0.968 / 1.000 | 0.140 / 0.595 |
| B, nothing in front | 0.977 / 0.985 | 0.961 / 0.996 | 0.197 / 0.490 |
| C, title only | 0.967 / 1.000 | 0.981 / 1.000 | 0.070 / 0.359 |
| D, headings only | 0.977 / 0.988 | 0.966 / 0.988 | 0.253 / 0.568 |
| E, title and headings | 0.968 / 1.000 | 0.969 / 1.000 | 0.066 / 0.344 |
| F, with a card chunk | 0.979 / 0.992 | 0.963 / 0.996 | 0.197 / 0.498 |
| G, title exactly once in every chunk | 0.964 / 0.992 | 0.975 / 0.996 | 0.172 / 0.564 |

- **Names with topic words work with every variant,** at 94% or more. That
  is how people usually search for a paper they half remember.
- **Names alone work poorly with every variant.** Even with the authors on
  every chunk (A), two names alone found the paper only 14% of the time in
  the 1,000-paper library. Embedding models are not good at matching names.
  Only on Qasper's smaller library did the author list clearly help (60%
  against 49% for plain chunks).
- **Not doubling the title in the first chunk matters for names.** E, with
  the title twice in the first chunk, found papers by two names alone only
  7% and 34% of the time. G, the same apart from that, found them 17% and
  56% of the time. That is as well as the old prefix, without an author
  list on every chunk. Both differences pass the test. The likely reason is
  that the first chunk is the only one holding the author names, and an
  extra title in it leaves the names a smaller share of what is embedded.
- **The card chunk did not help.** F behaved like plain chunks on every
  test. Its card came up in the top 10 for half the searches, but only for
  papers that were already there.

If searching by author names alone matters, the better tool would be a
keyword search, which matches words exactly. jarvis no longer has one: it
made results worse in [the embedding benchmark](choosing-the-embedding-model.md).

## What jarvis does now

Both tests agree on two things. The author list does not need to be on
every chunk: it never helped searches with topic words, and with G, searches
by names alone do as well as with the old prefix. And the title should
appear once per chunk, not twice. pymupdf4llm makes the title the top
heading in about 93% of chunks, so the old headings line repeated it, and
the first chunk already holds the title in its own text.

Whether to keep a title line at all is less clear. Realistic searches
favour it (G), and Qasper's generic questions favour plain chunks (B). The
realistic searches are closer to how jarvis is used, so they count for
more.

So jarvis now does G, and leaves out the reference list:

- Each chunk is embedded with the paper's title exactly once. A chunk whose
  own text already holds the title gets none added.
- The headings above the chunk follow, without a top heading that repeats
  the title.
- No author list is added. The authors stay in the paper's details and in
  the first chunk's own text.

Its code was checked against the benchmark. On the 1,000 LitSearch papers,
jarvis embeds exactly the same text as option G, for all 77,036 chunks. An
index built before this change has to be rebuilt once, with
`uv run kb rebuild`.

## The PDF converter matters more than the chunker

pymupdf4llm has two modes. Its newer mode uses a small layout model that
runs on the CPU. Its older mode uses fixed rules. The difference is large.
With the layout model, 254 of 259 papers had their Introduction marked as a
heading. In the older mode, 13 did, and a typical paper got just one
heading in total. In the older mode, "answer found within the paper" fell
from 0.757 to 0.667.

jarvis uses the newer mode, because pymupdf4llm 1.28 installs the layout
model as a dependency. The layout model has a different licence from
pymupdf4llm itself: PolyForm Noncommercial, or a paid licence from Artifex.

Leaving out page headers and footers made no measurable difference.

**Docling** is a heavier converter from IBM, with its own chunker. It was
tested on 40 of the papers, with 127 questions. It was about twice as slow
(0.29 seconds per page, against 0.14) and gave about the same results.
With jarvis's chunking, the right paper was in the top 10 for 55% of
questions with Docling and 53% with pymupdf4llm. Within the paper, both
found 70% of the answer text. Docling's own chunker scored 0.705 on that
measure, no better than jarvis's. So there is no reason to switch.

### Problems the converter still has

Looking through the converted papers turned up some faults that no chunking
method can fix:

- **Reading order.** In 4 of the 259 papers, sections came out of order. In
  one, section 2 came before the introduction, so text sat under the wrong
  headings.
- **Author lines taken for titles.** In one paper, the line of author names
  became the top heading and the real title did not.
- **Maths.** Text near inline equations can come out scrambled, with words
  in the wrong order.
- **Tables.** 246 papers had tables, and their header cells are often split
  in odd places, such as `MCTe|st-150`.

## Limits of this test

- **The Qasper questions are vague.** They were written by people who had
  read only the title and abstract, so most are generic, such as "What NMT
  techniques did they explore?". Nothing in a question like that says which
  paper it is about, so no search could reliably pick the right one out of
  259. That is why the whole-library scores are low. To check, I split the
  questions in two. A question counted as specific when it has a word that
  appears in at most 5 of the 259 papers, including its own. 115 questions
  were specific and 710 generic:

    | Method | Specific: right paper in top 10 | Generic: right paper in top 10 |
    |---|---|---|
    | Old method | 0.670 | 0.263 |
    | Nothing in front | 0.887 | 0.418 |

    When a question names something distinctive, the right paper comes up
    two times in three with the old method, and nine times in ten without
    the prefix. So the low overall scores come from the questions, not from
    jarvis. Removing the prefix helped on both kinds, so vague questions
    alone don't explain that result. The
    [realistic searches](#checking-with-realistic-searches) do: on those,
    plain chunks were no better than the old prefix. (A rerun of this split
    with a slightly different list of common words counted 118 specific
    questions, not 115, with the same pattern.)
- **One field.** All the papers are about natural language processing.
  Papers in other fields, with more tables or maths, could behave
  differently.
- **One machine and one model.** Every number comes from Granite small R2
  on an M3 Max.
- **PDF versions.** The PDFs are the latest arXiv versions, which may differ
  slightly from the versions Qasper's annotators read.
- **Docling** was only tried on 40 papers, to save time.

## Rerunning the benchmark

The code and results are next to this post, in
[`chunking-benchmark/`](chunking-benchmark/run_all.sh).

| File | What it does |
|---|---|
| [`run_all.sh`](chunking-benchmark/run_all.sh) | Runs every step below in order. |
| [`scripts/prep.py`](chunking-benchmark/scripts/prep.py) | Picks the papers and questions from Qasper, with a fixed random seed. |
| [`scripts/download.py`](chunking-benchmark/scripts/download.py) | Downloads the PDFs, titles and authors from arXiv, waiting between requests. |
| [`scripts/convert.py`](chunking-benchmark/scripts/convert.py) | Converts every PDF to text once, in one of three modes, and times it. |
| [`scripts/docling_convert.py`](chunking-benchmark/scripts/docling_convert.py) | Converts papers with Docling and runs Docling's own chunker. |
| [`scripts/bench.py`](chunking-benchmark/scripts/bench.py) | Indexes the library with each chunking method and scores every question. |
| [`scripts/summarise.py`](chunking-benchmark/scripts/summarise.py) | Prints the results tables and the test for real differences. |
| [`scripts/validate_matcher.py`](chunking-benchmark/scripts/validate_matcher.py) | Checks how much of each answer can be found in the converted paper. |
| [`scripts/calib_semantic.py`](chunking-benchmark/scripts/calib_semantic.py) | Chose the two settings for semantic chunking. |
| [`scripts/examples_refs.py`](chunking-benchmark/scripts/examples_refs.py) | Finds questions where a reference-list chunk ranks near the top. |
| `results/` | The score of every question for every method, the run logs, the conversion timings and the summary tables. |
| `data/` | The papers' titles and authors from arXiv, and the lists of papers used for Docling and for choosing the semantic settings. |
| [`realistic/run_all.sh`](chunking-benchmark/realistic/run_all.sh) | Runs the realistic-search test: LitSearch, the Qasper variants, abstracts and author searches. |
| [`realistic/scripts/`](chunking-benchmark/realistic/scripts/run_phase2.py) | Its scripts. `run_phase2.py` runs every step after the downloads, within a 10-hour limit. `summarise.py` prints its tables. |
| `realistic/results/` and `realistic/data/` | Its raw results, including every search's ranked papers, its logs, and the chosen searches and library. |

To rerun everything, from the repository root:

```bash
bash docs/blog/posts/chunking-benchmark/run_all.sh
```

It downloads about 260 PDFs and takes about three hours in total. Everything
it downloads or makes goes in `~/jarvis-chunk-benchmark`, or wherever the
`CHUNK_BENCH_DIR` environment variable points, never inside the repository.
The PDFs themselves are not published here, because they belong to their
authors.

To print the tables from the published results:

```bash
uv run python docs/blog/posts/chunking-benchmark/scripts/summarise.py jarvis_256 \
    docs/blog/posts/chunking-benchmark/results/main.json
```

The realistic-search test needs this benchmark's Qasper papers, so run it
second. It downloads 1,000 more PDFs (about 1.6 GB, which takes about 80
minutes) into `~/jarvis-realistic-benchmark`, or wherever
`REALISTIC_BENCH_DIR` points, and then runs for about 1.5 hours:

```bash
bash docs/blog/posts/chunking-benchmark/realistic/run_all.sh
```

To print its tables from the published results:

```bash
REALISTIC_BENCH_DIR=docs/blog/posts/chunking-benchmark/realistic \
    uv run python docs/blog/posts/chunking-benchmark/realistic/scripts/summarise.py
```

### Which run made which result

- **The cutting-methods table** comes from `main.json`. Its "reference list
  left out" row, which is not shown, used an earlier way of finding the
  reference list that missed the "Bibliographical References" heading in 14
  papers.
- **The table of lines in front of each chunk** comes from `round2.json`,
  which used the fixed reference-list finder now in `bench.py`.
- **The converter comparison** comes from `parser_nohf.json` and
  `parser_legacy.json`.
- **The Docling comparison** comes from `docling_subset.json`. That file's
  pymupdf4llm results on the same 40 papers were overwritten by a later
  run, so the two pymupdf4llm figures quoted above (53% in the top 10 and
  70% of the answer within the paper) come from the run's printed output.
  `run_all.sh` saves them to a separate file.
- **The realistic-search test** comes from `realistic/results/`. It ran on
  a copy of jarvis's code from before reference lists were left out, and
  removed them itself, the same way. The published scripts use the working
  copy instead, which gives the same chunks. Variant G was added afterwards
  and run with the published scripts, on the same cached papers.
