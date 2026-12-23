# Grounded Docs

Hybrid search over technical documentation, with answers whose citations are checked in
code. A claim is shown only if its quote really appears in the source it cites.

The table shows how often one of the first five results proves the answer. Combining both
searches beats each one alone. The reranker helps when the question uses other words, but
it adds time and does not change the average.

<!-- retrieval:start -->
| Search | Recall@5 | Identifiers | Paraphrases | Lookups | MRR@10 | Median latency |
|---|---|---|---|---|---|---|
| BM25 only | 79% | 100% | 44% | 94% | 0.60 | 1 ms |
| Vector only | 69% | 83% | 39% | 88% | 0.54 | 3 ms |
| Hybrid (RRF) | 83% | 100% | 50% | 100% | 0.70 | 4 ms |
| Hybrid + reranker | 83% | 94% | 61% | 94% | 0.71 | 243 ms |

52 questions over 825 chunks. Hybrid + reranker minus vector only, recall@5: 95% interval from +2 to +25 points.
<!-- retrieval:end -->

## How it works

```
question ─┬─ BM25 keyword search ──┐
          └─ vector search ────────┴─ rank fusion ─ reranker ─ Claude ─ quote check ─ answer
```

1. The [Delta Lake docs](https://github.com/delta-io/delta) are split by heading, then
   into overlapping windows.
2. BM25 finds exact names such as `delta.checkpointPolicy`. Vectors find the same idea in
   other words.
3. Reciprocal rank fusion merges both lists by position, because their scores are not
   comparable.
4. A cross-encoder reads the 30 best candidates next to the question and reorders them.
5. Claude answers in claims, each with a source id and a quote. Code checks every quote.
   If one fails, the model gets one retry. Claims that still fail are dropped, and an
   answer with none left becomes a refusal.

## How it is measured

There are 60 questions: 18 with an exact identifier, 18 in different words from the docs,
16 that ask for a number or version, and 8 the docs cannot answer. A retrieved chunk counts
only if it contains a passage that proves the answer.

After a first run, the misses were reviewed. Four questions had valid passages missing from
the answer key, and those were added. All other misses stayed as misses.

## Decisions

| Decision | Reason |
|---|---|
| Vectors in a NumPy array, not a vector database | There are fewer than 1,000 chunks. An exact search takes milliseconds, and a hosted index would add an account and a network call |
| Local embeddings and reranker | Anyone can reproduce the retrieval table without an API key |
| Quotes checked by string match, not by a second model | It costs nothing, always gives the same result, and cannot approve an invented quote |
| Dotted names indexed whole and in parts | `delta.appendOnly` matches the exact property and also a search for "appendOnly" |

## Limits

- The questions were written from the docs themselves, so they may favor how the docs are
  organized. Real user questions would be a harder test.
- 52 retrieval questions is a small set. Read the interval, not only the average.
- A real quote can still be used to support a wrong conclusion. The check proves the source
  says those words, not that the claim follows from them.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads two small open models.

```bash
uv sync
uv run pytest
uv run python -m evaluation.retrieval     # no API key needed
```

Answers need an Anthropic key in `.env` (see `.env.example`):

```bash
uv run python -m evaluation.answers --limit 5
uv run uvicorn grounded_docs.api:app
curl localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How many clustering columns can a table have?"}'
```

The model is `claude-haiku-5-5`. Set `GROUNDED_DOCS_MODEL` to try another one.

## License

Code is MIT. The docs in `data/` belong to the Delta Lake project, under Apache 2.0. See
[NOTICE](NOTICE).
