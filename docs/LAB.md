# Lab: RAG híbrido com citações verificadas

Faça na ordem. A previsão só vale antes de ver o resultado.

## 1. Previsão

| # | pergunta | meu palpite | por quê |
|---|---|---|---|
| 1 | Em perguntas com nome exato (`delta.checkpointPolicy`), quem acha mais: BM25 ou vetor? | | |
| 2 | E em perguntas com outras palavras ("meu job gravou milhares de arquivos pequenos")? | | |
| 3 | O híbrido sempre ganha dos dois separados? | | |
| 4 | Quantos pontos o reranker soma no recall@5, e quanto custa em latência? | | |

## 2. Mão na massa

Três funções. A docstring de cada uma traz as regras e um exemplo.

| ordem | função | arquivo | teste |
|---|---|---|---|
| 1 | `window_spans` | `src/grounded_docs/chunking.py` | `uv run pytest tests/test_chunking.py` |
| 2 | `reciprocal_rank_fusion` | `src/grounded_docs/fusion.py` | `uv run pytest tests/test_fusion.py` |
| 3 | `verify_claims` | `src/grounded_docs/citations.py` | `uv run pytest tests/test_citations.py` |

A `window_spans` é parecida com a `fixed_size` do L3, com uma diferença: ela para quando
chega ao fim do texto, sem devolver uma última janela que só repete a anterior.

## 3. Experimento

```bash
uv run pytest
uv run python -m evaluation.retrieval
```

O segundo comando preenche a tabela do README.

## 4. Previsão x realidade

| # | palpite | real | acertei? | o que eu não tinha considerado |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

## 5. Explique com suas palavras

- Por que somar a nota do BM25 com o cosseno não funciona, e a RRF funciona?
- O que a checagem de citação garante, e o que ela não garante?
