# Sophos — Greek Literature AI Assistant

Sophos is an independently developed, domain-specific AI assistant for exploring ancient Greek literature, mythology, philosophy and history.

The project investigates building a language model and literary retrieval system from scratch, without relying on external generative LLM APIs.

## Features

- Custom decoder-only Transformer implemented in PyTorch.
- Character-level and byte-level BPE tokenizers.
- Language model pretraining and instruction fine-tuning.
- Corpus-trained Word2Vec embeddings.
- BM25 retrieval, query expansion and passage reranking.
- Source-grounded literary evidence extraction.
- FastAPI backend and React + TypeScript frontend.
- Local conversation storage using SQLite.
- Docker deployment configuration.

## Engineering Results

| Metric | Result |
|---|---:|
| Corpus size | 1,844,356 words |
| Transformer parameters | 5,914,112 |
| Scheduled pretraining tokens | 49,152,000 |
| BPE vocabulary | 4,096 |
| Context length | 512 tokens |
| Indexed literary passages | 21,874 |
| Embedding dimensions | 128 |
| Source Hit@5 | 100% |
| Response source accuracy | 91.67% |
| Uncached mean response latency | 38.62 ms |
| Cached mean response latency | 0.50 ms |
| Existing automated tests passed | 325 |

Retrieval metrics were measured on a small development benchmark and do not represent independent factual answer accuracy.

## Architecture

The default assistant uses lexical retrieval, passage reranking and extractive evidence selection. The independently trained GPT model is preserved as an experimental component.

## Limitations

The custom language model does not yet produce sufficiently reliable factual or conversational responses. The deployed assistant therefore retrieves literary evidence instead of relying on unrestricted text generation.

Retrieved passages may be incomplete, irrelevant or contain editorial commentary. Corpus coverage and translation rights require further review before public distribution.

## Running Locally

Build the React frontend and launch the FastAPI server using `run_sophos.ps1`.

The application is available at `http://127.0.0.1:8000/app`.

## Future Work

- Improve passage-level answer relevance.
- Expand the verified literary corpus.
- Develop higher-quality grounded instruction datasets.
- Improve generative question answering.
- Introduce independent evaluation benchmarks.
- Add authentication for public multi-user deployment.