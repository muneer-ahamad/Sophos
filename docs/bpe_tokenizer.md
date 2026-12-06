# Sophos Byte-Level BPE Tokenizer

## Overview

Sophos implements a custom byte-level Byte Pair Encoding tokenizer from scratch using Python standard-library components.

## Configuration

- Version: 0.1.0
- Vocabulary size: 2,048
- Special tokens: 4
- Base UTF-8 byte tokens: 256
- Learned merges: 1,788
- Minimum pair frequency: 2
- Dataset version: 0.1.0
- Training time: 111.58 seconds

## Implementation

The tokenizer uses regex-based pre-tokenization, frequency-weighted adjacent-pair counting, deterministic merge selection, ordered merge application, LRU encoding caching and JSON serialization.

## Experimental Results

| Metric | Training | Validation |
|---|---:|---:|
| Character tokens | 2,808,805 | 137,536 |
| BPE tokens | 1,296,775 | 69,018 |
| Compression ratio | 2.1660x | 1.9928x |
| Token reduction | 53.83% | 49.82% |
| Unknown tokens | 0 | 0 |

Lossless UTF-8 reconstruction was verified on the training and validation corpora and multilingual examples.

## Limitations

- Whitespace is pre-tokenized separately from words.
- Training recomputes pair frequencies after each merge.
- The corpus contains limited linguistic diversity.
- Unseen byte tokens may lack learned language model representations.
- Tokenization does not imply semantic understanding.
- The tokenizer is incompatible with existing character-level model checkpoints.

## Future Improvements

- Expand and audit the Greek literature corpus.
- Investigate whitespace-aware pre-tokenization.
- Compare multiple vocabulary sizes.
- Benchmark tokenization performance.
- Train an upgraded transformer using BPE tokens.
- Evaluate language modeling performance using bits per byte.