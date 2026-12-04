# Sophos Corpus

## Dataset Overview

Sophos Corpus v0.1.0 is an English-language literary dataset designed for training a domain-specific generative language model from scratch.

## Dataset Composition

- The Iliad — Homer
- The Odyssey — Homer
- The Republic — Plato
- Apology — Plato
- Symposium — Plato
- Aesop's Fables — Aesop

## Data Source

Literary texts were manually collected from the Internet Archive and stored locally.

Individual source URLs, translation details and copyright status require verification.

## Dataset Statistics

- Documents: 6
- Words: 563,160
- Characters: 3,032,604
- Unique characters: 92
- Unique words: 17,292

Statistics reflect the initial cleaned corpus and may change with further preprocessing.

## Preprocessing

- Manual removal of non-literary content
- Unicode NFC normalization
- Whitespace normalization
- Control character removal
- Exact document deduplication using SHA-256
- Automated data validation

## Dataset Splits

Document-level splitting is used to prevent identical documents from appearing across multiple splits.

| Split | Documents | Words |
|---|---:|---:|
| Training | 4 | 521,242 |
| Validation | 1 | 25,822 |
| Testing | 1 | 16,096 |

## Intended Use

Training and evaluating small experimental autoregressive language models specializing in ancient Greek literature.

## Limitations

- Limited corpus size and author diversity
- Potential scanning and transcription artifacts
- Historical English translation styles
- Underrepresentation of fables, drama and historical literature
- Evaluation restricted to unseen philosophical works
- No conversational instruction data
- Near-duplicate passage detection not yet implemented

## Licensing

Individual translations and editions must be verified before dataset redistribution.

## Future Improvements

Expand literary coverage, verify source metadata, implement near-duplicate detection, improve evaluation diversity and construct a literature-grounded instruction dataset.