# Sophos Greek Literature Corpus V2

## Dataset Information

- Dataset name: Sophos Greek Literature Corpus
- Version: 0.2.0
- Language: English
- Status: Under development
- Domain: Ancient Greek literature

## Objective

To develop a diverse, high-quality literary corpus for pretraining the Sophos language model from scratch and supporting future knowledge retrieval and semantic search.

## Initial Dataset

The initial corpus contains six literary works imported from dataset version 0.1.0.

## Target Dataset

- Approximately 40–60 literary works
- Approximately 2–5 million words
- Verified source and translation metadata
- Document-level dataset splitting
- Duplicate and contamination detection

## Categories

- Mythology
- Philosophy
- History
- Drama
- Biography
- Fables
- Other literature

## Data Sources

- Project Gutenberg
- Internet Archive
- Perseus Digital Library
- Other verified literary repositories

## Limitations

The initial documents were manually acquired and previously edited. Their edition metadata, source URLs and copyright status require further verification.

The proposed dataset size and category distribution are experimental targets.

## Processing Status

- [x] Dataset versioning initialized
- [ ] Literature acquisition
- [ ] Text cleaning and normalization
- [ ] Source verification
- [ ] Duplicate detection
- [ ] Exploratory data analysis
- [ ] Dataset splitting
- [ ] Final validation

## Editorial Cleaning Policy

The Sophos v2 corpus uses a hybrid manual and automated cleaning pipeline.

- Extensive introductory commentary is removed where reliable section boundaries are established.
- Confirmed scanning artifacts are repaired using targeted rules.
- Original literary passages, punctuation, poetry, dialogue and Greek transliteration are preserved.
- Multi-work collections remain intact.
- Raw documents and pre-correction backups are preserved.
- Editorial corrections are recorded with word counts and SHA-256 fingerprints.

### Known Limitations

- Some scholarly introductions, footnotes and annotations remain.
- The introductory section of the Hesiod and Homerica collection is retained because its end boundary has not been verified.
- Chapter summaries may contain translator-authored material.
- Source provenance and translation copyright verification remain pending.

The dataset is not guaranteed to contain exclusively primary literary material.