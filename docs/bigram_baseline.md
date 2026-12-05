# Sophos Bigram Language Model

## Overview

The first neural language model developed for Sophos is a character-level bigram model implemented from scratch using PyTorch. It establishes a statistical baseline for subsequent transformer architectures.

## Architecture

- Model: Bigram Language Model
- Vocabulary size: 87
- Trainable parameters: 7,569
- Embedding dimensions: 87 × 87
- Attention layers: None
- Prediction objective: Next-token prediction

## Training Configuration

- Dataset version: 0.1.0
- Training tokens: 2,808,805
- Batch size: 32
- Block size: 64
- Optimizer: AdamW
- Learning rate: 0.01
- Training iterations: 5,000
- Random seed: 42
- Device: CPU

## Training Results

| Metric | Value |
|---|---:|
| Initial training loss | 4.9461 |
| Initial validation loss | 4.9505 |
| Final training loss | 2.3937 |
| Final validation loss | 2.5409 |
| Best sampled validation loss | 2.5324 |
| Best sampled validation perplexity | 12.58 |
| Best checkpoint iteration | 2,000 |
| Training duration | 10.56 seconds |

## Full Dataset Evaluation

Results are recorded in `experiments/bigram/evaluation_report.json`.

## Observations

The model successfully learned character-level statistical patterns. Validation loss reached its minimum at iteration 2,000, followed by a slight increase despite continued improvement in training loss.

Generated text contains English-like character combinations but lacks coherent sentences and contextual understanding.

## Limitations

- Predictions depend only on the immediately preceding token.
- No attention mechanism or positional representations.
- No demonstrated semantic understanding.
- Validation contains 1,272 unknown characters represented as UNK tokens.
- Training sequences may cross document boundaries.
- The corpus contains only six literary works.
- Special tokens are not explicitly trained as prediction targets.
- Dataset source and translation licensing require verification before redistribution.

## Conclusion

The bigram model establishes a lightweight, reproducible baseline for evaluating future Sophos transformer architectures.