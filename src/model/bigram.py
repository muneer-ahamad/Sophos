
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size: int):

        super().__init__()

        if vocab_size <= 0:
            raise ValueError(
                "Vocabulary size must be positive"
            )

        self.vocab_size = vocab_size

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # idx: (B, T)
        # logits: (B, T, vocab_size)

        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 1.0
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive"
            )

        if max_new_tokens < 0:
            raise ValueError(
                "Token count cannot be negative"
            )

        for _ in range(max_new_tokens):

            # Bigram prediction needs only
            # the most recent token.

            logits, _ = self(idx[:, -1:])

            logits = logits[:, -1, :]

            logits = logits / temperature

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx
