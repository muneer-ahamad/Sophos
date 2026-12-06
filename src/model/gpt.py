
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.block import TransformerBlock


class SophosGPT(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
        expansion_factor: int = 4,
        weight_tying: bool = True
    ):

        super().__init__()

        # Configuration validation

        if vocab_size <= 0:
            raise ValueError("Vocabulary size must be positive")

        if block_size <= 0:
            raise ValueError("Block size must be positive")

        if n_embd <= 0:
            raise ValueError("Embedding dimension must be positive")

        if n_head <= 0:
            raise ValueError("Number of heads must be positive")

        if n_layer <= 0:
            raise ValueError("Number of layers must be positive")

        if n_embd % n_head != 0:
            raise ValueError(
                "Embedding dimension must be divisible "
                "by number of heads"
            )

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.weight_tying = weight_tying

        # Token embeddings

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        # Positional embeddings

        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        self.embedding_dropout = nn.Dropout(dropout)

        # Transformer blocks

        self.blocks = nn.ModuleList([

            TransformerBlock(
                n_embd=n_embd,
                n_head=n_head,
                block_size=block_size,
                dropout=dropout,
                expansion_factor=expansion_factor
            )

            for _ in range(n_layer)

        ])

        # Final layer normalization

        self.ln_f = nn.LayerNorm(n_embd)

        # Language modeling head

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size,
            bias=False
        )

        # Initialize model parameters

        self.apply(self._init_weights)

        # Share token embedding and output weights

        if weight_tying:

            self.lm_head.weight = (
                self.token_embedding_table.weight
            )

    @staticmethod
    def _init_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(
        self,
        idx,
        targets=None,
        return_attention=False
    ):

        if idx.ndim != 2:
            raise ValueError(
                "Input must have shape (B, T)"
            )

        B, T = idx.shape

        if T == 0:
            raise ValueError("Input sequence is empty")

        if T > self.block_size:
            raise ValueError(
                "Sequence exceeds model context length"
            )

        # Token embeddings: (B, T, C)

        token_embeddings = (
            self.token_embedding_table(idx)
        )

        # Position embeddings: (T, C)

        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = (
            self.position_embedding_table(positions)
        )

        # Combine embeddings

        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        # Transformer processing

        attention_maps = []

        for block in self.blocks:

            if return_attention:

                x, weights = block(
                    x,
                    return_attention=True
                )

                attention_maps.append(weights)

            else:

                x = block(x)

        # Final normalization

        x = self.ln_f(x)

        # Logits: (B, T, vocab_size)

        logits = self.lm_head(x)

        # Optional training loss

        loss = None

        if targets is not None:

            if targets.shape != idx.shape:
                raise ValueError(
                    "Targets must match input shape"
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

        if return_attention:

            return logits, loss, attention_maps

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        blocked_token_ids=None
    ):

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")

        if max_new_tokens < 0:
            raise ValueError("Token count cannot be negative")

        if idx.ndim != 2 or idx.shape[1] == 0:
            raise ValueError("A nonempty prompt is required")

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")

        blocked = set(blocked_token_ids or [])

        if any(
            token < 0 or token >= self.vocab_size
            for token in blocked
        ):
            raise ValueError("Invalid blocked token ID")

        if len(blocked) >= self.vocab_size:
            raise ValueError("Cannot block the entire vocabulary")

        was_training = self.training

        self.eval()

        try:

            for _ in range(max_new_tokens):

                # Crop input to the context window

                idx_cond = idx[:, -self.block_size:]

                logits, _ = self(idx_cond)

                # Only the final position predicts
                # the next generated token

                logits = logits[:, -1, :]

                logits = logits / temperature

                # Suppress unwanted special tokens

                if blocked:

                    logits[:, sorted(blocked)] = float("-inf")

                # Optional top-k filtering

                if top_k is not None:

                    k = min(
                        top_k,
                        self.vocab_size - len(blocked)
                    )

                    values, _ = torch.topk(
                        logits,
                        k
                    )

                    threshold = values[:, -1:]

                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf")
                    )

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

        finally:

            self.train(was_training)

        return idx

    def count_parameters(self):

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
