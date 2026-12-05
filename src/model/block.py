
import torch
import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.feedforward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        expansion_factor: int = 4
    ):

        super().__init__()

        self.attention = MultiHeadAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout
        )

        self.feedforward = FeedForward(
            n_embd=n_embd,
            dropout=dropout,
            expansion_factor=expansion_factor
        )

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(
        self,
        x,
        return_attention=False
    ):

        if return_attention:

            attention_output, weights = (
                self.attention(
                    self.ln1(x),
                    return_attention=True
                )
            )

            x = x + attention_output

            x = x + self.feedforward(
                self.ln2(x)
            )

            return x, weights

        # Attention and residual connection

        x = x + self.attention(
            self.ln1(x)
        )

        # Feed-forward and residual connection

        x = x + self.feedforward(
            self.ln2(x)
        )

        return x
