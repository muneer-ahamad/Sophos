
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(
        self,
        n_embd: int,
        dropout: float = 0.0,
        expansion_factor: int = 4
    ):

        super().__init__()

        if n_embd <= 0:
            raise ValueError(
                "Embedding dimension must be positive"
            )

        if expansion_factor <= 0:
            raise ValueError(
                "Expansion factor must be positive"
            )

        self.n_embd = n_embd
        self.hidden_dim = n_embd * expansion_factor

        self.net = nn.Sequential(

            nn.Linear(
                n_embd,
                self.hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                self.hidden_dim,
                n_embd
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)
