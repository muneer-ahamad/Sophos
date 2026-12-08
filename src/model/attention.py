
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):

    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.0
    ):

        super().__init__()

        if min(n_embd, head_size, block_size) <= 0:
            raise ValueError(
                "Dimensions must be positive"
            )

        self.head_size = head_size
        self.block_size = block_size

        self.key = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        self.query = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        self.value = nn.Linear(
            n_embd,
            head_size,
            bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(
                    block_size,
                    block_size,
                    dtype=torch.bool
                )
            )
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        return_attention=False
    ):

        B, T, C = x.shape

        if T == 0 or T > self.block_size:
            raise ValueError(
                "Invalid sequence length"
            )

        # Project input embeddings into
        # queries, keys and values.

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # Calculate scaled attention scores.

        weights = (
            q @ k.transpose(-2, -1)
        ) * (self.head_size ** -0.5)

        # Prevent access to future tokens.

        weights = weights.masked_fill(
            ~self.tril[:T, :T],
            float("-inf")
        )

        # Convert scores into probabilities.

        weights = F.softmax(
            weights,
            dim=-1
        )

        # Aggregate value vectors.

        output = self.dropout(weights) @ v

        if return_attention:
            return output, weights

        return output


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0
    ):

        super().__init__()
        
        if min(n_embd, n_head, block_size) <= 0:
            raise ValueError(
                "Dimensions must be positive"
            )

        if n_embd % n_head != 0:
            raise ValueError(
                "Embedding dimension must be "
                "divisible by number of heads"
            )

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.block_size = block_size

        # Create independent attention heads.

        self.heads = nn.ModuleList([
            AttentionHead(
                n_embd=n_embd,
                head_size=self.head_size,
                block_size=block_size,
                dropout=dropout
            )
            for _ in range(n_head)
        ])

        # Mix information from different heads.

        self.proj = nn.Linear(
            n_embd,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    
    def forward(self, x, return_attention=False):

        # Preserve the original implementation when
        # attention maps are explicitly requested.
        B, T, C = x.shape

        if T > self.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds "
                f"block size {self.block_size}"
            )
        if return_attention:

            outputs = []
            attention_weights = []

            for head in self.heads:

                output, weights = head(
                    x,
                    return_attention=True
                )

                outputs.append(output)
                attention_weights.append(weights)

            output = torch.cat(outputs, dim=-1)

            output = self.dropout(
                self.proj(output)
            )

            weights = torch.stack(
                attention_weights,
                dim=1
            )

            return output, weights

        # Combine the individual head projections.

        q = torch.stack(
            [head.query(x) for head in self.heads],
            dim=1
        )

        k = torch.stack(
            [head.key(x) for head in self.heads],
            dim=1
        )

        v = torch.stack(
            [head.value(x) for head in self.heads],
            dim=1
        )

        dropout_p = (
            self.heads[0].dropout.p
            if self.training
            else 0.0
        )

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True
        )

        B, H, T, D = output.shape

        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(B, T, H * D)
        )

        return self.dropout(
            self.proj(output)
        )

