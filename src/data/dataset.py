
from pathlib import Path

import torch
from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):

    def __init__(
        self,
        tokens: torch.Tensor,
        block_size: int
    ):

        if tokens.ndim != 1:
            raise ValueError(
                "Tokens must be a 1D tensor"
            )

        if tokens.dtype != torch.long:
            raise ValueError(
                "Tokens must have dtype torch.long"
            )

        if block_size <= 0:
            raise ValueError(
                "Block size must be positive"
            )

        if len(tokens) <= block_size:
            raise ValueError(
                "Dataset must contain more tokens "
                "than the block size"
            )

        self.tokens = tokens
        self.block_size = block_size

    def __len__(self):

        return len(self.tokens) - self.block_size

    def __getitem__(self, index):

        if index < 0 or index >= len(self):
            raise IndexError(
                "Dataset index out of range"
            )

        x = self.tokens[
            index:index + self.block_size
        ]

        y = self.tokens[
            index + 1:index + self.block_size + 1
        ]

        return x, y

    @classmethod
    def from_file(cls, filepath, block_size):

        filepath = Path(filepath)

        tokens = torch.load(
            filepath,
            map_location="cpu",
            weights_only=True
        )

        return cls(tokens, block_size)

    def get_batch(
        self,
        batch_size: int,
        device="cpu",
        generator=None
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        indices = torch.randint(
            low=0,
            high=len(self),
            size=(batch_size,),
            generator=generator
        )

        samples = [
            self[index.item()]
            for index in indices
        ]

        x = torch.stack([
            sample[0] for sample in samples
        ])

        y = torch.stack([
            sample[1] for sample in samples
        ])

        return x.to(device), y.to(device)
