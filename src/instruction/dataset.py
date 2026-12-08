
import torch
from torch.utils.data import Dataset


class InstructionDataset(Dataset):

    def __init__(self, records):
        if not records:
            raise ValueError("Empty instruction dataset")

        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        input_ids = torch.tensor(
            record["input_ids"],
            dtype=torch.long
        )

        labels = torch.tensor(
            record["labels"],
            dtype=torch.long
        )

        if len(input_ids) != len(labels):
            raise ValueError("Sequence length mismatch")

        if len(input_ids) < 2:
            raise ValueError("Sequence too short")

        return input_ids[:-1], labels[1:]


def collate_instruction_batch(batch):

    max_length = max(
        len(inputs) for inputs, _ in batch
    )

    batch_size = len(batch)

    inputs = torch.full(
        (batch_size, max_length),
        fill_value=0,
        dtype=torch.long
    )

    targets = torch.full(
        (batch_size, max_length),
        fill_value=-100,
        dtype=torch.long
    )

    for index, (x, y) in enumerate(batch):
        inputs[index, :len(x)] = x
        targets[index, :len(y)] = y

    return inputs, targets
