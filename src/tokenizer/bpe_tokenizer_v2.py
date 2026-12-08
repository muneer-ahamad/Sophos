
import json
import re

from collections import Counter
from functools import lru_cache
from pathlib import Path


class BPETokenizer:

    SPECIAL_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>"
    ]

    BYTE_OFFSET = 4
    BASE_VOCAB_SIZE = 260

    PATTERN = (
        r" ?[^\W\d_]+"
        r"| ?\d+"
        r"| ?[^\w\s]+"
        r"|_"
        r"|\s+"
    )

    def __init__(self):

        self.merges = {}
        self.vocab = {}
        self.is_trained = False

        self._initialize_vocab()

    def _initialize_vocab(self):

        self.vocab = {
            index: token.encode("utf-8")
            for index, token in enumerate(
                self.SPECIAL_TOKENS
            )
        }

        for byte in range(256):

            self.vocab[
                byte + self.BYTE_OFFSET
            ] = bytes([byte])

    @property
    def vocab_size(self):

        return len(self.vocab)

    @property
    def pad_id(self):

        return 0

    @property
    def unk_id(self):

        return 1

    @property
    def bos_id(self):

        return 2

    @property
    def eos_id(self):

        return 3

    @classmethod
    def pretokenize(cls, text):

        return re.findall(cls.PATTERN, text)

    @classmethod
    def text_to_bytes(cls, text):

        return tuple(
            byte + cls.BYTE_OFFSET
            for byte in text.encode("utf-8")
        )

    @staticmethod
    def get_pair_counts(frequencies):

        counts = Counter()

        for sequence, frequency in frequencies.items():

            for pair in zip(
                sequence,
                sequence[1:]
            ):

                counts[pair] += frequency

        return counts

    @staticmethod
    def merge_sequence(sequence, pair, new_id):

        result = []

        index = 0

        while index < len(sequence):

            if (
                index + 1 < len(sequence)
                and sequence[index] == pair[0]
                and sequence[index + 1] == pair[1]
            ):

                result.append(new_id)

                index += 2

            else:

                result.append(sequence[index])

                index += 1

        return tuple(result)

    def train(
        self,
        text,
        vocab_size=2048,
        min_frequency=2,
        verbose=True
    ):

        if not text:

            raise ValueError(
                "Training text cannot be empty"
            )

        if vocab_size < self.BASE_VOCAB_SIZE:

            raise ValueError(
                "Vocabulary size must be at least 260"
            )

        if min_frequency < 1:

            raise ValueError(
                "Minimum frequency must be positive"
            )

        self.is_trained = False

        self.merges.clear()

        self._initialize_vocab()

        self._encode_piece.cache_clear()

        pieces = self.pretokenize(text)

        frequencies = Counter(
            self.text_to_bytes(piece)
            for piece in pieces
        )

        del pieces

        total_merges = (
            vocab_size - self.BASE_VOCAB_SIZE
        )

        for iteration in range(total_merges):

            pair_counts = self.get_pair_counts(
                frequencies
            )

            if not pair_counts:

                break

            # Deterministic tie-breaking:
            # highest frequency, then smallest pair.
            pair = min(
                pair_counts,
                key=lambda p: (
                    -pair_counts[p],
                    p
                )
            )

            frequency = pair_counts[pair]

            if frequency < min_frequency:

                break

            new_id = self.vocab_size

            self.merges[pair] = new_id

            self.vocab[new_id] = (
                self.vocab[pair[0]]
                + self.vocab[pair[1]]
            )

            updated = Counter()

            for sequence, count in frequencies.items():

                merged = self.merge_sequence(
                    sequence,
                    pair,
                    new_id
                )

                updated[merged] += count

            frequencies = updated

            if verbose and (
                iteration == 0
                or (iteration + 1) % 100 == 0
                or iteration + 1 == total_merges
            ):

                token = self.vocab[new_id]

                print(
                    f"Merge {iteration + 1:4d}/"
                    f"{total_merges} | "
                    f"ID: {new_id:4d} | "
                    f"Frequency: {frequency:7d} | "
                    f"Token: {token!r}",
                    flush=True
                )

        self.is_trained = True

    @lru_cache(maxsize=50000)
    def _encode_piece(self, piece):

        sequence = self.text_to_bytes(piece)

        while len(sequence) > 1:

            pairs = zip(
                sequence,
                sequence[1:]
            )

            candidates = [
                pair
                for pair in pairs
                if pair in self.merges
            ]

            if not candidates:

                break

            # Apply the earliest learned merge first.
            pair = min(
                candidates,
                key=self.merges.__getitem__
            )

            sequence = self.merge_sequence(
                sequence,
                pair,
                self.merges[pair]
            )

        return sequence

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False
    ):

        self._check_trained()

        token_ids = []

        if add_bos:

            token_ids.append(self.bos_id)

        for piece in self.pretokenize(text):

            token_ids.extend(
                self._encode_piece(piece)
            )

        if add_eos:

            token_ids.append(self.eos_id)

        return token_ids

    def decode(
        self,
        token_ids,
        skip_special_tokens=True,
        errors="replace"
    ):

        self._check_trained()

        chunks = []

        for token_id in token_ids:

            if token_id not in self.vocab:

                raise ValueError(
                    f"Invalid token ID: {token_id}"
                )

            if (
                skip_special_tokens
                and token_id < self.BYTE_OFFSET
            ):

                continue

            chunks.append(
                self.vocab[token_id]
            )

        return b"".join(chunks).decode(
            "utf-8",
            errors=errors
        )

    def save(self, filepath):

        self._check_trained()

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "tokenizer_type": "byte_level_bpe",
            "version": "0.1.0",
            "vocab_size": self.vocab_size,
            "special_tokens": self.SPECIAL_TOKENS,
            "pattern": self.PATTERN,
            "merges": [
                [left, right, new_id]
                for (left, right), new_id
                in self.merges.items()
            ]
        }

        filepath.write_text(
            json.dumps(data, indent=4),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filepath):

        data = json.loads(
            Path(filepath).read_text(
                encoding="utf-8"
            )
        )

        if data["tokenizer_type"] != "byte_level_bpe":

            raise ValueError(
                "Incorrect tokenizer type"
            )

        if data["version"] != "0.1.0":

            raise ValueError(
                "Unsupported tokenizer version"
            )

        if data["pattern"] != cls.PATTERN:

            raise ValueError(
                "Pretokenization pattern mismatch"
            )

        if data["special_tokens"] != cls.SPECIAL_TOKENS:

            raise ValueError(
                "Special token mismatch"
            )

        tokenizer = cls()

        for left, right, new_id in data["merges"]:

            pair = (left, right)

            if new_id != tokenizer.vocab_size:

                raise ValueError(
                    "Non-contiguous merge IDs"
                )

            if (
                left < cls.BYTE_OFFSET
                or right < cls.BYTE_OFFSET
                or left not in tokenizer.vocab
                or right not in tokenizer.vocab
            ):

                raise ValueError(
                    "Invalid merge references"
                )

            if pair in tokenizer.merges:

                raise ValueError(
                    "Duplicate merge pair"
                )

            tokenizer.merges[pair] = new_id

            tokenizer.vocab[new_id] = (
                tokenizer.vocab[left]
                + tokenizer.vocab[right]
            )

        if tokenizer.vocab_size != data["vocab_size"]:

            raise ValueError(
                "Vocabulary size mismatch"
            )

        tokenizer.is_trained = True

        return tokenizer

    def _check_trained(self):

        if not self.is_trained:

            raise RuntimeError(
                "Tokenizer has not been trained"
            )
