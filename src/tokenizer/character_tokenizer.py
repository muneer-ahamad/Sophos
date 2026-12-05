
import json
from pathlib import Path


class CharacterTokenizer:

    SPECIAL_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>"
    ]

    def __init__(self):

        self.stoi = {}
        self.itos = {}

        self.is_trained = False

    def train(self, text: str):

        """Build a vocabulary from training text."""

        if not text:
            raise ValueError("Training text is empty")

        characters = sorted(set(text))

        vocabulary = (
            self.SPECIAL_TOKENS + characters
        )

        self.stoi = {
            token: index
            for index, token in enumerate(vocabulary)
        }

        self.itos = {
            index: token
            for token, index in self.stoi.items()
        }

        self.is_trained = True

    @property
    def vocab_size(self):

        return len(self.stoi)

    @property
    def pad_id(self):

        return self.stoi["<PAD>"]

    @property
    def unk_id(self):

        return self.stoi["<UNK>"]

    @property
    def bos_id(self):

        return self.stoi["<BOS>"]

    @property
    def eos_id(self):

        return self.stoi["<EOS>"]

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False
    ) -> list[int]:

        """Convert text into integer token IDs."""

        self._check_trained()

        token_ids = []

        if add_bos:
            token_ids.append(self.bos_id)

        for character in text:

            token_id = self.stoi.get(
                character,
                self.unk_id
            )

            token_ids.append(token_id)

        if add_eos:
            token_ids.append(self.eos_id)

        return token_ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True
    ) -> str:

        """Convert integer token IDs into text."""

        self._check_trained()

        characters = []

        for token_id in token_ids:

            if token_id not in self.itos:
                raise ValueError(
                    f"Invalid token ID: {token_id}"
                )

            token = self.itos[token_id]

            if skip_special_tokens:

                if token in [
                    "<PAD>",
                    "<BOS>",
                    "<EOS>"
                ]:
                    continue

                if token == "<UNK>":
                    characters.append("\ufffd")
                    continue

            characters.append(token)

        return "".join(characters)

    def save(self, filepath):

        """Save the trained vocabulary as JSON."""

        self._check_trained()

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "tokenizer_type": "character",
            "version": "0.1.0",
            "vocab_size": self.vocab_size,
            "special_tokens": self.SPECIAL_TOKENS,
            "vocabulary": self.stoi
        }

        filepath.write_text(
            json.dumps(
                data,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filepath):

        """Restore a previously trained tokenizer."""

        filepath = Path(filepath)

        data = json.loads(
            filepath.read_text(encoding="utf-8")
        )

        if data["tokenizer_type"] != "character":
            raise ValueError("Incorrect tokenizer type")

        tokenizer = cls()

        tokenizer.stoi = data["vocabulary"]

        tokenizer.itos = {
            index: token
            for token, index in tokenizer.stoi.items()
        }

        tokenizer.is_trained = True

        return tokenizer

    def _check_trained(self):

        if not self.is_trained:
            raise RuntimeError(
                "Tokenizer has not been trained"
            )
