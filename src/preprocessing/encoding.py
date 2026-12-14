import json
from pathlib import Path

import numpy as np


VOCAB_PATH = Path("data/artifacts/char_vocab_v1.json")
MAX_LEN = 128


def load_char_vocab(vocab_path: Path = VOCAB_PATH) -> dict[str, int]:
    """Load the character vocabulary from a JSON file."""
    with open(vocab_path, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    return vocab


def encode_url(
    url: str,
    vocab: dict[str, int],
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """
    Encode a canonical URL into a fixed-length character sequence.

    PAD token ID: 0
    UNK token ID: 1
    """
    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    pad_id = vocab["<PAD>"]
    unk_id = vocab["<UNK>"]

    char_ids = [vocab.get(char, unk_id) for char in url[:max_len]]

    # Pad sequences shorter than max_len
    char_ids.extend([pad_id] * (max_len - len(char_ids)))

    return np.array(char_ids, dtype=np.int32)
