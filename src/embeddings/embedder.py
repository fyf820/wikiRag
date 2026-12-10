from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...
