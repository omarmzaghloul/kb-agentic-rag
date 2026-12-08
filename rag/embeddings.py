"""Shared embedding interface for document chunks and search queries."""

from collections.abc import Sequence


class EmbeddingModel:
    """Represent the model used to embed chunks and queries in one vector space."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding per input text in the original order."""
        # TODO: Encode document chunks and queries using the chosen model.
        raise NotImplementedError
