"""Local embeddings for document chunks and search queries."""

from collections.abc import Sequence


class EmbeddingModel:
    """Represent the model used to embed chunks and queries in one vector space."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalized embedding per input text in the original order."""
        batch = [texts] if isinstance(texts, str) else list(texts)
        if not batch:
            return []

        vectors = self._model.encode(
            batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
