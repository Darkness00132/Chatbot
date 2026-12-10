import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EmbeddingConfig


class TextEmbedder:
    def __init__(self, model_name: str = EmbeddingConfig.MODEL_NAME) -> None:
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name, local_files_only=False)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        prefixed = []
        for text in texts:
            prefixed.append(EmbeddingConfig.PASSAGE_PREFIX + text)

        embeddings = self.model.encode(
            prefixed,
            batch_size=EmbeddingConfig.BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode(
            [EmbeddingConfig.QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype=np.float32)
