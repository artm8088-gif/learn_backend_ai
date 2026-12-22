from enum import StrEnum

from google import genai
from google.genai import types
from langfuse import observe

from app.config import settings


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


@observe
def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=settings.CHAT_MODEL_API_KEY) as client:
        response = client.models.embed_content(
            model=settings.EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.EMBEDDING_DIMENSIONS,
            ),
        )

    return [embedding.values for embedding in response.embeddings]
