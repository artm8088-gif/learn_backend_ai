from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Chunk


def search_from_chunks(db: Session, vector: list[float], top_k: int = 3):
    """
    db: активная сессия которая йилдится
    vector: вектор запроса который поступает от пользователя

    ищем подходящие ответы из нашей документации которые потом съест llm-ка
    """
    distance = Chunk.embedding.cosine_distance(vector)
    stmt = (
        select(Chunk.id, Chunk.content, distance)
        .order_by(distance)
        .where(distance <= settings.MAX_DISTANCE)
        .limit(top_k)
    )
    return db.execute(stmt).all()


def add_chunks(db: Session, texts: list[str], vectors: list[list[float]]):
    """
    db: активная сессия которая йилдится
    texts: Список текстовых фрагментов (чанков).
    vectors: Список эмбеддингов, соответствующий текстам по индексу.
    создаем чанки для нашей rag системы
    """
    new_chunk = [
        Chunk(content=text, embedding=vector) for text, vector in zip(texts, vectors)
    ]
    db.add_all(new_chunk)
