import os
import sys
from enum import StrEnum
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pgvector import Vector
from pgvector.psycopg import register_vector

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768
BASE_DIR = Path(__file__).resolve().parent
DATABASE_URL = os.environ["DATABASE_URL"]


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: str, task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS,
            ),
        )
    return [embegging.values for embegging in response.embeddings]


def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    path_texts = [doc.read_text() for doc in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks(
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS})
            )
        """)
        register_vector(conn)

        vectors = embed(
            texts=path_texts, task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT
        )

        for text, vector in zip(path_texts, vectors):
            conn.execute(
                """
                INSERT INTO chunks (content, embedding) VALUES (%s, %s) 
                """,
                (text, Vector(vector)),
            )


def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)

        question_vector = Vector(
            embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0]
        )

        return conn.execute(
            """
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, top_k),
        ).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы")
        return

    while True:
        question = input("Введите вопрос: ")

        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}")
            print(content)
            print("---------------------")


if __name__ == "__main__":
    main()
