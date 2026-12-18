from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ai.embedding import EmbeddingTaskType, embed
from app.config import BASE_DIR
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks


def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

    chunks = []

    for text in texts:
        chunks.extend(
            splitter.split_text(text)
        )  # extend функция для list она добавялет к условному концу списка переданные тексат

    vectors = embed(chunks, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal.begin() as db:
        add_chunks(db, chunks, vectors)

    print(f"Проиндексировано документов: {len(texts)}")


if __name__ == "__main__":
    main()
