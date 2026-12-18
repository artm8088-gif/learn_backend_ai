from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

engine = create_engine(settings.DATABASE_URL)

SessionLocal = sessionmaker[Session](engine)


def get_db() -> Iterator[Session]:
    with SessionLocal() as db:
        yield db
