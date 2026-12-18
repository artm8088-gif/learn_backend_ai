from functools import cache

from langchain.chat_models import BaseChatModel, init_chat_model

from app.config import settings


@cache
def get_llm() -> BaseChatModel:
    llm = init_chat_model(
        model=settings.CHAT_MODEL,
        model_provider=settings.CHAT_MODEL_PROVIDER,
        api_key=settings.CHAT_MODEL_API_KEY,
    )
    return llm
