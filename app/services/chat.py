from collections.abc import Iterator

from langchain.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatResponse
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: GoogleGenerativeAI) -> ChatResponse:
    context = get_context(db, question)

    if not context:
        return ChatResponse(
            answer="«В базе знаний нет информации для ответа»",
            sourse_ids=[],
            needs_human_support=True,
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Контекст: {context} Вопрос: {question}"),
        ]
    )

    llm = llm.with_structured_output(ChatResponse)

    chain = prompt | llm
    return chain.invoke({"context": context, "question": question})


def answer_stream(db: Session, question: str, llm: BaseChatModel) -> Iterator[str]:
    context = get_context(db, question)
    if not context:
        yield "В базе знаний нет информации для ответа"
        return

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Контекст: {context} Вопрос: {question}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()
    for text in chain.stream({"context": context, "question": question}):
        text = str(text)
        if text:
            yield text
