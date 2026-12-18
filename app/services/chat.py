from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAI
from sqlalchemy.orm import Session

from app.ai.prompts import SYSTEM_PROMT
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: GoogleGenerativeAI):
    context = get_context(db, question)

    if not context:
        return "«В базе знаний нет информации для ответа»"

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMT),
            ("human", "Контекст: {context} Вопрос: {question}"),
        ]
    )

    chain = prompt | llm
    return chain.invoke({"context": context, "question": question}).text
