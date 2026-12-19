from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import BaseChatModel
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompts import AGENT_SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.repositories.support_tickets import save_ticket
from app.schemas.ask import AgentResponse
from app.services.billing import read_payment_history, read_subscription
from app.services.knowledge import get_context

memory_saver = InMemorySaver()


demo_billing = "test_billing"


@tool
def search_base(question: str):
    """Ищет документы векторным поиском по запросу"""
    with SessionLocal() as db:
        return get_context(db, question)


@tool
def get_subscription():
    """Возвращает тариф, статус подписки и идентификатор платёжного аккаунта"""
    return read_subscription()


@tool
def get_payment_history(billing_id: str):
    """Возвращает платежи для billing_account_id из результата get_subscription"""
    return read_payment_history(billing_id)


@tool
def create_support_tiket(description: str, runtime: ToolRuntime):
    """Создаёт обращение в поддержку с описанием проблемы пользователя"""
    thread_id = runtime.config["configurable"]["thread_id"]

    with SessionLocal.begin() as db:
        ticket_id = save_ticket(db, thread_id, description)

    return {"ticket_id": ticket_id}


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[
            search_base,
            get_subscription,
            get_payment_history,
            create_support_tiket,
        ],
        system_prompt=AGENT_SYSTEM_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(AgentResponse),
    )
