from typing import Annotated

from fastapi import APIRouter, Depends
from langchain.chat_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.agent import build_agent
from app.ai.agent_graph import build_workflow
from app.ai.llm import get_llm
from app.db.session import get_db
from app.schemas.ask import AgentRequest, ChatRequest, WorkflowResponse
from app.services.chat import answer

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    response = answer(db, payload.question, llm)

    if response.needs_human_support:
        print("Нужна помощь поддержки")

    return response


@router.post("/agent")
def ask_agent(
    payload: AgentRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    agent = build_agent(llm)
    result = agent.invoke(
        {"messages": [("human", payload.question)]},
        config={"configurable": {"thread_id": payload.thread_id}},
    )

    return result["structured_response"]


@router.post("/workflow")
def ask_agent_graph(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    graph_builder = build_workflow(db, llm)
    print(graph_builder.get_graph().draw_mermaid())
    result = graph_builder.invoke({"question": payload.question})
    return WorkflowResponse(answer=result["answer"], category=result["category"])
