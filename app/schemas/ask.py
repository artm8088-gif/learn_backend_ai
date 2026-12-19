from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sourse_ids: list[int] = Field(description="id использованых документов")
    needs_human_support: bool = Field(description="=Требуеться ли помощь поддержки")


class AgentRequest(BaseModel):
    question: str
    thread_id: str


class AgentResponse(BaseModel):
    answer: str
    ticket_id: int | None
