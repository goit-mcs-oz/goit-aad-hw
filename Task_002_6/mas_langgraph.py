import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

"""
Мультиагентна система у LangGraph.
Патерн: supervisor / router
"""

# ── Опис state ───────────────────────────────────────────────────
# messages зберігає історію повідомлень;
# current_agent показує, куди має перейти виконання;
# resolved сигналізує, чи вже сформовано фінальну відповідь.


class AnalysisState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    current_agent: str
    resolved: bool

# ── LLM 
load_dotenv()

llm = ChatOpenAI(
    model="google/gemini-3.8-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def _last_user_message(state: AnalysisState) -> str:
    """
    Повертає останнє повідомлення користувача зі state.


    Це окрема допоміжна функція, щоб не дублювати однаковий код
    у triage, billing і tech вузлах.
    """
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message.content
    return ""

# ── Supervisor / triage 


