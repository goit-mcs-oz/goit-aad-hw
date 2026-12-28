import os
import asyncio
import operator

from pathlib import Path
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv()


# --------------------------------------------------
# LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model="deepseek/deepseek-v4.1-flash-1214",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


# --------------------------------------------------
# MCP CLIENT
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(BASE_DIR / "mcp_server.py")],
            }
        }
    )


# --------------------------------------------------
# STATE
# --------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int


# --------------------------------------------------
# SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
Ти — AI-асистент дослідник, який відповідає на запитання користувача.

Правила:
1. Відповідай українською мовою.
2. Відповідай послідовно на всі запитання.
3. Якщо запит містить декілька питань, не пропускай жодного.
4. Використовуй доступні tools для отримання актуальної інформації.
5. Не вигадуй дані, якщо не маєш достовірної інформації.
"""


# --------------------------------------------------
# ASYNC INITIALIZATION
# --------------------------------------------------

async def initialize_agent():

    tools = await client.get_tools()

    print("Loaded tools:", [tool.name for tool in tools])

    # Bind tools
    llm_with_tools = llm.bind_tools(tools)

    # --------------------------------------------------
    # AGENT NODE
    # --------------------------------------------------

    async def agent_node(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]

        response = await llm_with_tools.ainvoke(messages)

        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    # --------------------------------------------------
    # GRAPH
    # --------------------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "agent")

    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    graph.add_edge("tools", "agent")

    return graph.compile()


# --------------------------------------------------
# CREATE REACT AGENT
# --------------------------------------------------

# Синхронна ініціалізація для сумісності

def create_agent_sync():
    return asyncio.run(initialize_agent())


react_agent = create_agent_sync()