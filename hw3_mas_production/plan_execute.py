
import os
import operator
import asyncio

from pathlib import Path
from typing import Annotated, TypedDict, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

from langchain_mcp_adapters.client import MultiServerMCPClient


# ============================================================
# 1. MODELS
# ============================================================

class Plan(BaseModel):

    goal: str = Field(
        description="Головна ціль задачі"
    )

    steps: list[str] = Field(
        description="Список кроків для досягнення цілі"
    )


class ReplanDecision(BaseModel):

    action: Literal[
        "continue",
        "replan",
        "finish"
    ]

    updated_steps: list[str] | None = None

    reasoning: str


# ============================================================
# 2. STATE
# ============================================================

class PlanExecuteState(TypedDict):

    messages: Annotated[list, operator.add]

    plan: list[str]

    current_step: int

    results: Annotated[list[str], operator.add]

    completed: bool


# ============================================================
# 3. LLM
# ============================================================

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError(
        "OPENROUTER_API_KEY не знайдено"
    )


llm = ChatOpenAI(
    model="google/gemini-3.8-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)


planner_llm = llm.with_structured_output(Plan)

replanner_llm = llm.with_structured_output(
    ReplanDecision
)


# ============================================================
# 4. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RISKY_TOOLS = {
    "mcp_book_hotel",
}


# ============================================================
# 5. HELPERS
# ============================================================

def get_user_request(
    state: PlanExecuteState
) -> str:

    """Отримує початковий запит користувача."""

    for message in state["messages"]:

        if isinstance(message, HumanMessage):
            return str(message.content)

    return ""


# ============================================================
# 6. BUILD PLAN EXECUTE AGENT
# ============================================================

async def build_plan_execute_agent(checkpointer):

    """
    Асинхронно створює Plan-Execute Agent.

    1. Підключається до MCP Server.
    2. Завантажує MCP Tools.
    3. Створює Planner.
    4. Створює Executor з HITL.
    5. Створює Replanner.
    6. Компілює LangGraph з checkpointer.
    """

    if checkpointer is None:

        raise ValueError(
            "Необхідно передати реальний checkpointer."
        )

    # --------------------------------------------------------
    # 4.1 MCP CLIENT
    # --------------------------------------------------------

    client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",

                "command": os.sys.executable,

                "args": [
                    str(BASE_DIR / "mcp_server.py")
                ],
            }
        }
    )

    # Асинхронне завантаження MCP Tools
    all_tools = await client.get_tools()

    print(
        "Loaded tools:",
        [tool.name for tool in all_tools]
    )

    # Індекс інструментів за назвою
    tools_by_name = {
        tool.name: tool
        for tool in all_tools
    }

    # Перевірка наявності ризикового інструмента
    for risky_tool in RISKY_TOOLS:

        if risky_tool not in tools_by_name:

            raise ValueError(
                f"Ризиковий MCP Tool {risky_tool} не знайдено. "
                f"Доступні інструменти: "
                f"{list(tools_by_name.keys())}"
            )

    # ========================================================
    # 5. PLANNER NODE
    # ========================================================

    def planner_node(
        state: PlanExecuteState
    ) -> dict:

        user_request = get_user_request(state)

        plan = planner_llm.invoke([
            SystemMessage(
                content=(
                    "Ти Planner Agent. "
                    "Створи послідовний план виконання запиту. "
                    "План повинен містити від 2 до 5 "
                    "конкретних кроків."
                )
            ),

            HumanMessage(
                content=user_request
            ),
        ])

        return {
            "plan": plan.steps,

            "current_step": 0,

            "results": [],

            "completed": False,

            "messages": [
                AIMessage(
                    content=(
                        f"Створено план:\n{plan.steps}"
                    )
                )
            ],
        }

    # ========================================================
    # 6. EXECUTOR NODE WITH HITL
    # ========================================================

    async def executor_with_hitl(
        state: PlanExecuteState
    ) -> dict:

        current_step = state["current_step"]

        plan = state["plan"]

        if current_step >= len(plan):

            return {
                "completed": True,
            }

        step = plan[current_step]

        user_request = get_user_request(state)

        previous_results = "\n".join(
            state["results"]
        )

        messages = [
            SystemMessage(
                content=(
                    "Ти Executor Agent. "
                    "Виконуй поточний крок плану. "
                    "Використовуй доступні tools, "
                    "якщо вони потрібні. "
                    "Не вигадуй результати виконання інструментів. "
                    "Для бронювання готелю використовуй "
                    "mcp_book_hotel. "
                    "Не виконуй ризикові дії без виклику tool."
                )
            ),

            HumanMessage(
                content=f"""
Початковий запит:
{user_request}

Поточний крок:
{step}

Результати попередніх кроків:
{previous_results}

Виконай поточний крок.
"""
            ),
        ]

        # ----------------------------------------------------
        # LLM TOOL CALLING
        # ----------------------------------------------------

        response = llm.bind_tools(
            all_tools
        ).invoke(messages)

        step_results = []

        # ----------------------------------------------------
        # EXECUTE TOOL CALLS
        # ----------------------------------------------------

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]

            tool_args = tool_call["args"]

            tool = tools_by_name.get(tool_name)

            if tool is None:

                step_results.append(
                    f"Tool {tool_name} не знайдено"
                )

                continue

            # ------------------------------------------------
            # HITL: CONFIRM RISKY ACTION
            # ------------------------------------------------

            if tool_name in RISKY_TOOLS:

                approval = interrupt({
                    "action": tool_name,

                    "args": tool_args,

                    "message": (
                        "Потрібне підтвердження "
                        "перед бронюванням готелю."
                    ),
                })

                if (
                    not isinstance(approval, dict)
                    or approval.get("approved") is not True
                ):

                    step_results.append(
                        "Бронювання скасовано користувачем."
                    )

                    continue

            # ------------------------------------------------
            # ASYNC TOOL EXECUTION
            # ------------------------------------------------

            try:

                tool_result = await tool.ainvoke(
                    tool_args
                )

                step_results.append(
                    f"{tool_name}: {tool_result}"
                )

            except Exception as e:

                step_results.append(
                    f"Помилка виконання {tool_name}: {str(e)}"
                )

        # ----------------------------------------------------
        # NO TOOL CALLS
        # ----------------------------------------------------

        if not response.tool_calls:

            step_results.append(
                str(response.content)
            )

        result_text = "\n".join(step_results)

        return {
            "current_step": current_step + 1,

            "results": [
                result_text
            ],

            "messages": [
                AIMessage(
                    content=(
                        f"Результат кроку "
                        f"{current_step + 1}:\n"
                        f"{result_text}"
                    )
                )
            ],
        }

    # ========================================================
    # 7. REPLANNER NODE
    # ========================================================

    def replanner_node(
        state: PlanExecuteState
    ) -> dict:

        if state["current_step"] >= len(state["plan"]):

            return {
                "completed": True,

                "messages": [
                    AIMessage(
                        content="План виконано."
                    )
                ],
            }

        user_request = get_user_request(state)

        decision = replanner_llm.invoke([

            SystemMessage(
                content=(
                    "Ти Replanner Agent. "
                    "Проаналізуй виконані кроки та виріши, "
                    "чи потрібно продовжити, змінити план "
                    "або завершити роботу."
                )
            ),

            HumanMessage(
                content=f"""
Початковий запит:
{user_request}

Поточний план:
{state["plan"]}

Виконано кроків:
{state["current_step"]}

Результати:
{state["results"]}

Обери дію:

- continue: продовжити поточний план;
- replan: створити новий план;
- finish: завершити роботу.
"""
            ),
        ])

        # ----------------------------------------------------
        # FINISH
        # ----------------------------------------------------

        if decision.action == "finish":

            return {
                "completed": True,

                "messages": [
                    AIMessage(
                        content=(
                            f"Завершено: "
                            f"{decision.reasoning}"
                        )
                    )
                ],
            }

        # ----------------------------------------------------
        # REPLAN
        # ----------------------------------------------------

        if decision.action == "replan":

            if not decision.updated_steps:

                return {
                    "completed": True,

                    "messages": [
                        AIMessage(
                            content=(
                                "Новий план не містить кроків."
                            )
                        )
                    ],
                }

            return {
                "plan": decision.updated_steps,

                "current_step": 0,

                "messages": [
                    AIMessage(
                        content=(
                            f"План оновлено: "
                            f"{decision.updated_steps}"
                        )
                    )
                ],
            }

        # ----------------------------------------------------
        # CONTINUE
        # ----------------------------------------------------

        return {
            "messages": [
                AIMessage(
                    content=(
                        f"Продовжую виконання: "
                        f"{decision.reasoning}"
                    )
                )
            ],
        }

    # ========================================================
    # 8. ROUTING
    # ========================================================

    def should_end(
        state: PlanExecuteState
    ):

        if state["completed"]:

            return END

        if state["current_step"] >= len(state["plan"]):

            return END

        return "executor"

    # ========================================================
    # 9. GRAPH
    # ========================================================

    graph = StateGraph(
        PlanExecuteState
    )

    graph.add_node(
        "planner",
        planner_node
    )

    graph.add_node(
        "executor",
        executor_with_hitl
    )

    graph.add_node(
        "replanner",
        replanner_node
    )

    graph.add_edge(
        START,
        "planner"
    )

    graph.add_edge(
        "planner",
        "executor"
    )

    graph.add_edge(
        "executor",
        "replanner"
    )

    graph.add_conditional_edges(
        "replanner",
        should_end,
        {
            "executor": "executor",
            END: END,
        },
    )

    # ========================================================
    # 10. COMPILE GRAPH
    # ========================================================

    agent = graph.compile(
        checkpointer=checkpointer
    )

    return agent


# ============================================================
# 11. MAIN
# ============================================================

async def main():

    # --------------------------------------------------------
    # CHECKPOINTER
    # --------------------------------------------------------

    checkpointer = InMemorySaver()

    # --------------------------------------------------------
    # BUILD AGENT
    # --------------------------------------------------------

    agent = await build_plan_execute_agent(
        checkpointer
    )

    # --------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------

    config = {
        "configurable": {
            "thread_id": "travel_agent_001"
        }
    }

    # --------------------------------------------------------
    # USER REQUEST
    # --------------------------------------------------------

    user_request = input(
        "Введіть запит: "
    )

    initial_state = {
        "messages": [
            HumanMessage(
                content=user_request
            )
        ],

        "plan": [],

        "current_step": 0,

        "results": [],

        "completed": False,
    }

    # --------------------------------------------------------
    # FIRST INVOCATION
    # --------------------------------------------------------

    result = await agent.ainvoke(
        initial_state,
        config=config
    )

    # --------------------------------------------------------
    # HITL RESUME
    # --------------------------------------------------------

    while result.get("__interrupt__"):

        for interruption in result["__interrupt__"]:

            print("\nПотрібне підтвердження:")

            print(
                interruption.value
            )

            answer = input(
                "\nПідтвердити операцію? (yes/no): "
            ).strip().lower()

            approved = answer in {
                "yes",
                "y",
                "так",
            }

            result = await agent.ainvoke(
                Command(
                    resume={
                        "approved": approved
                    }
                ),
                config=config
            )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    print("\n========== FINAL RESULT ==========")

    for message in result["messages"]:

        if isinstance(message, AIMessage):

            print(message.content)


# ============================================================
# 12. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())
