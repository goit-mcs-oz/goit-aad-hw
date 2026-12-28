
import os
import operator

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
from langgraph.types import interrupt

from knowledge import search_knowledge
from tools import (
    book_hotel,
    get_distance,
    get_latitude_longitude,
    get_weather,
)


# ============================================================
# 1. MODELS
# ============================================================

class Plan(BaseModel):
    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(
        description="Список кроків для досягнення цілі"
    )


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"]
    updated_steps: list[str] | None = None
    reasoning: str


# ============================================================
# 2. STATE
# ============================================================

class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool


# ============================================================
# 3. LLM
# ============================================================

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY не знайдено")

llm = ChatOpenAI(
    model="google/gemini-3.8-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)


# ============================================================
# 4. TOOLS
# ============================================================

tools = [
    get_weather,
    get_latitude_longitude,
    get_distance,
    search_knowledge,
]

all_tools = tools + [book_hotel]

tools_by_name = {
    tool.name: tool
    for tool in all_tools
}

RISKY_TOOLS = {
    book_hotel.name
}


# ============================================================
# 5. HELPERS
# ============================================================

def get_user_request(state: PlanExecuteState) -> str:
    """Отримує початковий запит користувача."""

    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            return str(message.content)

    return ""


# ============================================================
# 6. PLANNER NODE
# ============================================================

def planner_node(state: PlanExecuteState) -> dict:

    user_request = get_user_request(state)

    plan = planner_llm.invoke([
        SystemMessage(
            content=(
                "Ти Planner Agent. "
                "Створи послідовний план виконання запиту. "
                "План повинен містити від 2 до 5 конкретних кроків."
            )
        ),
        HumanMessage(content=user_request),
    ])

    return {
        "plan": plan.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "messages": [
            AIMessage(
                content=f"Створено план:\n{plan.steps}"
            )
        ],
    }


# ============================================================
# 7. EXECUTOR NODE WITH HITL
# ============================================================

def executor_with_hitl(state: PlanExecuteState) -> dict:

    current_step = state["current_step"]
    plan = state["plan"]

    if current_step >= len(plan):
        return {
            "completed": True,
        }

    step = plan[current_step]

    user_request = get_user_request(state)

    previous_results = "\n".join(state["results"])

    messages = [
        SystemMessage(
            content=(
                "Ти Executor Agent. "
                "Виконуй поточний крок плану. "
                "Використовуй доступні tools, якщо вони потрібні. "
                "Не вигадуй результати виконання інструментів. "
                "Для бронювання готелю використовуй book_hotel."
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

    response = llm.bind_tools(all_tools).invoke(messages)

    step_results = []

    # --------------------------------------------------------
    # Виконання tool calls
    # --------------------------------------------------------

    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        tool = tools_by_name.get(tool_name)

        if tool is None:
            step_results.append(
                f"Tool {tool_name} не знайдено"
            )
            continue

        # ----------------------------------------------------
        # HITL: підтвердження ризикової операції
        # ----------------------------------------------------

        if tool_name in RISKY_TOOLS:

            approval = interrupt({
                "action": tool_name,
                "args": tool_args,
                "message": (
                    "Потрібне підтвердження перед бронюванням готелю."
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

        # ----------------------------------------------------
        # Виконання tool
        # ----------------------------------------------------

        try:
            tool_result = tool.invoke(tool_args)

            step_results.append(
                f"{tool_name}: {tool_result}"
            )

        except Exception as e:
            step_results.append(
                f"Помилка виконання {tool_name}: {str(e)}"
            )

    # --------------------------------------------------------
    # Якщо LLM не викликав tools
    # --------------------------------------------------------

    if not response.tool_calls:
        step_results.append(str(response.content))

    result_text = "\n".join(step_results)

    return {
        "current_step": current_step + 1,
        "results": [result_text],
        "messages": [
            AIMessage(
                content=f"Результат кроку {current_step + 1}:\n{result_text}"
            )
        ],
    }


# ============================================================
# 8. REPLANNER NODE
# ============================================================

def replanner_node(state: PlanExecuteState) -> dict:

    if state["current_step"] >= len(state["plan"]):
        return {
            "completed": True,
            "messages": [
                AIMessage(content="План виконано.")
            ],
        }

    user_request = get_user_request(state)

    decision = replanner_llm.invoke([
        SystemMessage(
            content=(
                "Ти Replanner Agent. "
                "Проаналізуй виконані кроки та виріши, "
                "чи потрібно продовжити, змінити план або завершити."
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

    if decision.action == "finish":
        return {
            "completed": True,
            "messages": [
                AIMessage(
                    content=f"Завершено: {decision.reasoning}"
                )
            ],
        }

    if decision.action == "replan":

        if not decision.updated_steps:
            return {
                "completed": True,
                "messages": [
                    AIMessage(
                        content="Новий план не містить кроків."
                    )
                ],
            }

        return {
            "plan": decision.updated_steps,
            "current_step": 0,
            "messages": [
                AIMessage(
                    content=(
                        f"План оновлено: {decision.updated_steps}"
                    )
                )
            ],
        }

    return {
        "messages": [
            AIMessage(
                content=f"Продовжую виконання: {decision.reasoning}"
            )
        ],
    }


# ============================================================
# 9. ROUTING
# ============================================================

def should_end(state: PlanExecuteState):

    if state["completed"]:
        return END

    if state["current_step"] >= len(state["plan"]):
        return END

    return "executor"


# ============================================================
# 10. GRAPH
# ============================================================

graph = StateGraph(PlanExecuteState)

graph.add_node("planner", planner_node)
graph.add_node("executor", executor_with_hitl)
graph.add_node("replanner", replanner_node)

graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", "replanner")

graph.add_conditional_edges(
    "replanner",
    should_end,
    {
        "executor": "executor",
        END: END,
    },
)


# ============================================================
# 11. BUILD AGENT WITH CHECKPOINTER
# ============================================================

def build_plan_execute_agent(checkpointer):

    """
    Створює Plan-Execute Agent з підтримкою checkpointing
    та HITL через interrupt().
    """

    if checkpointer is None:
        raise ValueError(
            "Необхідно передати реальний checkpointer."
        )

    return graph.compile(
        checkpointer=checkpointer
    )
