
import os
import asyncio
import operator
import time

from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langgraph.types import Command, interrupt
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain.agents import create_agent

from react_agent import react_agent
from plan_execute import build_plan_execute_agent


# ==================================================
# 1. ENVIRONMENT
# ==================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY не знайдено у .env"
    )


# ==================================================
# 2. LLM
# ==================================================

llm = ChatOpenAI(
    model="deepseek/deepseek-v4.1-flash-1214",
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)


# ==================================================
# 3. PLAN-EXECUTE AGENT
# ==================================================

plan_execute_agent_with_memory = None


# ==================================================
# 4. STATE
# ==================================================

class MASState(TypedDict):

    messages: Annotated[list, operator.add]

    current_agent: str

    plan: list[str]
    current_step: int
    results: Annotated[list[str], operator.add]

    step_count: int

    trajectory: Annotated[list, operator.add]

    completed: bool
    pending_approval: bool


# ==================================================
# 5. STRUCTURED OUTPUT
# ==================================================

class RouteDecision(BaseModel):

    action: Literal[
        "informer",
        "booker",
        "researcher",
        "general",
    ] = Field(
        description="Агент, якому потрібно передати запит"
    )

    reasoning: str = Field(
        description="Коротке пояснення вибору агента"
    )


supervisor_llm = llm.with_structured_output(
    RouteDecision
)


# ==================================================
# 6. SYSTEM PROMPTS
# ==================================================

SUPERVISOR_SYSTEM = """
Ти — супервізор customer-support MAS.

Твоє завдання — визначити, який агент має обробити запит.

Доступні агенти:

1. informer:
   - погода;
   - географічні координати;
   - відстані;
   - інформація про місця.

2. booker:
   - бронювання готелів.

3. researcher:
   - довідкові питання про подорожі;
   - правила;
   - туристичні рекомендації;
   - пошук інформації в базі знань.

4. general:
   - вітання;
   - загальні питання;
   - нерозпізнані запити.

Правила маршрутизації:

- Якщо користувач прямо просить забронювати готель,
  вибирай booker.
- Якщо користувач надає фіксовані параметри бронювання,
  не направляй запит до researcher або informer.
- Не виконуй бронювання самостійно.
- Поверни RouteDecision.
"""


INFORMER_SYSTEM = """
Ти — AI-асистент дослідник.

Правила:

1. Відповідай українською мовою.
2. Відповідай послідовно на всі запитання.
3. Якщо запит містить декілька питань,
   не пропускай жодного.
4. Використовуй доступні MCP tools
   для отримання інформації.
5. Не вигадуй дані.
6. Якщо інформації недостатньо, повідом про це.
"""


GENERAL_SYSTEM = """
Ти — універсальний AI-асистент.

Відповідай українською мовою.
Давай чіткі, зрозумілі та корисні відповіді.
"""


# ==================================================
# 7. HELPERS
# ==================================================

def last_user_message(state: MASState) -> str:

    for message in reversed(state["messages"]):

        if isinstance(message, HumanMessage):
            return str(message.content)

    return ""


def message_content(message) -> str:

    content = getattr(message, "content", None)

    if content is not None:
        return (
            content
            if isinstance(content, str)
            else str(content)
        )

    return str(message)


def log_step(
    agent: str,
    node: str,
    action: str,
    output: str,
    tools: list = None,
) -> dict:

    return {
        "agent_name": agent,
        "node": node,
        "action": action[:200],
        "output": output[:300],
        "tools": tools or [],
        "timestamp": time.time(),
    }


def get_child_config(
    config: RunnableConfig,
    agent_name: str,
) -> RunnableConfig:

    parent_thread_id = (
        config.get("configurable", {})
        .get("thread_id", "demo-01")
    )

    return {
        "configurable": {
            "thread_id": f"{parent_thread_id}-{agent_name}"
        }
    }


def get_final_answer(result: dict) -> str:

    messages = result.get("messages", [])

    if messages:
        return message_content(messages[-1])

    results = result.get("results", [])

    if results:
        return str(results[-1])

    return "Не вдалося отримати результат."


# ==================================================
# 8. SUPERVISOR NODE
# ==================================================

async def supervisor_node(
    state: MASState,
) -> dict:

    user_msg = last_user_message(state)

    decision = await supervisor_llm.ainvoke([
        SystemMessage(
            content=SUPERVISOR_SYSTEM
        ),
        HumanMessage(
            content=user_msg
        ),
    ])

    print(
        "\nSupervisor decision:",
        decision.action
    )

    print(
        "Reasoning:",
        decision.reasoning
    )

    return {
        "current_agent": decision.action,

        "step_count": state.get(
            "step_count", 0
        ) + 1,

        "trajectory": [
            log_step(
                "supervisor",
                "route",
                user_msg,
                (
                    f"-> {decision.action}: "
                    f"{decision.reasoning}"
                ),
            )
        ],
    }


# ==================================================
# 9. ROUTER
# ==================================================

def route(
    state: MASState,
) -> Literal[
    "booker",
    "informer",
    "researcher",
    "general",
    "__end__",
]:

    if state.get("completed", False):
        return END

    return state.get(
        "current_agent",
        "general"
    )


def route_after_agent(
    state: MASState,
):

    if state.get("completed", False):
        return END

    return "supervisor"


# ==================================================
# 10. BOOKER AGENT
# Plan-and-Execute + HITL
# ==================================================

async def booker_agent(
    state: MASState,
    config: RunnableConfig,
) -> dict:

    if plan_execute_agent_with_memory is None:

        raise RuntimeError(
            "Plan-Execute Agent не ініціалізований."
        )

    user_request = last_user_message(state)

    child_config = get_child_config(
        config,
        "booker4"
    )

    print("\n[BOOKER] Processing request...")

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

    # --------------------------------------------------
    # 10.1 CHECK INNER GRAPH STATE
    # --------------------------------------------------

    snapshot = (
        await plan_execute_agent_with_memory.aget_state(
            child_config
        )
    )

    pending_interrupt = None

    for task in snapshot.tasks:

        if task.interrupts:

            pending_interrupt = task.interrupts[0]

            break

    # --------------------------------------------------
    # 10.2 RESUME INNER GRAPH
    # --------------------------------------------------

    if pending_interrupt is not None:

        print(
            "\n[BOOKER] Resuming interrupted Plan-Execute..."
        )

        # Передаємо interrupt внутрішнього графа
        # у зовнішній MAS.

        approval = interrupt(
            pending_interrupt.value
        )

        result = await plan_execute_agent_with_memory.ainvoke(
            Command(
                resume=approval
            ),
            config=child_config,
        )

    # --------------------------------------------------
    # 10.3 FIRST EXECUTION
    # --------------------------------------------------

    else:

        result = await plan_execute_agent_with_memory.ainvoke(
            initial_state,
            config=child_config,
        )

    # --------------------------------------------------
    # 10.4 FORWARD INNER INTERRUPTS
    # --------------------------------------------------

    while result.get("__interrupt__"):

        inner_interrupt = result["__interrupt__"][0]

        print(
            "\n[BOOKER] HITL interrupt received."
        )

        # Зупиняємо зовнішній MAS.
        # Користувач підтверджує операцію через main.

        approval = interrupt(
            inner_interrupt.value
        )

        # Після resume зовнішнього MAS
        # відновлюємо внутрішній граф.

        result = await plan_execute_agent_with_memory.ainvoke(
            Command(
                resume=approval
            ),
            config=child_config,
        )

    # --------------------------------------------------
    # 10.5 FINAL RESULT
    # --------------------------------------------------

    answer = get_final_answer(result)

    print(
        "\n[BOOKER RESULT]:",
        answer
    )

    return {
        # operator.add автоматично об'єднає списки.
        # Тому не потрібно додавати state["results"] повторно.
        "results": [
            answer
        ],

        "pending_approval": False,

        "completed": True,

        "trajectory": [
            log_step(
                "booker",
                "plan_execute",
                user_request,
                answer,
            )
        ],
    }


# ==================================================
# 11. INFORMER AGENT
# ReAct + MCP
# ==================================================

async def informer_agent(
    state: MASState,
) -> dict:

    user_request = last_user_message(state)

    print(
        "\n[INFORMER] Processing request..."
    )

    result = await react_agent.ainvoke({
        "messages": [
            SystemMessage(
                content=INFORMER_SYSTEM
            ),
            HumanMessage(
                content=user_request
            ),
        ],

        "step_count": 0,
    })

    answer = get_final_answer(result)

    return {
        "results": [
            answer
        ],

        "completed": True,

        "trajectory": [
            log_step(
                "informer",
                "react",
                user_request,
                answer,
            )
        ],
    }


# ==================================================
# 12. RESEARCHER AGENT
# Agentic RAG / Plan-Execute
# ==================================================

async def researcher_agent(
    state: MASState,
    config: RunnableConfig,
) -> dict:

    if plan_execute_agent_with_memory is None:

        raise RuntimeError(
            "Plan-Execute Agent не ініціалізований."
        )

    user_request = last_user_message(state)

    child_config = get_child_config(
        config,
        "researcher1"
    )

    print(
        "\n[RESEARCHER] Processing request..."
    )

    result = await plan_execute_agent_with_memory.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=user_request
                )
            ],

            "plan": [],

            "current_step": 0,

            "results": [],

            "completed": False,
        },
        config=child_config,
    )

    # Якщо внутрішній граф викликав HITL,
    # передаємо переривання зовнішньому MAS.

    while result.get("__interrupt__"):

        inner_interrupt = result["__interrupt__"][0]

        approval = interrupt(
            inner_interrupt.value
        )

        result = await plan_execute_agent_with_memory.ainvoke(
            Command(
                resume=approval
            ),
            config=child_config,
        )

    answer = get_final_answer(result)

    return {
        "results": [
            answer
        ],

        "completed": True,

        "trajectory": [
            log_step(
                "researcher",
                "rag",
                user_request,
                answer,
            )
        ],
    }


# ==================================================
# 13. GENERAL AGENT
# ==================================================

general_agent_executor = create_agent(
    model=llm,
    system_prompt=GENERAL_SYSTEM,
)


async def general_agent(
    state: MASState,
) -> dict:

    user_request = last_user_message(state)

    print(
        "\n[GENERAL] Processing request..."
    )

    result = await general_agent_executor.ainvoke({
        "messages": [
            HumanMessage(
                content=user_request
            )
        ]
    })

    answer = get_final_answer(result)

    return {
        "results": [
            answer
        ],

        "completed": True,

        "trajectory": [
            log_step(
                "general",
                "general",
                user_request,
                answer,
            )
        ],
    }


# ==================================================
# 14. BUILD MAS GRAPH
# ==================================================

g = StateGraph(MASState)

g.add_node(
    "supervisor",
    supervisor_node
)

g.add_node(
    "booker",
    booker_agent
)

g.add_node(
    "informer",
    informer_agent
)

g.add_node(
    "researcher",
    researcher_agent
)

g.add_node(
    "general",
    general_agent
)


# --------------------------------------------------
# START
# --------------------------------------------------

g.add_edge(
    START,
    "supervisor"
)


# --------------------------------------------------
# SUPERVISOR ROUTING
# --------------------------------------------------

g.add_conditional_edges(
    "supervisor",
    route,
    {
        "booker": "booker",
        "informer": "informer",
        "researcher": "researcher",
        "general": "general",
        END: END,
    },
)


# --------------------------------------------------
# AGENT ROUTING
# --------------------------------------------------

for agent_name in [
    "booker",
    "informer",
    "researcher",
    "general",
]:

    g.add_conditional_edges(
        agent_name,
        route_after_agent,
        {
            END: END,
            "supervisor": "supervisor",
        },
    )


# ==================================================
# 15. ASYNC SQLITE CHECKPOINTER
# ==================================================

async def run_mas():

    global plan_execute_agent_with_memory

    async with AsyncSqliteSaver.from_conn_string(
        "agent_state.db"
    ) as saver:

        # --------------------------------------------------
        # 15.1 OUTER MAS
        # --------------------------------------------------

        app = g.compile(
            checkpointer=saver
        )

        # --------------------------------------------------
        # 15.2 INNER PLAN-EXECUTE AGENT
        # --------------------------------------------------

        # ВАЖЛИВО:
        # build_plan_execute_agent є async def.
        # Обов'язково використовуємо await.

        plan_execute_agent_with_memory = (
            await build_plan_execute_agent(
                saver
            )
        )

        print(
            "\nMAS initialized successfully."
        )

        # --------------------------------------------------
        # 15.3 DEMO QUERIES
        # --------------------------------------------------

        test_queries = [

            # (
            #     "1",
            #     "Яка погода у Києві на 30.12.2026?",
            # ),

            # (
            #     "2",
            #     "Популярні туристичні місця України",
            # ),

            (
                "3",
                "Виконай бронювання Hilton на 31.12.2026, "
                "3 ночі, загальна вартість 300 EUR. "
                "Одразу перейти до бронювання з фіксованими "
                "параметрами з відповідним інструментом",
            ),
        ]

        # --------------------------------------------------
        # 15.4 EXECUTION
        # --------------------------------------------------

        for tid, query in test_queries:

            config: RunnableConfig = {
                "configurable": {
                    "thread_id": f"demo-{tid}"
                }
            }

            initial_state: MASState = {

                "messages": [
                    HumanMessage(
                        content=query
                    )
                ],

                "current_agent": "",

                "plan": [],

                "current_step": 0,

                "results": [],

                "step_count": 0,

                "trajectory": [],

                "completed": False,

                "pending_approval": False,
            }

            print(
                "\n" + "=" * 65
            )

            print(
                "USER:",
                query
            )

            print(
                "=" * 65
            )

            # --------------------------------------------------
            # FIRST MAS INVOCATION
            # --------------------------------------------------

            result = await app.ainvoke(
                initial_state,
                config=config,
            )

            # --------------------------------------------------
            # HITL: OUTER MAS
            # --------------------------------------------------

            while result.get("__interrupt__"):

                interruption = result["__interrupt__"][0]

                print(
                    "\n" + "=" * 65
                )

                print(
                    "ПОТРІБНЕ ПІДТВЕРДЖЕННЯ"
                )

                print(
                    "=" * 65
                )

                print(
                    interruption.value
                )

                answer = input(
                    "\nПідтвердити бронювання? (yes/no): "
                ).strip().lower()

                approved = answer in {
                    "yes",
                    "y",
                    "так",
                }

                # --------------------------------------------------
                # RESUME OUTER MAS
                # --------------------------------------------------

                result = await app.ainvoke(
                    Command(
                        resume={
                            "approved": approved
                        }
                    ),
                    config=config,
                )

            # --------------------------------------------------
            # FINAL RESULT
            # --------------------------------------------------

            print(
                "\nSELECTED AGENT:"
            )

            print(
                result["current_agent"]
            )

            print(
                "\nTRAJECTORY:"
            )

            for step in result["trajectory"]:

                print(
                    f'{step["agent_name"]}: '
                    f'{step["action"]}'
                )

            print(
                "\nPENDING APPROVAL:"
            )

            print(
                result["pending_approval"]
            )

            print(
                "\nFINAL RESULT:"
            )

            for answer in result["results"]:

                print(answer)

            print(
                "\n" + "=" * 65
            )


# ==================================================
# 16. MAIN
# ==================================================

if __name__ == "__main__":

    asyncio.run(
        run_mas()
    )
