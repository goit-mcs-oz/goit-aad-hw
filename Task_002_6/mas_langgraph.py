import os
import asyncio
import sqlite3
from typing import Annotated, Literal, TypedDict

from langgraph.types import Command, interrupt
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from tool_guardrail_extension import tool_guardrail
from guardrails import input_guardrail, output_guardrail

"""
Мультиагентна система у LangGraph.
Патерн: supervisor / router
"""

model = 'deepseek/deepseek-v4.1-flash-1214'

class AnalysisState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_request: str
    current_agent: str
    sales_data: dict
    kpis: dict
    anomalies: dict
    report: dict

load_dotenv()
llm = ChatOpenAI(
    model=model,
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

def select_tool(tools, agent_name, tool_name):
    selected_tool = [
        tool for tool in tools
        if tool.name == tool_name
        and tool_guardrail(agent_name, tool.name)
    ]

    if not selected_tool:
        raise PermissionError(
            f"Agent '{agent_name}' does not have permission "
            f"to use tool '{tool_name}'"
        )

    return selected_tool

def sanitize_state(state: AnalysisState) -> dict:
    return {
        "sales_data": output_guardrail(
            str(state.get("sales_data", ""))
        ),
        "kpis": output_guardrail(
            str(state.get("kpis", ""))
        ),
        "anomalies": output_guardrail(
            str(state.get("anomalies", ""))
        ),
        "report": output_guardrail(
            str(state.get("report", ""))
        )
    }

# ── Supervisor 

def supervisor_node(state: AnalysisState) -> Command[
    Literal[
        "data_loader",
        "sales_analyst",
        "anomaly_detector",
        "report_reviewer",
        "__end__"]
    ]:

    """
    Аналізує запит користувача і вирішує, якому агенту передати роботу.

    Повертає:
        - current_agent: data_loader / sales_analyst / anomaly_detector / report_reviewer
        - messages: службове повідомлення від triage
    """

     # ── Контекст для LLM ───────────────────────────────

    context = {
        "loaded_data": state.get("sales_data"),
        "kpis": state.get("kpis"),
        "anomalies": state.get("anomalies"),
        "report": state.get("report"),
    }

    user_request = state.get('user_request',  _last_user_message(state)) 

    # INPUT GUARDRAIL
    is_safe, processed_text = input_guardrail(user_request)

    if not is_safe:
        return Command(
            update={
                "messages": [
                    AIMessage(content=processed_text)
                ],
                "current_agent": "END"
            },
            goto="__end__"
        )

    prompt = f"""
    Ти Supervisor мультиагентної системи аналізу продажів.
    Твоє завдання — координувати агентів.

    ЗАПИТ КОРИСТУВАЧА: {user_request}

    Доступні агенти:
    - data_loader: завантаження даних продажів.
    - sales_analyst: розрахунок KPI та аналіз трендів.
    - anomaly_detector: пошук аномалій.
    - report_reviewer: перевірка фінального звіту.

    Правила маршрутизації:

    1. Спочатку data_loader.
    2. Після завантаження даних — sales_analyst.
    3. Після KPI — anomaly_detector.
    4. Після пошуку аномалій — report_reviewer.
    5. Після погодження, формування звіту і експорту, навіть якщо він не повний — поверни END.
    6. Якщо експорт відхилено користувачем — завершуй процес поверни END, якщо є критична помилка (повертай END).

    Не пропускай обов'язкові етапи.
    Не дозволяй автоматичний експорт без підтвердження людини.

    Визнач наступного агента на основі поточного стану {context}.
    Поверни лише одне слово: data_loader або sales_analyst або anomaly_detector або report_reviewer або END
    """

    response = llm.invoke(prompt)
    current_agent = response.text.strip()
    print('!!! current_agent:', current_agent) 
    print('!!! context:', context)
    if "data_loader" in current_agent:
        return Command(
            update={
                "current_agent": "data_loader",
                "user_request": user_request
            },
            goto="data_loader"
    )
    
    if "sales_analyst" in current_agent:
        return Command(
            update={
                "current_agent": "sales_analyst"
            },
            goto="sales_analyst"
        )
    
    if "anomaly_detector" in current_agent:
        return Command(
            update={
                    "current_agent": "anomaly_detector"
            },
            goto="anomaly_detector"
        )

    if "report_reviewer" in current_agent:
        return Command(
            update={
                     "current_agent": "report_reviewer"
            },
            goto="report_reviewer"
        )

    if "END" in current_agent:
        sanitized = sanitize_state(state)
        return Command(
            update={
                **sanitized,
                "messages": [
                    AIMessage(
                        content=str(sanitized)
                    )
                ],
                "current_agent": "END"
            },
            goto="__end__"
        )


async def data_loader_node(state: AnalysisState):
    """
    Агент завантаження даних.
    """

    client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            }
        }
    )

    tools = await client.get_tools()

    load_dotenv()
    llm = ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    agent = create_agent(
        model=llm,
        tools=select_tool(tools, 'data_loader', 'load_sales_data'),
        system_prompt=(
            "Ти агент завантаження данних. "
            "Використовуй MCP-tool що завантажує дані про продажі за вказаний звітний період та регіон"
        ),
    )

    user_request = state.get('user_request',  _last_user_message(state)) 

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Завантаж данні і поверни результат який повертає tool для періоду вказаному в {user_request}",
                }
            ]
        }
    )

    return Command(
        update={
            "sales_data": result["messages"][-1].text
        },
        goto="supervisor"
    )

async def sales_analyst_node(state: AnalysisState):
    """
    Агент аналізує KPI, тренди та ключові метрики.
    """

    client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            }
        }
    )

    tools = await client.get_tools()

    load_dotenv()
    llm = ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    agent = create_agent(
        model=llm,
        tools=select_tool(tools, 'sales_analyst', 'calculate_kpis'),
        system_prompt=(
            "Ти агент що аналізує KPI, тренди та ключові метрики "
            "Використовуй MCP-tool що аналізує KPI"
        ),
    )

    user_request = state.get('user_request',  _last_user_message(state)) 

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Проаналізуй KPI і поверни результат який надає tool відповідно до {user_request}",
                }
            ]
        }
    )

    return Command(
        update={
            "kpis": result["messages"][-1].text
        },
        goto="supervisor"
    )

async def anomaly_detector_node(state: AnalysisState):
    """
    Агент виявляє аномалії та нетипові патерни.
    """

    client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            }
        }
    )

    tools = await client.get_tools()

    load_dotenv()
    llm = ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    agent = create_agent(
        model=llm,
        tools=select_tool(tools, 'anomaly_detector', 'detect_sales_anomalies'),
        system_prompt=(
            "Ти агент що виявляє аномалії та нетипові патерни"
            "Використовуй MCP-tool що виявляє аномалії та нетипові патерни"
        ),
    )

    user_request = state.get('user_request',  _last_user_message(state)) 

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Вияви аномалії та нетипові патерни і поверни результат який надає tool відповідно до {user_request}",
                }
            ]
        }
    )

    return Command(
        update={
            "anomalies": result["messages"][-1].text
        },
        goto="supervisor"
    )

async def report_reviewer_with_hitl(state: AnalysisState):
    """
    Перевірка звіту та експорт із Human-in-the-Loop.
    """

    # ========================================================
    # HITL: очікування підтвердження користувача
    # ========================================================


    approval = interrupt({
        "action": "export_dashboard",
        "question": "Дозволити експорт?"
    })

    # ========================================================
    # Перевірка рішення користувача
    # ========================================================

    if not isinstance(approval, dict) or not approval.get("approved"):
        return Command(
            update={
                "report": {
                    "status": "rejected",
                    "message": "Експорт відхилено користувачем",
                }
            },
            goto="supervisor"
        )

    # ========================================================
    # Якщо користувач погодив — виконуємо експорт
    # ========================================================

    client = MultiServerMCPClient(
        {
            "support": {
                "transport": "stdio",
                "command": "python",
                "args": ["mcp_server.py"],
            }
        }
    )

    tools = await client.get_tools()

    agent = create_agent(
        model=llm,
        tools=select_tool(tools, "report_reviewer", "export_dashboard"),
        system_prompt=(
            "Ти агент експорту аналітичного звіту. "
            "Використовуй MCP-tool export_dashboard "
            "для експорту звіту у форматі JSON."
        ),
    )

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Виконай експорт dashboard. "
                        "Назва файлу: sales_dashboard. "
                        "Формат: json."
                    )
                }
            ]
        }
    )

    return Command(
        update={
            "report": {
                "status": "exported",
                "result": result["messages"][-1].text
            }
        },
        goto="supervisor"
    )


graph = StateGraph(AnalysisState)

# Supervisor
graph.add_node("supervisor", supervisor_node)

# Спеціалізовані агенти
graph.add_node("data_loader", data_loader_node)
graph.add_node("sales_analyst", sales_analyst_node)
graph.add_node("anomaly_detector", anomaly_detector_node)
graph.add_node("report_reviewer", report_reviewer_with_hitl)
# Початок
graph.add_edge(START, "supervisor")

conn = sqlite3.connect('agent_state.db', check_same_thread=False)

config = {'configurable': {'thread_id': 'demo-40'}}

async def main():
    async with AsyncSqliteSaver.from_conn_string(
        "agent_state.db"
    ) as saver:

        load_dotenv()
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
        os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT")

        app = graph.compile(
            checkpointer=saver
        )

        result = await app.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "Потрібно проаналізувати продажі за звітний період: 2026-Q1 "
                            "завантажити дані всіх регіонів, "
                            "обчислити виручку та середній чек, "
                            "виявити аномальні значення, "
                            "сформувати короткий аналітичний висновок."
                        )
                    )
                ],
                "current_agent": "",
            },
            config=config
        )

        # Approve:
        result = await app.ainvoke(Command(resume={'approved': True}), config=config)
        print("RESULT Approve:", result)

        #Reject:
        #result = await app.ainvoke(Command(resume={'approved': False, 'reason': 'Занадто дорого'}),config=config)
        #print("RESULT Reject:", result)

        print("---------------------")

        for message in result["messages"]:
            print(message.content)


if __name__ == "__main__":
    asyncio.run(main())