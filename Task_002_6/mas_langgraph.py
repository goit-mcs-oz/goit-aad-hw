import os
import asyncio
from typing import Annotated, Literal, TypedDict

from langgraph.types import Command
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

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
    user_request: str
    current_agent: str
    sales_data: dict
    kpis: dict
    anomalies: dict
    report: dict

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

def supervisor_node(state: AnalysisState) -> Command[
    Literal[
        "data_loader",
       # "sales_analyst",
       # "anomaly_detector",
       # "report_reviewer",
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
    5. Після успішної перевірки — human approval.
    6. Після погодження — END.
    7. Якщо перевірка не пройдена — повернися до відповідного
       етапу аналізу або завершуй процес, якщо є критична помилка.

    Не пропускай обов'язкові етапи.
    Не дозволяй автоматичний експорт без підтвердження людини.

    Поточний стан:
    {context}

    Визнач наступного агента на основі поточного стану.
    Поверни лише одне слово: data_loader або sales_analyst або anomaly_detector або report_reviewer
    """

    response = llm.invoke(prompt)
    current_agent = response.text.strip()
    print('!!!! current_agent:', current_agent)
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
                "current_agent": "data_loader"
            },
            goto="data_loader"
        )
    
    if "anomaly_detector" in current_agent:
        return Command(
            update={
                    "current_agent": "data_loader"
            },
            goto="data_loader"
        )

    if "report_reviewer" in current_agent:
        return Command(
            update={
                     "current_agent": "data_loader"
            },
            goto="data_loader"
        )

    return Command(
        update={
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
        model="google/gemini-3.8-flash",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "Ти агент завантаження данних. "
            "Використовуй MCP-tool що завантажує дані про продажі за вказаний звітний період та регіон."
        ),
    )

    user_request = state.get('user_request',  _last_user_message(state)) 

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Завантаж данні і поверни результат який надає tool для періоду вказаному в "
                    "{user_request}",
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


graph = StateGraph(AnalysisState)

# Supervisor
graph.add_node("supervisor", supervisor_node)

# Спеціалізовані агенти
graph.add_node("data_loader", data_loader_node)
#graph.add_node("sales_analyst", sales_analyst)
#graph.add_node("anomaly_detector", anomaly_detector)
#graph.add_node("report_reviewer", report_reviewer)
#graph.add_node("human_approval", human_approval)

# Початок
graph.add_edge(START, "supervisor")

# Після кожного агента повертаємо контроль Supervisor
#for agent in [
 #   "data_loader",
    #"sales_analyst",
    #"anomaly_detector",
    #"report_reviewer",
#]:
 #   graph.add_edge(agent, "supervisor")

# Компіляція
app = graph.compile(
    #checkpointer=memory
)

async def main():
    result = await app.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Потрібно проаналізувати продажі за 2026-Q1: "
                        "завантажити дані всіх регіонів, "
                        "обчислити виручку та середній чек, "
                        "виявити аномальні значення, "
                        "сформувати короткий аналітичний висновок."
                    )
                )
            ],
            "current_agent": "",
        }
    )

    for message in result["messages"]:
        print(message.content)


if __name__ == "__main__":
    asyncio.run(main())