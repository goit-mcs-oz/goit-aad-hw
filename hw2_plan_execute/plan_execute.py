from knowledge import search_knowledge
from tools import book_hotel, get_distance, get_latitude_longitude, get_weather
from pydantic import BaseModel, Field
from typing import Annotated, TypedDict, Literal
import operator
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
 
# ── Structured Output Models ─────────────────────────────────────
class Plan(BaseModel):
    """План виконання задачі."""
    goal: str = Field(description='Головна ціль задачі')
    steps: list[str] = Field(description='Список кроків для досягнення цілі')
 
class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""
    action: Literal['continue', 'replan', 'finish'] = Field(
        description='continue=виконати наступний крок, replan=змінити план, finish=завершити'
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description='Оновлені кроки (тільки якщо action=replan)',
    )
    reasoning: str = Field(description='Пояснення рішення')
 
# ── State ────────────────────────────────────────────────────────
class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]           # список кроків
    current_step: int         # поточний крок (0-indexed)
    results: list[str]        # результати виконаних кроків
    completed: bool
 
# ── LLM ──────────────────────────────────────────────────────────
load_dotenv()

llm = ChatOpenAI(
    model="google/gemini-3.8-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
 
# tools
tools = [get_weather, get_latitude_longitude, get_distance, search_knowledge]
tools_by_name = {t.name: t for t in tools}
 
# ── Planner Node ─────────────────────────────────────────────────
def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі."""
    user_msg = state['messages'][0] if state['messages'] else ''
    prompt = (
        f'Створи план для виконання задачі: {user_msg}\n'
        f'Розбий на 2-5 конкретних кроків. Кожен крок має бути виконуваним.'
    )
    plan = planner_llm.invoke(prompt)
    return {
        'plan': plan.steps,
        'current_step': 0,
        'results': [],
        'messages': [AIMessage(content=f'План: {plan.steps}')],
    }
 
# ── Executor з HITL ──────────────────────────────────────────────
RISKY_TOOLS = {'book_hotel'}  # Набір ризикових tools
 
# ── Executor Node ────────────────────────────────────────────────
 
def executor_with_hitl(state: PlanExecuteState) -> dict:
    """Executor з interrupt для ризикових tools."""
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'completed': True}
 
    current_step = plan[step_idx]
    llm_with_tools = llm.bind_tools(tools + [book_hotel])
    response = llm_with_tools.invoke(
        f'Виконай цей крок: {current_step}\n'
        f'Попередні результати: {state["results"]}'
    )

    result = response.text
    # Перевірити, чи tool ризиковий
    if hasattr(response, 'tool_calls') and response.tool_calls:
        for tc in response.tool_calls:
            if tc['name'] in RISKY_TOOLS:
                # ── INTERRUPT: зупинити для підтвердження ────────
                approval = interrupt({
                    'action': tc['name'],
                    'args': tc['args'],
                    'message': (
                        f'Підтвердіть ризикову дію:\n'
                        f'Tool: {tc["name"]}\n'
                        f'Параметри: {tc["args"]}'
                    ),
                })
 
                if isinstance(approval, dict) and approval.get('approved'):
                    # Виконати tool після підтвердження
                    tool_fn = tools_by_name.get(tc['name'], book_hotel)
                    result = tool_fn.invoke(tc['args'])
                    # Повертаємо результат tool, НЕ перезаписуємо response.content
                    return {
                        'current_step': step_idx + 1,
                        'results': [*state['results'], f'Крок {step_idx+1}: {tc["name"]}: {result}'],
                        'messages': [AIMessage(content=f'Крок {step_idx+1}: {result}')],
                    }
                else:
                    result = f'Відхилено оператором: {approval.get("reason", "") if isinstance(approval, dict) else ""}'
                    return {
                        'current_step': step_idx + 1,
                        'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
                        'messages': [AIMessage(content=result)],
                    }
            else:
                tool_fn = tools_by_name.get(tc['name'])
                if tool_fn:
                    tool_result = tool_fn.invoke(tc['args'])
                    result = f'{tc["name"]}: {tool_result}'

    return {
        'current_step': step_idx + 1,
        'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
        'messages': [AIMessage(content=f'Виконано крок {step_idx+1}: {result}')],
    }

def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану."""
    step_idx = state['current_step']
    plan = state['plan']
 
    if step_idx >= len(plan):
        return {'completed': True}
 
    current_step = plan[step_idx]
 
    # Виконати крок через LLM з tools
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(
        f'Виконай цей крок: {current_step}\n'
        f'Попередні результати: {state["results"]}'
    )
 
    # Якщо LLM викликав tool — виконати
    result = response.text
    if hasattr(response, 'tool_calls') and response.tool_calls:
        for tc in response.tool_calls:
            tool_fn = tools_by_name.get(tc['name'])
            if tool_fn:
                tool_result = tool_fn.invoke(tc['args'])
                result = f'{tc["name"]}: {tool_result}'
 
    return {
        'current_step': step_idx + 1,
        'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
        'messages': [AIMessage(content=f'Виконано крок {step_idx+1}: {result}')],
    }
 
# ── Replanner Node ───────────────────────────────────────────────
def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати або завершити."""
    plan = state['plan']
    step_idx = state['current_step']
    results = state['results']
 
    if step_idx >= len(plan):
        return {'completed': True}
 
    remaining = plan[step_idx:]
    prompt = (
        f'Оціни прогрес виконання:\n'
        f'План: {plan}\n'
        f'Виконано кроків: {step_idx}/{len(plan)}\n'
        f'Результати: {results}\n'
        f'Залишилось: {remaining}\n'
        f'Рішення: continue (наступний крок), replan (змінити план), finish (завершити)?'
    )
    decision = replanner_llm.invoke(prompt)
 
    if decision.action == 'finish':
        return {'completed': True, 'messages': [AIMessage(content=f'Завершено: {decision.reasoning}')]}
    elif decision.action == 'replan' and decision.updated_steps:
        return {'plan': decision.updated_steps, 'current_step': 0}
 
    return {}  # continue — нічого не змінювати
 
# ── Router ───────────────────────────────────────────────────────
def should_end(state: PlanExecuteState) -> Literal['executor', '__end__']:
    if state.get('completed'):
        return '__end__'
    return 'executor'
 
# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(PlanExecuteState)
graph.add_node('planner', planner_node)
graph.add_node('executor', executor_node)
#graph.add_node('executor', executor_with_hitl)
graph.add_node('replanner', replanner_node)
 
graph.add_edge(START, 'planner')
graph.add_edge('planner', 'executor')
graph.add_edge('executor', 'replanner')
graph.add_conditional_edges('replanner', should_end)

# Компілюємо БЕЗ checkpointer (додамо в Завданні 2)
app = graph.compile()

print('--------------- Завдвння 1 -------------------')

result = app.invoke({
    "messages": [
        HumanMessage(
            content="'1. Яка відстань між Kyiv і Lviv? 2. Як погода у Lviv на 15.12.2026?'?"
        )
    ],
    "plan": [],
    "current_step": 0,
    "results": [],
    "completed": False,
})

print(result)

print('----------------------------------')

result = app.invoke({
    "messages": [
        HumanMessage(
            content="Порівняти погоду у Kyiv та Lviv на 15.12.2026 ?"
        )
    ],
    "plan": [],
    "current_step": 0,
    "results": [],
    "completed": False,
})

print(result)

print('--------------- Завдвння 2 -------------------')

conn = sqlite3.connect('agent_state.db', check_same_thread=False)
saver = SqliteSaver(conn)
 
# Компілюємо граф з checkpointer
app_with_memory = graph.compile(checkpointer=saver)

# ── Запуск з thread_id ───────────────────────────────────────────
config = {'configurable': {'thread_id': 'session-007'}}
 
# Перший запуск

result = app_with_memory.invoke(
    {
        'messages': [HumanMessage( content="'1. Яка відстань між Kyiv і Lviv? 2. Як погода у Lviv на 15.12.2026?")],
        'plan': [],
        'current_step': 0,
        'results': [],
        'completed': False,
    },
    config=config,
)
print(f'Steps completed: {result["current_step"]}')

 
# ── Відновлення стану (після перезапуску програми) ────────────────
# Той самий thread_id → продовжить з останнього checkpoint

state = app_with_memory.get_state(config)
print(f'Restored state: step={state.values.get("current_step")}')
print(f'Plan: {state.values.get("plan")}')
print(f'Results so far: {state.values.get("results")}')

print('--------------- Завдвння 3 -------------------')

result = app.invoke({
    "messages": [
        HumanMessage(
            content="Популярні туристичні місця України"
        )
    ],
    "plan": [],
    "current_step": 0,
    "results": [],
    "completed": False,
})

print(result)

#print('--------------- Завдвння 4 -------------------')
"""
config = {'configurable': {'thread_id': 'hitl-demo-41'}}

result = app_with_memory.invoke(
    {
        'messages': [
            HumanMessage(content="Виконай бронювання, Hilton на 15.12.2026, 3 ночі, Загальна вартість 300 EUR" \
            "Одразу перейти до бронювання з фіксованими параметрами")
            ],
        'plan': [],
        'current_step': 0,
        'results': [],
        'completed': False,
    },
    config=config,
)
"""
#print("RESULT:", result)
#print("INTERRUPT:", result.get("__interrupt__"))

#print("-----------")

# Approve:
#result = app_with_memory.invoke(Command(resume={'approved': True}), config=config)
#print("RESULT Approve:", result)

#Reject:
#result = app_with_memory.invoke(Command(resume={'approved': False, 'reason': 'Занадто дорого'}),config=config)
#print("RESULT Reject:", result)


