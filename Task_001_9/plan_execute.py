
import operator
import os
import sqlite3
from typing import Annotated, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from pydantic import BaseModel, Field

from knowledge import search_legislation
from tools import calculate_deadline, generate_document, penalty_calculator, submit_document
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver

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
    updated_steps: Optional[List[str]] = Field(
        default=None,
        description="Updated plan steps"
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
tools = [calculate_deadline, generate_document, penalty_calculator, search_legislation] 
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
RISKY_TOOLS = {'submit_document'}  # Набір ризикових tools

 # ── Executor Node ────────────────────────────────────────────────

def executor_with_hitl(state: PlanExecuteState) -> dict:
    """Executor з interrupt для ризикових tools."""
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'completed': True}
 
    current_step = plan[step_idx]
    llm_with_tools = llm.bind_tools(tools + [submit_document])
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
                    tool_fn = tools_by_name.get(tc['name'], submit_document)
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

# Компілюємо БЕЗ checkpointer
"""
app = graph.compile()

result = app.invoke({
    "messages": [
        HumanMessage(
            content='Мій роботодавець не виплатив зарплату за 2 місяці. Які мої права, які строки, що робити?. ' \
            'Знайди релевантне законодавство, порахуй строки, підготуй шаблон скарги'
        )
    ],
    "plan": [],
    "current_step": 0,
    "results": [],
    "completed": False,
})

#print(result)
"""

conn = sqlite3.connect('agent_state.db', check_same_thread=False)
saver = SqliteSaver(conn)

config = {'configurable': {'thread_id': 'hitl-demo-05'}}
 
# Компілюємо граф з checkpointer
app_with_memory = graph.compile(checkpointer=saver)

result = app_with_memory.invoke(
    {
        'messages': [
            HumanMessage(content="Мій роботодавець не виплатив зарплату за 2 місяці. Які мої права, які строки, що робити?'. " \
            "Знайди релевантне законодавство, порахуй строки, підготуй шаблон скарги, зроби подання документа")
            ],
        'plan': [],
        'current_step': 0,
        'results': [],
        'completed': False,
    },
    config=config,
)

state = app_with_memory.get_state(config)
print(f'Restored state: step={state.values.get("current_step")}')
print(f'Plan: {state.values.get("plan")}')
print(f'Results so far: {state.values.get("results")}')

#print("INTERRUPT:", result.get("__interrupt__"))

#print("-----------")

# Approve:
#result = app_with_memory.invoke(Command(resume={'approved': True}), config=config)
#print("RESULT Approve:", result)

#Reject:
#result = app_with_memory.invoke(Command(resume={'approved': False, 'reason': 'Занадто дорого'}),config=config)
#print("RESULT Reject:", result)