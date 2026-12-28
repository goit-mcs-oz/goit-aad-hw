import os
import operator, sqlite3, time
from typing import Annotated, Literal, TypedDict
from langgraph.types import Command
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pydantic import BaseModel, Field
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from react_agent import react_agent
from plan_execute import plan_execute_agent_with_memory

# ── State (з ДЗ1: step_count, trajectory; з ДЗ2: plan, current_step, results) ──
class MASState(TypedDict):
    messages: Annotated[list, operator.add]
    current_agent: str
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int                                  # з ДЗ1: max_steps
    trajectory: Annotated[list, operator.add]         # з ДЗ1: розширений agent_name
    completed: bool
    pending_approval: bool                            # для HITL (Завд. 4)

# ── Structured output для supervisor ──
class RouteDecision(BaseModel):
    """Рішення супервізора, до якого агента надіслати запит."""
    action: Literal['informer', 'booker', 'researcher', 'general'] = Field(
        description='Цільовий агент або "general" для нерозпізнаних запитів',
    )
    reasoning: str = Field(description='Коротке пояснення вибору')

def _last_user_message(state: MASState) -> str:
    """
    Повертає останнє повідомлення користувача зі state.
    Це окрема допоміжна функція, щоб не дублювати однаковий код.
    """
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message.content
    return ""

# ── LLM ──
model = 'deepseek/deepseek-v4.1-flash-1214'

load_dotenv()
llm = ChatOpenAI(
    model=model,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
supervisor_llm = llm.with_structured_output(RouteDecision)

# ── Reused з ДЗ1: розширений TrajectoryLogger ──
def log_step(agent: str, node: str, action: str, output: str, tools: list = None) -> dict:
    return {
        'agent_name': agent, 'node': node, 'action': action[:200],
        'output': output[:300], 'tools': tools or [],
        'timestamp': time.time(),
    }

# ── Supervisor вузол ──
SUPERVISOR_SYSTEM = """Ти — супервізор customer-support MAS. Маршрутизуй запит:
- informer: запитання про погоду на місці, відстані
- booker: про бронювання готелів
- researcher: довідкові питання: "які правила", "що таке X" щодо подорожей
- general: вітання, нерозпізнані запити

Поверни RouteDecision з action та коротким reasoning."""

def supervisor_node(state: MASState) -> dict:
    user_msg = state['messages'][-1].content if state['messages'] else ''
    decision = supervisor_llm.invoke([
        ('system', SUPERVISOR_SYSTEM),
        ('user', user_msg),
    ])
    print('!!!! decision.action:', decision.action)
    return {
        'current_agent': decision.action,
        'step_count': state.get('step_count', 0) + 1,
        'trajectory': [log_step('supervisor', 'route', user_msg,
                                f'→ {decision.action}: {decision.reasoning}')],
    }

# ── Agent-вузли ──
# Реалізуйте, перевикористовуючи код з ДЗ1/ДЗ2:
# booker_agent  — Plan-and-Execute (з ДЗ2): planner_llm → executor → replanner
# advisor_agent     — ReAct з max_steps + timeout (з ДЗ1): llm.bind_tools → ToolNode → цикл
# researcher_agent — Agentic RAG з ChromaDB (з ДЗ2): search_knowledge → llm.invoke
# general_agent  — fallback для нерозпізнаних запитів

# ── Router (conditional edge) ──
def route(state: MASState) -> Literal['booker', 'informer', 'researcher', 'researcher', '__end__']:
    if state.get('completed'): return '__end__'
    return state.get('current_agent', 'general')

def route_after_agent(state: MASState):
    if state.get('completed', False):
        return END

    return 'supervisor'

def booker_agent(state: MASState) -> dict:
    user_request = _last_user_message(state)
    config = {'configurable': {'thread_id': 'demo-01'}}

    result = plan_execute_agent_with_memory.invoke(
    {
        'messages': [
             HumanMessage(content=f'{user_request}')
            ],
        'plan': [],
        'current_step': 0,
        'results': [],
        'completed': False,
    },
    config=config,
    )

    # Approve:
    result = plan_execute_agent_with_memory.invoke(Command(resume={'approved': True}), config=config)
    #print("RESULT Approve:", result)

    return {
            'results': [*state['results'], result["messages"][-1].text],
            'pending_approval': True,
            'completed': True
        }    

def informer_agent(state: MASState) -> dict:
    user_request = _last_user_message(state)
    
    result = react_agent.invoke({
        'messages': 
        [SystemMessage(content="""
                Ти — AI-асистент дослідник, який відповідає на запитання користувача.
                Правила:
                1. Відповідай українською мовою.
                2. Відповідай послідовно на всі запитання.
                3. Якщо запит містить декілька питань, не пропускай жодного.
                4. Використовуй доступні tools для отримання актуальної інформації.
                5. Не вигадуй дані, якщо не маєш достовірної інформації."""),
                HumanMessage(content=f'{user_request}')],
                'step_count': 0,
    })
    
    return {
            'results': [*state['results'], result["messages"][-1].text],
            'completed': True
        }

def researcher_agent(state: MASState) -> dict:
    user_request = _last_user_message(state)
    config = {'configurable': {'thread_id': 'demo-01'}}

    result = plan_execute_agent_with_memory.invoke(
    {
        'messages': [
            HumanMessage(content=f'{user_request}')
            ],
        'plan': [],
        'current_step': 0,
        'results': [],
        'completed': False,
    },
    config=config,
    )

    return {
            'results': [*state['results'], result["messages"][-1].text],
            'completed': True
        }

def general_agent(state: MASState) -> dict:
    user_request = _last_user_message(state)

    agent = create_agent(
            model=llm,
            system_prompt=(
                "Ти агент який відповідає на загальні питання. "
            ),
        )
    
    result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"{user_request}",
                    }
                ]
            }
        )

    return {
            'results': [*state['results'], result["messages"][-1].text],
            'completed': True
        }

# ── Граф ──
g = StateGraph(MASState)
g.add_node('supervisor', supervisor_node)
g.add_node('booker', booker_agent)
g.add_node('informer', informer_agent)
g.add_node('researcher', researcher_agent)
g.add_node('general', general_agent)

g.add_edge(START, 'supervisor')
g.add_conditional_edges(
    'supervisor',
    route,
    {
        'booker': 'booker',
        'informer': 'informer',
        'researcher': 'researcher',
        'general': 'general',
        '__end__': END,
    }
)
for agent in ['booker', 'informer', 'researcher', 'general']:
    g.add_conditional_edges(
        agent,
        route_after_agent,
        {
            END: END,
            'supervisor': 'supervisor',
        }
    )

# ── Checkpointer ──
conn = sqlite3.connect('agent_state.db', check_same_thread=False)
saver = SqliteSaver(conn)
app = g.compile(checkpointer=saver)

# ── Демо ──
if __name__ == "__main__":
    for tid, query in [('1', 'Яка погода у Києві на 30.12.2026?'),
                       #('2', 'Популярні туристичні місця України'),
                       #('3', "Виконай бронювання, Hilton на 31.12.2026, 3 ночі, Загальна вартість 300 EUR" \
                        #    "Одразу перейти до бронювання з фіксованими параметрами")
                       ]:
        config = {'configurable': {'thread_id': f'demo-{tid}'}}
        result = app.invoke({
            'messages': [HumanMessage(content=query)], 'current_agent': '',
            'plan': [], 'current_step': 0, 'results': [],
            'step_count': 0, 'trajectory': [], 'completed': False, 'pending_approval': False,
        }, config=config)
        print(f'\n[demo-{tid}] {query[:50]}... → agent={result["current_agent"]}')
        print(f'  trajectory steps: {len(result["trajectory"])}')
        print('Result:', result["results"])