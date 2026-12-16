import operator
import os
import time
from typing import Annotated, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from knowledge import search_legislation
from logger import TrajectoryLogger
from safety import LoopDetector
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command, interrupt

from tools import calculate_deadline, generate_document, penalty_calculator, submit_document

class AgentResponse(BaseModel):
    answer: str = Field(
        description="Повна відповідь користувачу українською мовою"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Рівень впевненості у відповіді від 0 до 1"
    )
    sources: List[str] = Field(
        description="Список джерел інформації або використаних tools"
    )

 
# ── State ────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    start: int
    final_response: Optional[AgentResponse]
 
# ── LLM з tools ──────────────────────────────────────────────────
load_dotenv()
os.environ['OPENROUTER_API_KEY'] = os.getenv("OPENROUTER_API_KEY")
llm = ChatOpenAI(
    model="google/gemini-3.8-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)

tools = [calculate_deadline, generate_document, penalty_calculator, search_legislation, submit_document]  #  tools
llm_with_tools = llm.bind_tools(tools)

# --------------------

detector = LoopDetector(max_repeats=3)

# ── Вузол agent ──────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """LLM приймає рішення: викликати tool чи відповісти."""
    response = llm_with_tools.invoke(state['messages'])
    return {
        'messages': [response],
        'step_count': state.get('step_count', 0) + 1,
    }

MAX_STEPS = 10
TIMEOUT_SECONDS = 120
 
def agent_node_safe(state: AgentState) -> dict:
    """Agent з max_steps та timeout."""
    step = state.get('step_count', 0)

    # Max steps check
    if step >= MAX_STEPS:
        return {
            'messages': [AIMessage(content=(
                f'Досягнуто ліміт кроків ({MAX_STEPS}). '
                f'Часткова відповідь: оброблено {step} кроків.'
            ))],
            'step_count': step,
        }

    start = state.get('start', time.monotonic())
    elapsed = (time.monotonic() - start)
    if elapsed >= TIMEOUT_SECONDS:
        return {
                'messages': [AIMessage(content=(
                    f'Досягнуто timeout ({TIMEOUT_SECONDS}). '
                    f'Часткова відповідь: оброблено {step} кроків.'
                ))],
                'step_count': step,
            }

 
    response = llm_with_tools.invoke(state['messages'])

    tool_calls = []
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call['name']
            tool_args = tool_call['args']

            tool_calls.append(tool_name)

            if detector.check(tool_name, tool_args):
                return {'messages': [AIMessage(content='Loop detected, stopping.')]}

    logger.log_step(
        step_num=step + 1,
        node='agent',
        input_data=state['messages'][-1].content,
        output_data=response.content,
        tool_calls=tool_calls,
    )

    return {
        'messages': [response],
        'step_count': step + 1,
        'start': start,
    }

tool_node = ToolNode(tools)

def tools_node(state: AgentState) -> dict:
    calls = state['messages'][-1].tool_calls
    for call in calls:
        if call['name'] == 'submit_document':
            approval = interrupt({'action': call['name'], 'args': call['args']})
            if not approval.get('approved'):
                return {'messages': [
                    ToolMessage(content='Відхилено оператором', tool_call_id=c['id'])
                    for c in calls
                ]}

    input_messages = state['messages']

    # Виконання tools
    result = tool_node.invoke(state)

    # Отримуємо ToolMessage
    tool_messages = result.get('messages', [])

    ai_message = state['messages'][-1]

    for message in tool_messages:
        tool_call = next(
            call for call in ai_message.tool_calls
            if call['id'] == message.tool_call_id
        )

        tool_args = tool_call['args']

        logger.log_step(
            step_num=state.get('step_count', 0),
            node='tools',
            input_data=f'{message.name}: {tool_args}',
            output_data=message.content,
        )

    return result

# ── Router ───────────────────────────────────────────────────────
def should_continue(state: AgentState) -> Literal['tools', '__end__']:
    """Якщо LLM повернув tool_calls → tools, інакше → end."""
    last_msg = state['messages'][-1]
    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
        return 'tools'
    return 'formatter'

structured_llm = llm.with_structured_output(AgentResponse)

def _structured_output(state: AgentState) -> dict:
    response = structured_llm.invoke(state['messages'])
    return {
        'final_response': response
    }

def structured_output(state: AgentState) -> dict:
    """Перетворює фінальну відповідь агента на AgentResponse."""

    last_message = state["messages"][-1]

    response = structured_llm.invoke([
        SystemMessage(content="""
            Ти — formatter відповідей AI-асистента.
            Перетвори відповідь на структурований об'єкт AgentResponse.
            Відповідай українською мовою.
            Не вигадуй джерела.
            confidence має бути числом від 0 до 1.
            sources має містити використані інструменти або джерела.
        """),
        HumanMessage(content=str(last_message.content))
    ])

    return {
        "final_response": response
    }

# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(AgentState)
graph.add_node('agent', agent_node_safe)
graph.add_node('tools', tools_node)
graph.add_node('formatter', structured_output)
 
graph.add_edge(START, 'agent')
graph.add_conditional_edges('agent', should_continue,
    {
        'tools': 'tools',
        'formatter': 'formatter',
    })
graph.add_edge('tools', 'agent')  # після tools → назад до agent
graph.add_edge('formatter', END)
 
react_app = graph.compile()

# ── Запуск ───────────────────────────────────────────────────────

logger = TrajectoryLogger()

if __name__ == "__main__":

    result = react_app.invoke({
        'messages': 
        [SystemMessage(content="""
                Ти — AI-асистент, який відповідає на запитання користувача.
                Правила:
                1. Відповідай українською мовою.
                2. Відповідай послідовно на всі запитання.
                3. Якщо запит містить декілька питань, не пропускай жодного.
                4. Використовуй доступні tools для отримання актуальної інформації.
                5. Не вигадуй дані, якщо не маєш достовірної інформації.
            """),
            #HumanMessage(content='Мій роботодавець не виплатив зарплату за 2 місяці. Які мої права, які строки, що робити?. ' \
            #'Знайди релевантне законодавство, порахуй строки, підготуй шаблон скарги')
            HumanMessage(
                content=(
                    "Роботодавець виплачує зарплату із затримкою та не компенсує "
                    "втрату частини доходів через інфляцію. Чи має він на це право? "
                    "Знайди релевантні норми законодавства України, поясни порядок "
                    "розрахунку компенсації, відповідальність роботодавця."
                ))
            ],
        'step_count': 0,
    })

    logger.save('trajectory.json')

if __name__ == "__main__":
    # Фінальна відповідь:
    print(result['messages'][-1].content)
    print('final_response:',result['final_response'])
    print(f'Steps: {result["step_count"]}')