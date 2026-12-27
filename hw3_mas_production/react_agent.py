import time

from logger import TrajectoryLogger
from safety import LoopDetector
from pydantic import BaseModel, Field, field_validator, model_validator
import os
from typing import List, Optional, TypedDict, Annotated, Literal
import operator
from langchain_core.messages import AIMessage
from tools import get_distance, get_latitude_longitude, get_weather
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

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
    elapsed: int
    final_response: Optional[AgentResponse]
 
# ── LLM з tools ──────────────────────────────────────────────────
load_dotenv()
os.environ['OPENROUTER_API_KEY'] = os.getenv("OPENROUTER_API_KEY")

llm = ChatOpenAI(
    model="deepseek/deepseek-v4.1-flash-1214",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)
 
# Список tools
tools = [get_weather, get_latitude_longitude, get_distance]  # Додайте всі ваші tools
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

    start = state.get('start', 0)
    if start > 0:
        full_elapsed = state.get('elapsed') + (time.monotonic() - start)
        print('full_elapsed:', full_elapsed)
        if full_elapsed >= TIMEOUT_SECONDS:
            return {
                    'messages': [AIMessage(content=(
                        f'Досягнуто timeout ({TIMEOUT_SECONDS}). '
                        f'Часткова відповідь: оброблено {step} кроків.'
                    ))],
                    'step_count': step,
                }
    else:
        full_elapsed = 0


    start = time.monotonic()
 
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
        'elapsed': full_elapsed,
    }

tool_node = ToolNode(tools)

def tools_node(state: AgentState) -> dict:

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

def structured_output(state: AgentState) -> dict:
    response = structured_llm.invoke(state['messages'])
    return {
        'final_response': response
    }
 
# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(AgentState)
#graph.add_node('agent', agent_node)
graph.add_node('agent', agent_node_safe)
#graph.add_node('tools', ToolNode(tools))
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
 
react_agent = graph.compile()

 
# ── Запуск ───────────────────────────────────────────────────────

logger = TrajectoryLogger()

if __name__ == "__main__":

    result = react_agent.invoke({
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
            HumanMessage(content='1. Яка відстань між Kyiv і Lviv? 2. Як погода у Lviv на 30.11.2026?')],
        'step_count': 0,
    })

logger.save('trajectory.json')

if __name__ == "__main__":
    # Фінальна відповідь:
    print(result['messages'][-1].content)
    print('final_response:',result['final_response'])
    print(f'Steps: {result["step_count"]}')