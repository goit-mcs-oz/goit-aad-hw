from pydantic import BaseModel, Field, field_validator, model_validator
import os
from typing import List, Optional, TypedDict, Annotated, Literal
import operator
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
    final_response: Optional[AgentResponse]
 
# ── LLM з tools ──────────────────────────────────────────────────
load_dotenv()
os.environ['OPENROUTER_API_KEY'] = os.getenv("OPENROUTER_API_KEY")

llm = ChatOpenAI(
    model="google/gemini-2.5-flash",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)
 
# Список ваших tools (з Завдання 1)
tools = [get_weather, get_latitude_longitude, get_distance]  # Додайте всі ваші tools
llm_with_tools = llm.bind_tools(tools)
 
# ── Вузол agent ──────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """LLM приймає рішення: викликати tool чи відповісти."""
    response = llm_with_tools.invoke(state['messages'])
    return {
        'messages': [response],
        'step_count': state.get('step_count', 0) + 1,
    }
 
# ── Router ───────────────────────────────────────────────────────
def should_continue(state: AgentState) -> Literal['tools', '__end__']:
    """Якщо LLM повернув tool_calls → tools, інакше → end."""
    last_msg = state['messages'][-1]
    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
        return 'tools'
    return 'structured_output'

structured_llm = llm.with_structured_output(AgentResponse)

def structured_output_node(state: AgentState) -> dict:
    response = structured_llm.invoke(state['messages'])
    return {
        'final_response': response
    }
 
# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(AgentState)
graph.add_node('agent', agent_node)
graph.add_node('tools', ToolNode(tools))
graph.add_node('structured_output', structured_output_node)
 
graph.add_edge(START, 'agent')
graph.add_conditional_edges('agent', should_continue,
    {
        'tools': 'tools',
        'structured_output': 'structured_output',
    })
graph.add_edge('tools', 'agent')  # після tools → назад до agent
graph.add_edge('structured_output', END)
 
app = graph.compile()
 
# ── Запуск ───────────────────────────────────────────────────────
result = app.invoke({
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
 
# Фінальна відповідь:
print(result['messages'][-1].content)
print('final_response:',result['final_response'])
print(f'Steps: {result["step_count"]}')