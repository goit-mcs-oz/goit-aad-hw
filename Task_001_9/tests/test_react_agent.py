
import os
import time
from unittest.mock import MagicMock

import pytest

# Встановлюємо тестовий ключ до імпорту react_agent.
os.environ.setdefault("OPENROUTER_API_KEY", "test-api-key")

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

import react_agent as agent


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def mock_runnable(mocker, attribute):
    """Мокає Runnable-об'єкт та його invoke()."""
    mocked = MagicMock()
    mocker.patch.object(agent, attribute, mocked)
    return mocked


def make_tool_call(
    tool_name="calculate_deadline",
    args=None,
    call_id="call_1",
):
    return {
        "name": tool_name,
        "args": args or {"start_date": "29.11.2026", "business_days": 10},
        "id": call_id,
        "type": "tool_call",
    }


# ---------------------------------------------------------------------
# Agent node tests
# ---------------------------------------------------------------------

def test_agent_node_calls_tool(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    expected_response = AIMessage(
        content="",
        tool_calls=[
            make_tool_call()
        ],
    )

    llm_mock.invoke.return_value = expected_response

    state = {
        "messages": [HumanMessage(content="Calculate deadline")],
        "step_count": 0,
    }

    result = agent.agent_node(state)

    llm_mock.invoke.assert_called_once_with(state["messages"])

    assert result["messages"] == [expected_response]
    assert result["step_count"] == 1


def test_agent_node_returns_final_answer(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    expected_response = AIMessage(
        content="This is the final answer."
    )

    llm_mock.invoke.return_value = expected_response

    state = {
        "messages": [HumanMessage(content="Hello")],
        "step_count": 0,
    }

    result = agent.agent_node(state)

    assert result["messages"] == [expected_response]
    assert result["step_count"] == 1


# ---------------------------------------------------------------------
# Safe agent node tests
# ---------------------------------------------------------------------

def test_agent_node_safe_calls_llm(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    response = AIMessage(content="Final answer")
    llm_mock.invoke.return_value = response

    mocker.patch.object(agent.detector, "check", return_value=False)

    state = {
        "messages": [HumanMessage(content="Hello")],
        "step_count": 0,
        "start": time.monotonic(),
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_called_once()

    assert result["messages"] == [response]
    assert result["step_count"] == 1
    assert "start" in result


def test_agent_node_safe_calls_tool(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    response = AIMessage(
        content="",
        tool_calls=[make_tool_call()],
    )

    llm_mock.invoke.return_value = response
    mocker.patch.object(agent.detector, "check", return_value=False)

    state = {
        "messages": [HumanMessage(content="Calculate deadline")],
        "step_count": 0,
        "start": time.monotonic(),
    }

    result = agent.agent_node_safe(state)

    assert result["messages"] == [response]
    assert result["step_count"] == 1


# ---------------------------------------------------------------------
# Tool node tests
# ---------------------------------------------------------------------

def test_tool_execution(mocker):
    tool_node_mock = mock_runnable(mocker, "tool_node")

    expected_result = {
        "messages": [
            ToolMessage(
                content='{"status": "success"}',
                tool_call_id="call_1",
                name="calculate_deadline",
            )
        ]
    }

    tool_node_mock.invoke.return_value = expected_result

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[make_tool_call()],
            )
        ],
        "step_count": 1,
    }

    result = agent.tools_node(state)

    tool_node_mock.invoke.assert_called_once_with(state)

    assert result == expected_result


# ---------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------

def test_should_continue_with_tools():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[make_tool_call()],
            )
        ]
    }

    result = agent.should_continue(state)

    assert result == "tools"


def test_should_continue_with_formatter():
    state = {
        "messages": [
            AIMessage(content="Final answer")
        ]
    }

    result = agent.should_continue(state)

    assert result == "formatter"


# ---------------------------------------------------------------------
# Safety tests
# ---------------------------------------------------------------------

def test_max_steps(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    state = {
        "messages": [HumanMessage(content="Test")],
        "step_count": agent.MAX_STEPS,
        "start": time.monotonic(),
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_not_called()

    assert len(result["messages"]) == 1
    assert result["step_count"] == agent.MAX_STEPS
    assert "ліміт кроків" in result["messages"][0].content.lower()


def test_timeout(mocker):
    mocker.patch.object(agent, "TIMEOUT_SECONDS", 0)

    llm_mock = mock_runnable(mocker, "llm_with_tools")

    state = {
        "messages": [HumanMessage(content="Test")],
        "step_count": 0,
        "start": time.monotonic() - 1,
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_not_called()

    assert len(result["messages"]) == 1
    assert result["step_count"] == 0
    assert "timeout" in result["messages"][0].content.lower()


def test_loop_detection(mocker):
    mocker.patch.object(
        agent.detector,
        "check",
        return_value=True,
    )

    llm_mock = mock_runnable(mocker, "llm_with_tools")

    llm_mock.invoke.return_value = AIMessage(
        content="",
        tool_calls=[make_tool_call()],
    )

    state = {
        "messages": [HumanMessage(content="Repeat this")],
        "step_count": 1,
        "start": time.monotonic(),
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_called_once()

    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Loop detected, stopping."


# ---------------------------------------------------------------------
# Structured output tests
# ---------------------------------------------------------------------

def test_structured_output(mocker):
    expected_response = agent.AgentResponse(
        answer="Тестова відповідь",
        confidence=0.95,
        sources=["calculate_deadline"],
    )

    structured_mock = mock_runnable(mocker, "structured_llm")
    structured_mock.invoke.return_value = expected_response

    state = {
        "messages": [
            HumanMessage(content="Test"),
            AIMessage(content="Test answer"),
        ]
    }

    result = agent.structured_output(state)

    structured_mock.invoke.assert_called_once()

    # Перевіряємо вхідні повідомлення formatter.
    messages = structured_mock.invoke.call_args.args[0]

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    assert result["final_response"] == expected_response


# ---------------------------------------------------------------------
# Full graph integration test
# ---------------------------------------------------------------------

def test_full_react_cycle(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")
    tool_node_mock = mock_runnable(mocker, "tool_node")
    structured_mock = mock_runnable(mocker, "structured_llm")

    # LoopDetector не повинен зупиняти нормальний цикл.
    mocker.patch.object(
        agent.detector,
        "check",
        return_value=False,
    )

    # 1. LLM requests tool execution.
    tool_call_response = AIMessage(
        content="",
        tool_calls=[
            make_tool_call()
        ],
    )

    # 2. LLM generates final answer.
    final_response = AIMessage(
        content="Кінцева дата: 11.12.2026."
    )

    llm_mock.invoke.side_effect = [
        tool_call_response,
        final_response,
    ]

    # 3. Tool execution result.
    tool_node_mock.invoke.return_value = {
        "messages": [
            ToolMessage(
                content='{"status": "success", "data": {"deadline": "11.12.2026"}}',
                tool_call_id="call_1",
                name="calculate_deadline",
            )
        ]
    }

    # 4. Formatter result.
    expected_response = agent.AgentResponse(
        answer="Кінцева дата: 11.12.2026.",
        confidence=0.95,
        sources=["calculate_deadline"],
    )

    structured_mock.invoke.return_value = expected_response

    initial_state = {
        "messages": [
            HumanMessage(content="Calculate a deadline of 10 days.")
        ],
        "step_count": 0,
        "start": time.monotonic(),
        "final_response": None,
    }

    # У твоєму react_agent.py граф називається react_app.
    result = agent.react_app.invoke(initial_state)

    assert llm_mock.invoke.call_count == 2
    tool_node_mock.invoke.assert_called_once()
    structured_mock.invoke.assert_called_once()

    assert result["final_response"] == expected_response
    assert result["final_response"].answer == "Кінцева дата: 11.12.2026."

    assert result["step_count"] == 2
    assert len(result["messages"]) == 4


# ---------------------------------------------------------------------
# AgentResponse validation tests
# ---------------------------------------------------------------------

def test_agent_response_valid():
    response = agent.AgentResponse(
        answer="Відповідь",
        confidence=0.9,
        sources=["search_legislation"],
    )

    assert response.answer == "Відповідь"
    assert response.confidence == 0.9


def test_agent_response_invalid_confidence():
    with pytest.raises(Exception):
        agent.AgentResponse(
            answer="Відповідь",
            confidence=1.5,
            sources=[],
        )