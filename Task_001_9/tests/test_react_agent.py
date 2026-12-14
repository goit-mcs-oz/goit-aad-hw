
import time
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

import react_agent as agent


# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------

def mock_runnable(mocker, attribute):
    """
    Замінює Runnable-об'єкт на MagicMock.
    Це дозволяє мокати його метод invoke().
    """
    mocked = MagicMock()
    mocker.patch.object(agent, attribute, mocked)
    return mocked


# ---------------------------------------------------------------------
# Agent node tests
# ---------------------------------------------------------------------

def test_agent_calls_tool(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    expected_response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_deadline",
                "args": {"days": 10},
                "id": "call_1",
                "type": "tool_call",
            }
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


def test_agent_returns_final_answer(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")

    expected_response = AIMessage(content="This is the final answer.")

    llm_mock.invoke.return_value = expected_response

    state = {
        "messages": [HumanMessage(content="Hello")],
        "step_count": 0,
    }

    result = agent.agent_node(state)

    llm_mock.invoke.assert_called_once()

    assert result["messages"] == [expected_response]
    assert result["step_count"] == 1


# ---------------------------------------------------------------------
# Tool node tests
# ---------------------------------------------------------------------

def test_tool_execution(mocker):
    tool_node_mock = mock_runnable(mocker, "tool_node")

    expected_result = {
        "messages": [
            ToolMessage(
                content="10 days",
                tool_call_id="call_1",
            )
        ]
    }

    tool_node_mock.invoke.return_value = expected_result

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_deadline",
                        "args": {"days": 10},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }

    result = agent.tools_node(state)

    tool_node_mock.invoke.assert_called_once_with(state)

    assert result == expected_result


# ---------------------------------------------------------------------
# Routing tests
# ---------------------------------------------------------------------

def test_should_continue_with_tools():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_deadline",
                        "args": {"days": 10},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }

    result = agent.should_continue(state)

    assert result == "tools"


def test_should_continue_with_formatter():
    state = {
        "messages": [
            AIMessage(content="This is the final answer.")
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
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_not_called()

    assert len(result["messages"]) == 1
    assert result["step_count"] == agent.MAX_STEPS


def test_timeout(mocker):
    mocker.patch.object(agent, "TIMEOUT_SECONDS", 0)

    llm_mock = mock_runnable(mocker, "llm_with_tools")

    state = {
        "messages": [HumanMessage(content="Test")],
        "step_count": 0,
        # Важливо: реалізація використовує time.monotonic(),
        # а не time.time().
        "start": time.monotonic() - 1,
    }

    result = agent.agent_node_safe(state)

    llm_mock.invoke.assert_not_called()

    assert len(result["messages"]) == 1
    assert result["step_count"] == 0
    assert "timeout" in result["messages"][0].content.lower()


def test_loop_detection(mocker):
    mocker.patch.object(agent.detector, "check", return_value=True)

    llm_mock = mock_runnable(mocker, "llm_with_tools")

    llm_mock.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_deadline",
                "args": {},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )

    state = {
        "messages": [HumanMessage(content="Repeat this")],
        "step_count": 1,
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
        answer="Test answer",
        confidence=0.95,
        sources=["source_1"],
    )

    structured_mock = mock_runnable(mocker, "structured_llm")
    structured_mock.invoke.return_value = expected_response

    state = {
        "messages": [
            HumanMessage(content="Test"),
            AIMessage(content="Test answer"),
        ]
    }

    # У react_agent.py функція називається structured_output,
    # а не formatter_node.
    result = agent.structured_output(state)

    structured_mock.invoke.assert_called_once()

    assert result["final_response"] == expected_response


# ---------------------------------------------------------------------
# Full graph integration test (with mocked LLM and tools)
# ---------------------------------------------------------------------

def test_full_react_cycle(mocker):
    llm_mock = mock_runnable(mocker, "llm_with_tools")
    tool_node_mock = mock_runnable(mocker, "tool_node")
    structured_mock = mock_runnable(mocker, "structured_llm")

    # First LLM response: request tool execution.
    tool_call_response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_deadline",
                "args": {"days": 10},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )

    # Second LLM response: final answer.
    final_response = AIMessage(content="The deadline is 10 days.")

    llm_mock.invoke.side_effect = [
        tool_call_response,
        final_response,
    ]

    # Mock tool execution.
    tool_node_mock.invoke.return_value = {
        "messages": [
            ToolMessage(
                content="10 days",
                tool_call_id="call_1",
            )
        ]
    }

    # Mock structured output.
    expected_response = agent.AgentResponse(
        answer="The deadline is 10 days.",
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

    result = agent.app.invoke(initial_state)

    assert llm_mock.invoke.call_count == 2
    tool_node_mock.invoke.assert_called_once()
    structured_mock.invoke.assert_called_once()

    assert result["final_response"] == expected_response
    assert result["final_response"].answer == "The deadline is 10 days."
