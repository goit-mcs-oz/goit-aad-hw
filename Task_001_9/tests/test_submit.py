
import pytest
from pydantic import ValidationError

from tools import SubmitInput, submit_document


# ─────────────────────────────────────────────
# Input validation tests
# ─────────────────────────────────────────────

def test_valid_submit_input():
    data = SubmitInput(
        content="Contract document",
        recipient="John Smith"
    )

    assert data.content == "Contract document"
    assert data.recipient == "John Smith"


# ─────────────────────────────────────────────
# Successful submission tests
# ─────────────────────────────────────────────

def test_submit_document():
    result = submit_document.invoke({
        "content": "Contract document",
        "recipient": "John Smith"
    })

    assert result["status"] == "success"
    assert result["error"] is None

    assert result["data"]["recipient"] == "John Smith"
    assert result["data"]["document_status"] == "submitted"
    assert result["data"]["message"] == (
        "Документ для John Smith успішно поданий"
    )


@pytest.mark.parametrize(
    "content, recipient, expected_message",
    [
        (
            "Contract document",
            "John Smith",
            "Документ для John Smith успішно поданий"
        ),
        (
            "Power of attorney",
            "Alex Brown",
            "Документ для Alex Brown успішно поданий"
        ),
        (
            "Claim document",
            "Company LLC",
            "Документ для Company LLC успішно поданий"
        ),
    ]
)
def test_submit_document_multiple_cases(
    content,
    recipient,
    expected_message
):
    result = submit_document.invoke({
        "content": content,
        "recipient": recipient
    })

    assert result["status"] == "success"
    assert result["error"] is None

    assert result["data"]["message"] == expected_message
    assert result["data"]["document_status"] == "submitted"


# ─────────────────────────────────────────────
# Error handling tests
# ─────────────────────────────────────────────

def test_submit_empty_document():
    result = submit_document.invoke({
        "content": "   ",
        "recipient": "John Smith"
    })

    assert result["status"] == "error"
    assert result["data"] is None

    assert result["error"]["code"] == "EMPTY_DOCUMENT"
    assert result["error"]["message"] == (
        "Вміст документа не може бути порожнім"
    )


def test_submit_empty_recipient():
    result = submit_document.invoke({
        "content": "Contract document",
        "recipient": "   "
    })

    assert result["status"] == "error"
    assert result["data"] is None

    assert result["error"]["code"] == "EMPTY_RECIPIENT"
    assert result["error"]["message"] == (
        "Отримувач документа не може бути порожнім"
    )


# ─────────────────────────────────────────────
# Response structure tests
# ─────────────────────────────────────────────

def test_submit_document_response_structure():
    result = submit_document.invoke({
        "content": "Contract document",
        "recipient": "John Smith"
    })

    assert set(result.keys()) == {
        "status",
        "data",
        "error"
    }

    assert set(result["data"].keys()) == {
        "recipient",
        "document_status",
        "message"
    }