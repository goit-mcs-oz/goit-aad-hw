
import pytest
from pydantic import ValidationError

from tools import SubmitInput, submit_document

def test_valid_submit_input():
    data = SubmitInput(
        content="Contract document",
        recipient="John Smith"
    )

    assert data.content == "Contract document"
    assert data.recipient == "John Smith"


def test_submit_document():
    result = submit_document.invoke({
        "content": "Contract document",
        "recipient": "John Smith"
    })

    assert result == "Документ від John Smith поданий"


@pytest.mark.parametrize(
    "content, recipient, expected",
    [
        (
            "Contract document",
            "John Smith",
            "Документ від John Smith поданий"
        ),
        (
            "Power of attorney",
            "Alex Brown",
            "Документ від Alex Brown поданий"
        ),
        (
            "Claim document",
            "Company LLC",
            "Документ від Company LLC поданий"
        ),
    ]
)
def test_submit_document_multiple_cases(
    content,
    recipient,
    expected
):
    result = submit_document.invoke({
        "content": content,
        "recipient": recipient
    })

    assert result == expected
