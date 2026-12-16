import pytest
from unittest.mock import patch
from pydantic import ValidationError

from tools import DocumentInput, generate_document


@pytest.mark.parametrize(
    "template_type",
    [
        "contract",
        "power_of_attorney",
        "claim",
    ]
)
def test_valid_template_type(template_type):
    data = DocumentInput(
        template_type=template_type,
        document_date="14.12.2026"
    )

    assert data.template_type == template_type


@pytest.mark.parametrize(
    "template_type",
    [
        "invalid",
        "invoice",
        "",
        "   ",
    ]
)
def test_invalid_template_type(template_type):
    with pytest.raises(ValidationError):
        DocumentInput(
            template_type=template_type,
            document_date="14.12.2026"
        )


def test_empty_document_date():
    with pytest.raises(ValidationError):
        DocumentInput(
            template_type="contract",
            document_date=""
        )


def test_valid_document_date():
    data = DocumentInput(
        template_type="contract",
        document_date="14.12.2026"
    )

    assert data.document_date == "14.12.2026"


@patch("tools.generate_document_template")
def test_generate_document(mock_generate):
    expected_result = {
        "status": "success",
        "data": {
            "template_type": "contract",
            "document": "Contract template",
            "document_status": "draft"
        },
        "error": None
    }

    mock_generate.return_value = expected_result

    result = generate_document.invoke({
        "template_type": "contract",
        "document_date": "14.12.2026"
    })

    assert result == expected_result

    mock_generate.assert_called_once_with(
        template_type="contract",
        document_date="14.12.2026"
    )


@pytest.mark.parametrize(
    "template_type",
    [
        "contract",
        "power_of_attorney",
        "claim",
    ]
)
@patch("tools.generate_document_template")
def test_generate_document_all_types(
    mock_generate,
    template_type
):
    expected_result = {
        "status": "success",
        "data": {
            "template_type": template_type,
            "document": "Generated",
            "document_status": "draft"
        },
        "error": None
    }

    mock_generate.return_value = expected_result

    result = generate_document.invoke({
        "template_type": template_type,
        "document_date": "14.12.2026"
    })

    assert result == expected_result

    mock_generate.assert_called_once_with(
        template_type=template_type,
        document_date="14.12.2026"
    )