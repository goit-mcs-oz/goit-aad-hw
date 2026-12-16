
import pytest
from pydantic import ValidationError

from tools import PenaltyInput, penalty_calculator

@pytest.mark.parametrize(
    "violation_type",
    [
        "late_payment",
        "contract_breach",
        "non_delivery",
    ]
)
def test_valid_violation_type(violation_type):
    data = PenaltyInput(
        violation_type=violation_type,
        amount=1000
    )

    assert data.violation_type == violation_type


@pytest.mark.parametrize(
    "violation_type",
    [
        "invalid",
        "late",
        "delivery",
        "",
        "   ",
    ]
)
def test_invalid_violation_type(violation_type):
    with pytest.raises(ValidationError):
        PenaltyInput(
            violation_type=violation_type,
            amount=1000
        )


def test_violation_type_normalization():
    data = PenaltyInput(
        violation_type=" LATE_PAYMENT ",
        amount=1000
    )

    assert data.violation_type == "late_payment"


def test_valid_amount():
    data = PenaltyInput(
        violation_type="late_payment",
        amount=1000
    )

    assert data.amount == 1000


def test_zero_amount():
    data = PenaltyInput(
        violation_type="late_payment",
        amount=0
    )

    assert data.amount == 0


@pytest.mark.parametrize(
    "amount",
    [
        -1,
        -100,
        -0.01,
    ]
)
def test_negative_amount(amount):
    with pytest.raises(ValidationError):
        PenaltyInput(
            violation_type="late_payment",
            amount=amount
        )


# ─────────────────────────────────────────────
# Penalty calculator tests
# ─────────────────────────────────────────────

@pytest.mark.parametrize(
    "violation_type, amount, expected_rate, expected_penalty",
    [
        # 5% — late payment
        ("late_payment", 1000, 0.05, 50.0),
        ("late_payment", 2000, 0.05, 100.0),

        # 10% — contract breach
        ("contract_breach", 1000, 0.10, 100.0),
        ("contract_breach", 5000, 0.10, 500.0),

        # 15% — non delivery
        ("non_delivery", 1000, 0.15, 150.0),
        ("non_delivery", 2000, 0.15, 300.0),

        # Edge cases
        ("late_payment", 0, 0.05, 0.0),
        ("contract_breach", 0, 0.10, 0.0),
        ("non_delivery", 0, 0.15, 0.0),

        # Decimal values
        ("late_payment", 100.50, 0.05, 5.03),
    ]
)
def test_penalty_calculator(
    violation_type,
    amount,
    expected_rate,
    expected_penalty
):
    result = penalty_calculator.invoke({
        "violation_type": violation_type,
        "amount": amount
    })

    assert result["status"] == "success"
    assert result["error"] is None

    assert result["data"]["violation_type"] == violation_type
    assert result["data"]["original_amount"] == amount
    assert result["data"]["penalty_rate"] == expected_rate
    assert result["data"]["penalty_amount"] == expected_penalty


def test_penalty_calculator_response_structure():
    result = penalty_calculator.invoke({
        "violation_type": "late_payment",
        "amount": 1000
    })

    assert set(result.keys()) == {
        "status",
        "data",
        "error"
    }

    assert set(result["data"].keys()) == {
        "violation_type",
        "original_amount",
        "penalty_rate",
        "penalty_amount"
    }


def test_penalty_calculator_rounding():
    result = penalty_calculator.invoke({
        "violation_type": "late_payment",
        "amount": 101
    })

    assert result["status"] == "success"
    assert result["data"]["penalty_amount"] == 5.05
