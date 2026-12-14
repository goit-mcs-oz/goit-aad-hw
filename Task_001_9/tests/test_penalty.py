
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


@pytest.mark.parametrize(
    "violation_type, amount, expected",
    [
        # 5% — late payment
        ("late_payment", 1000, 50.0),
        ("late_payment", 2000, 100.0),

        # 10% — contract breach
        ("contract_breach", 1000, 100.0),
        ("contract_breach", 5000, 500.0),

        # 15% — non delivery
        ("non_delivery", 1000, 150.0),
        ("non_delivery", 2000, 300.0),

        # Edge cases
        ("late_payment", 0, 0),
        ("contract_breach", 0, 0),
        ("non_delivery", 0, 0),

        # Decimal values
        ("late_payment", 100.50, 5.03),
    ]
)
def test_penalty_calculator(
    violation_type,
    amount,
    expected
):
    result = penalty_calculator.invoke({
        "violation_type": violation_type,
        "amount": amount
    })

    assert result == expected
