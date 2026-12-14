import pytest
from pydantic import ValidationError

from tools import DeadlineInput, calculate_deadline

def test_valid_deadline_input():
    data = DeadlineInput(
        start_date="05.12.2025",
        business_days=5
    )

    assert data.start_date == "05.12.2025"
    assert data.business_days == 5


@pytest.mark.parametrize(
    "start_date, business_days, expected",
    [
        # П'ятниця + 1 робочий день = понеділок
        ("05.12.2025", 1, "08.12.2025"),

        # П'ятниця + 3 робочі дні = середа
        ("05.12.2025", 3, "10.12.2025"),

        # Понеділок + 5 робочих днів = наступний понеділок
        ("08.12.2025", 5, "15.12.2025"),

        # Субота + 1 робочий день = понеділок
        ("06.12.2025", 1, "08.12.2025"),

        # Нуль робочих днів = початкова дата
        ("05.12.2025", 0, "05.12.2025"),
    ]
)

def test_calculate_deadline(
    start_date,
    business_days,
    expected
):
    result = calculate_deadline.invoke({
        "start_date": start_date,
        "business_days": business_days
    })

    assert result == expected