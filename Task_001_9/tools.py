from datetime import date, datetime, timedelta

from logger import TrajectoryLogger
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import date
from typing import Any, Literal

# ── Pydantic-схема для параметрів tool ───────────────────────────
class DeadlineInput(BaseModel):
    """Параметри для розрахунку кінцеву дату строку в робочих днях."""

    start_date: str = Field(description='Початкова дата у форматі DD-MM-YYYY')
    business_days: int = Field(
        description="Кількість робочих днів"
    )
 
    @field_validator('start_date')
    @classmethod
    def start_date_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Початкова дата не може бути пустою')
        return v.strip()

    @field_validator('business_days')
    @classmethod
    def business_days_not_negative(cls, v: int) -> str:
        if v < 0:
            raise ValueError('Початкова дата не може бути відʼємною')
        return v

class DocumentInput(BaseModel):
    """Параметри для генерації документу"""

    template_type: str = Field(description='Тип документу')
    document_date: str = Field(description='Дата у форматі DD-MM-YYYY')
 
    @field_validator('template_type')
    @classmethod
    def validate_template_type(cls, value):
        if not isinstance(value, str):
            raise ValueError("Тип документу повинен бути рядком")

        value = value.strip().lower()

        allowed_types = {
            "contract",
            "power_of_attorney",
            "claim"
        }

        if value not in allowed_types:
            raise ValueError(
                f"Невідомий тип документа: {value}. "
                f"Доступні типи: {', '.join(allowed_types)}"
            )

        return value

    @field_validator('document_date')
    @classmethod
    def document_date_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Дата не може бути пустою')
        return v.strip()

class PenaltyInput(BaseModel):
    """Параметри для розрахунку """

    violation_type: str = Field(description='Тип інцинденту: late_payment, contract_breach, non_delivery')
    amount: float = Field(description='Штрафу/пеня в залежності від типу інцинденту')
 
    @field_validator('violation_type')
    @classmethod
    def validate_violation_type(cls, value):
        if not isinstance(value, str):
            raise ValueError("Тип інцинденту повинен бути рядком")

        value = value.strip().lower()

        allowed_types = {
            "late_payment",
            "contract_breach",
            "non_delivery"
        }

        if value not in allowed_types:
            raise ValueError(
                f"Невідомий тип інцинденту: {value}. "
                f"Доступні типи інцинденту: {', '.join(allowed_types)}"
            )

        return value

    @field_validator('amount')
    @classmethod
    def amount_not_empty(cls, v: int) -> str:
        if v < 0:
            raise ValueError("Amount не може бути від'ємним")
        return v

class SubmitInput(BaseModel):
    content: str = Field(description="Вміст документа")
    recipient: str = Field(description="Отримувач документа")

# ── Tool з Pydantic-схемою ───────────────────────────────────────
@tool(args_schema=DeadlineInput)
def calculate_deadline(
    start_date: str,
    business_days: int
) -> str:
    """
    Розраховує кінцеву дату строку в робочих днях.

    Args:
        start_date: Початкова дата у форматі DD-MM-YYYY.
        business_days: Кількість робочих днів.

    Returns:
        Кінцева дата у форматі DD-MM-YYYY.
    """

    start = datetime.strptime(start_date, "%d.%m.%Y").date()

    current_date = start
    days_counted = 0

    while days_counted < business_days:
        current_date += timedelta(days=1)

        is_weekend = current_date.weekday() >= 5

        if not is_weekend:
            days_counted += 1

    return current_date.strftime("%d.%m.%Y")


def generate_document_template(
    template_type: str,
    document_date: str
) -> dict:

    templates = {
        "contract": """
ДОГОВІР

м. _______________
{current_date}

1. СТОРОНИ ДОГОВОРУ

_________________, надалі — Сторона 1,
та _________________, надалі — Сторона 2.

2. ПРЕДМЕТ ДОГОВОРУ

_________________

3. ПІДПИСИ СТОРІН

Сторона 1: _______________
Сторона 2: _______________
""",

        "power_of_attorney": """
ДОВІРЕНІСТЬ

м. _______________
{current_date}

Я, _________________, уповноважую
_________________.

Повноваження представника:

_________________

Підпис довірителя: _______________
""",

        "claim": """
ПОЗОВНА ЗАЯВА

До: _________________

Позивач: _________________
Відповідач: _________________

ПРЕДМЕТ ПОЗОВУ

_________________

ОБСТАВИНИ СПРАВИ

_________________

ПОЗОВНІ ВИМОГИ

_________________

Дата: {current_date}

Підпис: _______________
"""
    }

    document = templates[template_type].format(
        current_date=document_date
    )

    return {
        "success": True,
        "template_type": template_type,
        "document": document,
        "status": "draft"
    }

@tool(args_schema=DocumentInput)
def generate_document(
    template_type: Literal["contract", "power_of_attorney", "claim"],
    document_date: str,
) -> dict:
    """
    Генерує шаблон юридичного документа.

    Підтримувані типи template_type:
    contract, power_of_attorney, claim.

    Документ створюється як шаблон
    """

    return generate_document_template(
    template_type=template_type,
    document_date=document_date
)

@tool(args_schema=PenaltyInput)
def penalty_calculator(
    violation_type:  Literal["late_payment", "contract_breach", "non_delivery"],
    amount: float
) -> int:
    """
    Розрахунок штрафу/пені в залежності від типу порушення: late_payment, contract_breach, non_delivery
    """

    penalty_rates = {
        "late_payment": 0.05,      # 5%
        "contract_breach": 0.10,   # 10%
        "non_delivery": 0.15       # 15%
    }

    penalty_rate = penalty_rates[violation_type]
    penalty_amount = round(amount * penalty_rate, 2)

    return penalty_amount

@tool(args_schema=SubmitInput)
def submit_document(content: str, recipient: str) -> str:
    """
    Подання документа.
    Ризикова операція, потребує HITL (Human-in-the-Loop).
    """
    return f'Документ від {recipient} поданий'

if __name__ == "__main__":
    # ── Unit test ────────────────────────────────────────────────────
    # Валідація Pydantic працює:
    try:
        DeadlineInput(start_date='', business_days=-1)  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        DocumentInput(template_type ='doc', document_date = '')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        PenaltyInput(violation_type ='type', amount = -2)  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')


    # Tool працює:
    result = calculate_deadline.invoke({'start_date': '29.11.2026', 'business_days': 10})
    print(f'Deadline: {result}')

    result = generate_document.invoke({'template_type': 'contract', 'document_date': "20.12.2026"})
    print(f'Document: {result}')

    result = penalty_calculator.invoke({'violation_type': 'late_payment', 'amount': 100})
    print(f'Penalty: {result}')