from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from logger import TrajectoryLogger
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import date
from typing import Any, Literal

# ── Pydantic-схема для параметрів tool ───────────────────────────
class DeadlineInput(BaseModel):
    """Параметри для розрахунку кінцеву дату строку в робочих днях."""

    start_date: str = Field(description='Початкова дата у форматі DD.MM.YYYY')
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
    def business_days_not_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError('Початкова дата не може бути відʼємною')
        return v

class DocumentInput(BaseModel):
    """Параметри для генерації документу"""

    template_type: Literal[
        "contract",
        "power_of_attorney",
        "claim"
    ] = Field(description="Тип документа: contract, power_of_attorney або claim")
    document_date: str = Field(description='Дата у форматі DD.MM.YYYY')
 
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

        try:
            datetime.strptime(value, "%d.%m.%Y")
        except ValueError:
            raise ValueError(
                "Некоректна дата. Очікується формат DD.MM.YYYY"
            )

        return v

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
) -> dict:
    """
    Розраховує кінцеву дату строку в робочих днях.

    Робочими вважаються понеділок-п'ятниця.
    """

    try:
        start = datetime.strptime(
            start_date, "%d.%m.%Y"
        ).date()

        current_date = start
        days_counted = 0

        while days_counted < business_days:
            current_date += timedelta(days=1)

            if current_date.weekday() < 5:
                days_counted += 1

        return {
            "status": "success",
            "data": {
                "deadline": current_date.strftime("%d.%m.%Y"),
                "start_date": start_date,
                "business_days": business_days
            }
        }

    except ValueError as e:
        return {
            "status": "error",
            "error": {
                "code": "INVALID_DATE",
                "message": str(e)
            }
        }

    except Exception:
        return {
            "status": "error",
            "error": {
                "code": "CALCULATION_ERROR",
                "message": "Не вдалося розрахувати кінцеву дату"
            }
        }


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

    try:
        template = templates.get(template_type)

        if template is None:
            return {
                "status": "error",
                "data": None,
                "error": {
                    "code": "UNSUPPORTED_TEMPLATE",
                    "message": f"Непідтримуваний тип документа: {template_type}"
                }
            }

        document = template.format(
            current_date=document_date
        ).strip()

        return {
            "status": "success",
            "data": {
                "template_type": template_type,
                "document": document,
                "document_status": "draft"
            },
            "error": None
        }

    except Exception:
        return {
            "status": "error",
            "data": None,
            "error": {
                "code": "DOCUMENT_GENERATION_ERROR",
                "message": "Не вдалося згенерувати шаблон документа"
            }
        }

@tool(args_schema=DocumentInput)
def generate_document(
    template_type: Literal[
        "contract",
        "power_of_attorney",
        "claim"
    ],
    document_date: str,
) -> dict:
    """
    Генерує шаблон юридичного документа.

    Підтримувані типи:
    - contract — договір;
    - power_of_attorney — довіреність;
    - claim — позовна заява.

    Документ створюється як чернетка.
    """

    try:
        return generate_document_template(
            template_type=template_type,
            document_date=document_date
        )

    except Exception:
        return {
            "status": "error",
            "data": None,
            "error": {
                "code": "TOOL_EXECUTION_ERROR",
                "message": "Помилка під час виконання інструмента"
            }
        }

@tool(args_schema=PenaltyInput)
def penalty_calculator(
    violation_type: Literal[
        "late_payment",
        "contract_breach",
        "non_delivery"
    ],
    amount: float
) -> dict:
    """
    Розраховує штраф залежно від типу порушення договору.

    Типи порушень:
    - late_payment — прострочення платежу (5%);
    - contract_breach — порушення договору (10%);
    - non_delivery — непоставка товару (15%).
    """

    try:
        penalty_rates = {
            "late_payment": Decimal("0.05"),
            "contract_breach": Decimal("0.10"),
            "non_delivery": Decimal("0.15")
        }

        penalty_rate = penalty_rates.get(violation_type)

        penalty_amount = (
            Decimal(str(amount)) * penalty_rate
        ).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        return {
            "status": "success",
            "data": {
                "violation_type": violation_type,
                "original_amount": amount,
                "penalty_rate": float(penalty_rate),
                "penalty_amount": float(penalty_amount)
            },
            "error": None
        }

    except Exception:
        return {
            "status": "error",
            "data": None,
            "error": {
                "code": "PENALTY_CALCULATION_ERROR",
                "message": "Не вдалося розрахувати штраф"
            }
        }

@tool(args_schema=DocumentInput)
def submit_document(
    content: str,
    recipient: str
) -> dict:
    """
    Подання документа отримувачу.

    Ризикова операція, потребує підтвердження людини (HITL).
    """

    try:
        if not content.strip():
            return {
                "status": "error",
                "data": None,
                "error": {
                    "code": "EMPTY_DOCUMENT",
                    "message": "Вміст документа не може бути порожнім"
                }
            }

        if not recipient.strip():
            return {
                "status": "error",
                "data": None,
                "error": {
                    "code": "EMPTY_RECIPIENT",
                    "message": "Отримувач документа не може бути порожнім"
                }
            }

        # Тут має виконуватися фактичне подання документа
        # Наприклад: API-запит до державного сервісу.

        return {
            "status": "success",
            "data": {
                "recipient": recipient,
                "document_status": "submitted",
                "message": f"Документ для {recipient} успішно поданий"
            },
            "error": None
        }

    except Exception:
        return {
            "status": "error",
            "data": None,
            "error": {
                "code": "DOCUMENT_SUBMISSION_ERROR",
                "message": "Не вдалося подати документ"
            }
        }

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