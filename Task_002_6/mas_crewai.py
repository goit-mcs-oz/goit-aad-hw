# sales_analytics_crewai.py

import os
import sys
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
REPORTS_DIR = BASE_DIR / "reports"
API_KEY = os.getenv("OPENROUTER_API_KEY")
print(REPORTS_DIR)
if not API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY не знайдено. "
        "Додай його до файлу .env"
    )

if not MCP_SERVER_PATH.exists():
    raise FileNotFoundError(
        f"MCP server не знайдено: {MCP_SERVER_PATH}"
    )

REPORTS_DIR.mkdir(exist_ok=True)

CREWAI_MODEL = os.getenv(
    "CREWAI_MODEL",
    "deepseek/deepseek-v4.1-flash-1214",
)

SUPERVISOR_MODEL = os.getenv(
    "SUPERVISOR_MODEL",
     "deepseek/deepseek-v4.1-flash-1214",
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


# ============================================================
# 2. LLM CONFIGURATION
# ============================================================

# LLM для спеціалізованих CrewAI-агентів
agent_llm = LLM(
    model=CREWAI_MODEL,
    base_url=OPENROUTER_BASE_URL,
    api_key=API_KEY,
    temperature=0.1,
)

# Окремий LLM для Supervisor.
# Він не є CrewAI-агентом і не виконує MCP tools.
supervisor_client = OpenAI(
    api_key=API_KEY,
    base_url=OPENROUTER_BASE_URL,
)


# ============================================================
# 3. SHARED WORKFLOW STATE
# ============================================================

class AnalysisState:
    """
    Спільний стан мультиагентного workflow.

    Зберігає результати кожного етапу.
    """

    def __init__(self):
        self.user_request = ""
        self.period = ""
        self.region = "All"

        self.sales_data = None
        self.kpis = None
        self.anomalies = None
        self.report = None
        self.export_result = None

        self.completed_agents = []
        self.agent_outputs = {}

        self.approved = False
        self.status = "running"

    def mark_completed(self, agent_name: str, output: Any):
        self.completed_agents.append(agent_name)
        self.agent_outputs[agent_name] = str(output)

        if agent_name == "data_loader":
            self.sales_data = str(output)

        elif agent_name == "sales_analyst":
            self.kpis = str(output)

        elif agent_name == "anomaly_detector":
            self.anomalies = str(output)

        elif agent_name == "report_reviewer":
            self.report = str(output)

        elif agent_name == "report_exporter":
            self.export_result = str(output)

    def to_dict(self):
        return {
            "user_request": self.user_request,
            "period": self.period,
            "region": self.region,
            "sales_data_loaded": self.sales_data is not None,
            "kpis_calculated": self.kpis is not None,
            "anomalies_detected": self.anomalies is not None,
            "report_reviewed": self.report is not None,
            "completed_agents": self.completed_agents,
            "approved": self.approved,
            "status": self.status,
        }


# ============================================================
# 4. MCP SERVER CONNECTION
# ============================================================

def connect_mcp_server():
    """
    Підключення до існуючого mcp_server.py через STDIO.
    """

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
        env={
            **os.environ,
        },
    )

    # Передаємо server_params позиційно,
    # оскільки конструктор очікує serverparams.
    return MCPServerAdapter(
        server_params,
        connect_timeout=60,
    )


def get_mcp_tool(tools, *possible_names):
    """
    Знаходить MCP tool за одним із можливих імен.

    Це дозволяє побачити реальні імена інструментів,
    які повертає адаптер, і не створювати власні дублікати.
    """

    normalized_names = {
        name.lower().replace("-", "_")
        for name in possible_names
    }

    for tool in tools:
        tool_name = tool.name.lower().replace("-", "_")

        if tool_name in normalized_names:
            return tool

    available = [tool.name for tool in tools]

    raise RuntimeError(
        f"Не знайдено MCP tool: {possible_names}. "
        f"Доступні інструменти: {available}"
    )


# ============================================================
# 5. LLM SUPERVISOR
# ============================================================

class LLMSupervisor:
    """
    Окремий LLM Supervisor.

    Його відповідальність:
    - аналізувати стан workflow;
    - обирати наступного агента;
    - не запускати вже виконані етапи;
    - не дозволяти експортувати звіт до HITL.
    """

    AGENT_ORDER = [
        "data_loader",
        "sales_analyst",
        "anomaly_detector",
        "report_reviewer",
    ]

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def choose_next_agent(self, state: AnalysisState) -> str:
        available_agents = [
            agent
            for agent in self.AGENT_ORDER
            if agent not in state.completed_agents
        ]

        if not available_agents:
            return "FINISH"

        system_prompt = """
Ти — LLM Supervisor системи аналізу продажів.

Ти керуєш послідовністю роботи спеціалізованих агентів.

Доступні агенти:

1. data_loader
   Завантажує дані продажів через MCP.

2. sales_analyst
   Обчислює KPI через MCP.

3. anomaly_detector
   Виявляє аномалії через MCP.

4. report_reviewer
   Перевіряє повноту та логічну коректність звіту.

Правила:

- Спочатку потрібно завантажити дані.
- KPI можна обчислювати тільки після завантаження даних.
- Аномалії можна шукати тільки після обчислення KPI.
- Перевірка звіту виконується після аналізу аномалій.
- Не запускай агента, який уже завершив роботу.
- Обирай лише агентів зі списку available_agents.
- Якщо всі етапи завершені, поверни FINISH.
- Не запускай експорт. Експорт контролюється окремим HITL-кроком.

Відповідай тільки JSON:

{
    "next_agent": "agent_name",
    "reason": "коротке пояснення"
}
"""

        user_prompt = {
            "user_request": state.user_request,
            "period": state.period,
            "region": state.region,
            "workflow_state": state.to_dict(),
            "available_agents": available_agents,
        }

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        user_prompt,
                        ensure_ascii=False,
                    ),
                },
            ],
        )

        content = response.choices[0].message.content or ""

        try:
            result = json.loads(content)

        except json.JSONDecodeError:
            # Якщо модель повернула JSON разом із Markdown.
            match = re.search(
                r"\{.*\}",
                content,
                re.DOTALL,
            )

            if not match:
                raise ValueError(
                    f"Supervisor повернув некоректну відповідь: {content}"
                )

            result = json.loads(match.group(0))

        next_agent = result.get("next_agent")

        # Перевірка рішення Supervisor на стороні Python.
        # LLM не може порушити порядок обов'язкових етапів.
        if next_agent not in available_agents:
            next_agent = available_agents[0]

        return next_agent


# ============================================================
# 6. CREWAI AGENTS
# ============================================================

def create_agents(mcp_tools):
    """
    Створює спеціалізованих агентів.

    MCP tools передаються агентам безпосередньо
    з окремого MCP-сервера.
    """

    load_sales_data_tool = get_mcp_tool(
        mcp_tools,
        "load_sales_data",
        "data_loader",
    )

    calculate_kpis_tool = get_mcp_tool(
        mcp_tools,
        "calculate_kpis",
        "sales_analyst",
    )

    detect_anomalies_tool = get_mcp_tool(
        mcp_tools,
        "detect_sales_anomalies",
        "anomaly_detector",
    )

    export_dashboard_tool = get_mcp_tool(
        mcp_tools,
        "export_dashboard",
    )

    data_loader = Agent(
        role="Sales Data Loader",
        goal=(
            "Завантажити дані продажів за заданий період "
            "та регіон через MCP-сервер."
        ),
        backstory=(
            "Ти спеціаліст із завантаження та перевірки "
            "структурованих даних продажів."
        ),
        tools=[load_sales_data_tool],
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
    )

    sales_analyst = Agent(
        role="Sales Analyst",
        goal=(
            "Обчислити KPI продажів за допомогою "
            "інструментів MCP."
        ),
        backstory=(
            "Ти досвідчений аналітик продажів. "
            "Твоя задача — розрахувати revenue, orders "
            "та average check."
        ),
        tools=[calculate_kpis_tool],
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
    )

    anomaly_detector = Agent(
        role="Sales Anomaly Detector",
        goal=(
            "Виявити аномальні показники продажів "
            "за допомогою MCP."
        ),
        backstory=(
            "Ти спеціаліст із пошуку відхилень "
            "у бізнес-метриках."
        ),
        tools=[detect_anomalies_tool],
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
    )

    report_reviewer = Agent(
        role="Report Reviewer",
        goal=(
            "Перевірити повноту, узгодженість "
            "та коректність аналітичного звіту."
        ),
        backstory=(
            "Ти старший бізнес-аналітик, який перевіряє "
            "результати інших агентів перед передачею звіту людині."
        ),
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
    )

    report_exporter = Agent(
        role="Dashboard Exporter",
        goal=(
            "Експортувати перевірений звіт через MCP "
            "після отримання підтвердження людини."
        ),
        backstory=(
            "Ти відповідаєш за фінальне збереження "
            "аналітичного звіту."
        ),
        tools=[export_dashboard_tool],
        llm=agent_llm,
        verbose=True,
        allow_delegation=False,
    )

    return {
        "data_loader": data_loader,
        "sales_analyst": sales_analyst,
        "anomaly_detector": anomaly_detector,
        "report_reviewer": report_reviewer,
        "report_exporter": report_exporter,
    }


# ============================================================
# 7. TASK EXECUTION
# ============================================================

def execute_agent(
    agent_name: str,
    agents: dict,
    state: AnalysisState,
):
    """
    Створює та запускає CrewAI Crew для одного агента.

    Supervisor керує запуском агентів зовні.
    """

    period = state.period
    region = state.region

    previous_results = json.dumps(
        state.agent_outputs,
        ensure_ascii=False,
        indent=2,
    )

    if agent_name == "data_loader":

        description = f"""
Завантаж дані продажів через MCP tool load_sales_data.

Параметри:
- period: {period}
- region: {region}

Використай саме MCP tool.
Не вигадуй дані.

Поверни:
1. Результат виклику MCP.
2. Кількість завантажених записів, якщо вона доступна.
3. Період і регіон.
4. Чи успішно виконано завантаження.
"""

        expected_output = (
            "Результат MCP-завантаження даних продажів "
            "та короткий опис отриманих даних."
        )

    elif agent_name == "sales_analyst":

        description = f"""
Обчисли KPI продажів через MCP tool calculate_kpis.

Період: {period}

Виконай розрахунки для трьох метрик:
- revenue
- orders
- avg_check

Для кожної метрики використовуй групування за регіонами
(group_by='region') та загальне значення
(group_by='all'), якщо це підтримується схемою MCP tool.

Результати попереднього етапу:
{previous_results}

Не вигадуй значення.
Поверни фактичні результати MCP та короткі висновки.
"""

        expected_output = (
            "Результати обчислення KPI через MCP "
            "для revenue, orders та avg_check."
        )

    elif agent_name == "anomaly_detector":

        description = f"""
Виконай пошук аномалій через MCP tool
detect_sales_anomalies.

Період: {period}

Перевір усі метрики:
- revenue
- orders
- avg_check

Контекст попередніх етапів:
{previous_results}

Не вигадуй аномалії.
Використовуй тільки результати MCP.
Поясни кожне знайдене відхилення.
"""

        expected_output = (
            "Результати MCP-перевірки аномалій "
            "для трьох метрик."
        )

    elif agent_name == "report_reviewer":

        description = f"""
Перевір повноту та логічну узгодженість звіту.

Період: {period}
Регіон: {region}

Результати всіх попередніх агентів:
{previous_results}

Перевір:
1. Чи завантажені дані продажів.
2. Чи є KPI для revenue, orders та avg_check.
3. Чи виконано пошук аномалій для всіх трьох метрик.
4. Чи не суперечать висновки отриманим результатам.
5. Чи достатньо інформації для фінального звіту.

Не вигадуй відсутні результати.

Поверни структурований звіт із розділами:
- period
- region
- data_summary
- kpis
- anomalies
- conclusions
- validation_status

У validation_status вкажи PASS або FAIL.
"""

        expected_output = (
            "Перевірений звіт із висновками та статусом "
            "PASS або FAIL."
        )

    else:
        raise ValueError(
            f"Невідомий агент: {agent_name}"
        )

    task = Task(
        description=description,
        expected_output=expected_output,
        agent=agents[agent_name],
    )

    crew = Crew(
        agents=[agents[agent_name]],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()

    state.mark_completed(
        agent_name,
        result,
    )

    return result


# ============================================================
# 8. WORKFLOW EXECUTION
# ============================================================

def run_workflow(
    supervisor: LLMSupervisor,
    agents: dict,
    state: AnalysisState,
):
    """
    Основний цикл.

    Supervisor самостійно визначає наступного агента.
    """

    print("\n" + "=" * 60)
    print("START SALES ANALYTICS WORKFLOW")
    print("=" * 60)

    while True:

        next_agent = supervisor.choose_next_agent(state)

        if next_agent == "FINISH":
            break

        print("\n" + "=" * 60)
        print(f"SUPERVISOR -> {next_agent}")
        print("=" * 60)

        try:
            result = execute_agent(
                agent_name=next_agent,
                agents=agents,
                state=state,
            )

            print(f"\n[{next_agent}] completed")
            print(result)

        except Exception as exc:
            state.status = "failed"

            print(
                f"\nПомилка під час виконання {next_agent}: {exc}"
            )

            raise

    state.status = "reviewed"

    print("\n" + "=" * 60)
    print("WORKFLOW COMPLETED")
    print("=" * 60)


# ============================================================
# 9. HUMAN-IN-THE-LOOP
# ============================================================

def human_approval(state: AnalysisState) -> bool:
    """
    Людина перевіряє звіт і підтверджує експорт.

    Експорт не запускається автоматично.
    """

    print("\n" + "=" * 60)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 60)

    print("\nЗвіт:")
    print(state.report)

    if not state.report:
        print("Звіт відсутній. Експорт заборонено.")
        return False

    if "PASS" not in state.report.upper():
        print(
            "Увага: звіт не містить підтвердженого "
            "статусу PASS."
        )

        answer = input(
            "Все одно продовжити? Введіть YES: "
        ).strip().upper()

        if answer != "YES":
            return False

    answer = input(
        "\nПідтвердити експорт звіту? Введіть YES: "
    ).strip().upper()

    if answer == "YES":
        state.approved = True
        return True

    return False


# ============================================================
# 10. EXPORT
# ============================================================

def export_report(
    agents: dict,
    state: AnalysisState,
):
    """
    Запускає окремого CrewAI-агента експорту.

    Ця функція викликається лише після HITL approval.
    """

    if not state.approved:
        raise PermissionError(
            "Експорт заборонено: немає підтвердження людини."
        )

    task = Task(
        description=f"""
Експортуй аналітичний звіт через MCP tool export_dashboard.

Параметри:
- report_name: sales_dashboard_{state.period}
- format: json

Період аналізу: {state.period}

Перед експортом переконайся, що отримав дозвіл
від користувача.

Дозвіл уже підтверджений Python workflow.
Використай MCP tool export_dashboard.

Поверни фактичний результат MCP.
Не стверджуй, що файл збережено, якщо MCP повернув помилку.
""",
        expected_output=(
            "Фактичний результат експорту через MCP "
            "із назвою файлу та статусом операції."
        ),
        agent=agents["report_exporter"],
    )

    crew = Crew(
        agents=[agents["report_exporter"]],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()

    state.mark_completed(
        "report_exporter",
        result,
    )

    state.status = "exported"

    return result


# ============================================================
# 11. USER INPUT
# ============================================================

def get_user_request():
    print("\nSALES ANALYTICS SYSTEM")
    print("-" * 40)

    period = input(
        "Період (2026-Q1 або 2026-Q2): "
    ).strip()

    region = input(
        "Регіон (West, Central, East, North, South або All): "
    ).strip()

    if not period:
        period = "2026-Q1"

    if not region:
        region = "All"

    return period, region


# ============================================================
# 12. MAIN
# ============================================================

def main():

    period, region = get_user_request()

    state = AnalysisState()

    state.period = period
    state.region = region

    state.user_request = (
        f"Проаналізувати продажі за період {period}, "
        f"регіон {region}. Обчислити KPI, "
        f"знайти аномалії та підготувати звіт."
    )

    supervisor = LLMSupervisor(
        client=supervisor_client,
        model=SUPERVISOR_MODEL,
    )

    # MCPServerAdapter керує життєвим циклом
    # окремого процесу mcp_server.py.
    try:
        with connect_mcp_server() as mcp_tools:

            print("\nДоступні MCP tools:")

            for tool in mcp_tools:
                print(f"- {tool.name}")

            agents = create_agents(mcp_tools)

            # Етапи 1-4: Supervisor керує агентами.
            run_workflow(
                supervisor=supervisor,
                agents=agents,
                state=state,
            )

            # HITL: очікуємо явного підтвердження.
            approved = human_approval(state)

            if not approved:
                state.status = "rejected"

                print("\nЕкспорт скасовано користувачем.")
                return

            # Етап 5: експорт після підтвердження.
            result = export_report(
                agents=agents,
                state=state,
            )

            print("\nРезультат експорту:")
            print(result)

    except Exception as exc:
        state.status = "failed"

        print(f"\nWorkflow завершився з помилкою: {exc}")
        raise

    finally:
        print("\nФінальний стан:")
        print(
            json.dumps(
                state.to_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()