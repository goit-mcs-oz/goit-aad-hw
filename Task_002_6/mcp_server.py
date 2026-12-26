
import json
from pathlib import Path
from statistics import mean

from mcp.server.fastmcp import FastMCP


# ============================================================
# MCP-СЕРВЕР
# ============================================================

mcp = FastMCP("Sales Analytics MCP Server")


# ============================================================
# КОНФІГУРАЦІЯ
# ============================================================

# Каталог для збереження сформованих звітів.
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Поріг відхилення показника від середнього значення.
# Якщо відхилення перевищує 25%, регіон вважається аномальним.
ANOMALY_THRESHOLD = 0.25


# ============================================================
# ДАНІ ПРОДАЖІВ
# ============================================================

SALES_DATA = {
    # Дані за перший квартал 2026 року.
    ("2026-Q1", "West"): {
        "revenue": 245000,
        "orders": 980,
        "avg_check": 250.0,
    },
    ("2026-Q1", "Central"): {
        "revenue": 310000,
        "orders": 1105,
        "avg_check": 280.5,
    },
    ("2026-Q1", "East"): {
        "revenue": 190000,
        "orders": 850,
        "avg_check": 223.53,
    },
    ("2026-Q1", "North"): {
        "revenue": 275000,
        "orders": 1000,
        "avg_check": 275.0,
    },
    ("2026-Q1", "South"): {
        "revenue": 170000,
        "orders": 820,
        "avg_check": 207.32,
    },

    # Дані за другий квартал 2026 року.
    ("2026-Q2", "West"): {
        "revenue": 268000,
        "orders": 1020,
        "avg_check": 262.75,
    },
    ("2026-Q2", "Central"): {
        "revenue": 335000,
        "orders": 1170,
        "avg_check": 286.32,
    },
    ("2026-Q2", "East"): {
        "revenue": 215000,
        "orders": 860,
        "avg_check": 250.0,
    },
    ("2026-Q2", "North"): {
        "revenue": 292000,
        "orders": 1040,
        "avg_check": 280.77,
    },
    ("2026-Q2", "South"): {
        "revenue": 241000,
        "orders": 940,
        "avg_check": 256.38,
    },
}


# ============================================================
# ДОПУСТИМІ ЗНАЧЕННЯ
# ============================================================

# Перелік доступних звітних періодів.
VALID_PERIODS = sorted({
    period for period, _ in SALES_DATA.keys()
})

# Перелік доступних регіонів.
VALID_REGIONS = sorted({
    region for _, region in SALES_DATA.keys()
})

# Перелік показників, які можна аналізувати.
VALID_METRICS = {
    "revenue",
    "orders",
    "avg_check",
}


# ============================================================
# ЗБЕРІГАННЯ РЕЗУЛЬТАТІВ У ПАМ'ЯТІ
# ============================================================

# KPI_RESULTS зберігає результати розрахунків KPI.
#
# Ключ:
# (період, показник, спосіб групування)
#
# Значення:
# результат розрахунку KPI.

KPI_RESULTS = {}


# ANOMALY_RESULTS зберігає результати пошуку аномалій.
#
# Ключ:
# (період, показник)
#
# Значення:
# результат аналізу аномалій.

ANOMALY_RESULTS = {}


# ============================================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ============================================================

def make_response(status: str, data=None, error=None) -> str:
    """
    Формує стандартизовану JSON-відповідь.

    Параметри:
        status: Статус виконання операції (success або error).
        data: Дані, які потрібно повернути у відповіді.
        error: Опис помилки, якщо операція завершилася невдало.

    Повертає:
        JSON-рядок із полями status, data та error.
    """

    response = {
        "status": status,
        "data": data,
        "error": error,
    }

    return json.dumps(
        response,
        ensure_ascii=False,
        indent=2,
    )


def get_period_data(period: str) -> dict:
    """
    Отримує дані про продажі всіх регіонів за вказаний період.

    Параметри:
        period: Звітний період, наприклад 2026-Q1.

    Повертає:
        Словник із даними продажів для кожного регіону.

    Викликає:
        ValueError, якщо період недоступний або дані відсутні.
    """

    if period not in VALID_PERIODS:
        raise ValueError(
            f"Невідомий період: {period}. "
            f"Доступні періоди: {VALID_PERIODS}"
        )

    result = {}

    for (data_period, region), values in SALES_DATA.items():
        if data_period == period:
            result[region] = values.copy()

    if not result:
        raise ValueError(
            f"Дані про продажі за період {period} відсутні"
        )

    return result


# ============================================================
# ІНСТРУМЕНТ 1: ЗАВАНТАЖЕННЯ ДАНИХ ПРОДАЖІВ
# ============================================================

@mcp.tool()
def load_sales_data(period: str, region: str) -> str:
    """
    Завантажує дані про продажі за вказаний звітний період
    та регіон.

    Дозволяє отримати інформацію про виручку, кількість
    замовлень і середній чек.

    Параметри:
        period:
            Звітний період.
            Доступні значення: 2026-Q1, 2026-Q2.

        region:
            Назва регіону.
            Доступні значення: West, Central, East,
            North, South.
            Значення All дозволяє отримати дані всіх регіонів.

    Повертає:
        JSON-відповідь із даними продажів:
        - status: статус виконання операції;
        - data: період, регіон, кількість регіонів
          та дані продажів;
        - error: опис помилки, якщо вона виникла.
    """

    try:
        if period not in VALID_PERIODS:
            return make_response(
                "error",
                error=f"Невідомий період: {period}",
            )

        period_data = get_period_data(period)

        # Якщо вказано All, повертаємо дані всіх регіонів.
        if region == "All":
            selected_data = period_data

        # Якщо вказано конкретний регіон, повертаємо його дані.
        elif region in VALID_REGIONS:

            if region not in period_data:
                return make_response(
                    "error",
                    error=f"Дані для регіону {region} за період {period} відсутні",
                )

            selected_data = {
                region: period_data[region]
            }

        else:
            return make_response(
                "error",
                error=f"Невідомий регіон: {region}",
            )

        return make_response(
            "success",
            data={
                "period": period,
                "region": region,
                "regions_count": len(selected_data),
                "regions": selected_data,
            },
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


# ============================================================
# ІНСТРУМЕНТ 2: РОЗРАХУНОК KPI
# ============================================================

@mcp.tool()
def calculate_kpis(
    period: str,
    metric: str,
    group_by: str,
) -> str:
    """
    Розраховує ключові показники ефективності продажів (KPI)
    за вказаний звітний період.

    Підтримує розрахунок виручки, кількості замовлень
    та середнього чека.

    Параметри:
        period:
            Звітний період.
            Доступні значення: 2026-Q1, 2026-Q2.

        metric:
            Показник, який необхідно розрахувати:
            - revenue: загальна виручка;
            - orders: загальна кількість замовлень;
            - avg_check: середній чек.

        group_by:
            Спосіб групування результатів:
            - region: окремий показник для кожного регіону;
            - all: агрегований показник для всіх регіонів.

    Особливості:
        Для avg_check при group_by="all" використовується
        зважене середнє значення:

            загальна виручка / загальна кількість замовлень.

        Результати розрахунків зберігаються в пам'яті сервера
        для подальшого використання під час експорту звіту.

    Повертає:
        JSON-відповідь із розрахованим KPI або описом помилки.
    """

    try:
        if period not in VALID_PERIODS:
            return make_response(
                "error",
                error=f"Невідомий період: {period}",
            )

        if metric not in VALID_METRICS:
            return make_response(
                "error",
                error=f"Непідтримуваний показник: {metric}",
            )

        if group_by not in {"region", "all"}:
            return make_response(
                "error",
                error="group_by повинен мати значення 'region' або 'all'",
            )

        period_data = get_period_data(period)

        # ----------------------------------------------------
        # Розрахунок KPI окремо для кожного регіону.
        # ----------------------------------------------------

        if group_by == "region":

            results = {}

            for region, values in period_data.items():
                results[region] = values[metric]

            result = {
                "period": period,
                "metric": metric,
                "group_by": group_by,
                "results": results,
            }

        # ----------------------------------------------------
        # Розрахунок агрегованого KPI для всіх регіонів.
        # ----------------------------------------------------

        else:

            total_revenue = sum(
                values["revenue"]
                for values in period_data.values()
            )

            total_orders = sum(
                values["orders"]
                for values in period_data.values()
            )

            if metric == "revenue":
                value = total_revenue

            elif metric == "orders":
                value = total_orders

            else:
                # Розрахунок зваженого середнього чека.
                # Використовуємо загальну виручку та кількість замовлень.
                value = (
                    total_revenue / total_orders
                    if total_orders > 0
                    else 0
                )

            result = {
                "period": period,
                "metric": metric,
                "group_by": group_by,
                "value": round(value, 2),
            }

        # Зберігаємо результат для подальшого експорту.
        KPI_RESULTS[(period, metric, group_by)] = result

        return make_response(
            "success",
            data=result,
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


# ============================================================
# ІНСТРУМЕНТ 3: ВИЯВЛЕННЯ АНОМАЛІЙ ПРОДАЖІВ
# ============================================================

@mcp.tool()
def detect_sales_anomalies(
    period: str,
    metric: str,
) -> str:
    """
    Виявляє аномальні значення показників продажів
    для окремих регіонів.

    Порівнює значення кожного регіону із середнім значенням
    відповідного показника для всіх регіонів.

    Регіон вважається аномальним, якщо абсолютне відхилення
    перевищує встановлений поріг ANOMALY_THRESHOLD (25%).

    Параметри:
        period:
            Звітний період.
            Доступні значення: 2026-Q1, 2026-Q2.

        metric:
            Показник для перевірки:
            - revenue: виручка;
            - orders: кількість замовлень;
            - avg_check: середній чек.

    Додаткова перевірка:
        Для avg_check також перевіряється відповідність
        зазначеного середнього чека розрахунку:

            виручка / кількість замовлень.

        Якщо різниця перевищує 1.0, формується додаткова аномалія.

    Повертає:
        JSON-відповідь із кількістю перевірених регіонів,
        кількістю знайдених аномалій та їх описом.

        Результат зберігається в пам'яті сервера
        для подальшого експорту звіту.
    """

    try:
        if period not in VALID_PERIODS:
            return make_response(
                "error",
                error=f"Невідомий період: {period}",
            )

        if metric not in VALID_METRICS:
            return make_response(
                "error",
                error=f"Непідтримуваний показник: {metric}",
            )

        period_data = get_period_data(period)

        # Отримуємо значення обраного показника для кожного регіону.
        values = {
            region: data[metric]
            for region, data in period_data.items()
        }

        # Розраховуємо середнє значення показника між регіонами.
        regional_average = mean(values.values())

        anomalies = []

        # ----------------------------------------------------
        # Виявлення відхилень від середнього значення.
        # ----------------------------------------------------

        for region, value in values.items():

            if regional_average == 0:
                deviation = 0
            else:
                deviation = (
                    value - regional_average
                ) / regional_average

            # Перевіряємо, чи перевищує відхилення поріг 25%.
            if abs(deviation) > ANOMALY_THRESHOLD:

                anomalies.append({
                    "region": region,
                    "metric": metric,
                    "value": value,
                    "regional_average": round(
                        regional_average, 2
                    ),
                    "deviation_percent": round(
                        deviation * 100, 2
                    ),
                    "reason": (
                        "Показник відхиляється від середнього "
                        "значення між регіонами більш ніж на 25%"
                    ),
                })

        # ----------------------------------------------------
        # Перевірка правильності розрахунку середнього чека.
        # ----------------------------------------------------

        if metric == "avg_check":

            for region, data in period_data.items():

                # Самостійно розраховуємо середній чек.
                calculated_avg_check = (
                    data["revenue"] / data["orders"]
                    if data["orders"] > 0
                    else 0
                )

                # Отримуємо середній чек із вихідних даних.
                provided_avg_check = data["avg_check"]

                difference = abs(
                    calculated_avg_check - provided_avg_check
                )

                # Якщо різниця більша за 1.0, фіксуємо аномалію.
                if difference > 1.0:

                    anomalies.append({
                        "region": region,
                        "metric": metric,
                        "provided_value": provided_avg_check,
                        "calculated_value": round(
                            calculated_avg_check, 2
                        ),
                        "difference": round(difference, 2),
                        "reason": (
                            "Середній чек не відповідає "
                            "розрахунку виручка / кількість замовлень"
                        ),
                    })

        # ----------------------------------------------------
        # Формування результату аналізу.
        # ----------------------------------------------------

        result = {
            "period": period,
            "metric": metric,
            "regions_analyzed": len(period_data),
            "anomalies_count": len(anomalies),
            "status": (
                "anomalies_found"
                if anomalies
                else "no_anomalies"
            ),
            "anomalies": anomalies,
        }

        # Зберігаємо результат навіть тоді, коли аномалій немає.
        ANOMALY_RESULTS[(period, metric)] = result

        return make_response(
            "success",
            data=result,
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


# ============================================================
# ІНСТРУМЕНТ 4: ЕКСПОРТ АНАЛІТИЧНОГО ЗВІТУ
# ============================================================

@mcp.tool()
def export_dashboard(
    report_name: str,
    format: str,
) -> str:
    """
    Формує та експортує аналітичний звіт із продажів
    за всі доступні звітні періоди.

    Звіт містить:
        - вихідні дані продажів за всіма регіонами;
        - загальну виручку;
        - загальну кількість замовлень;
        - загальний середній чек;
        - розраховані KPI;
        - результати пошуку аномалій;
        - статус виконання аналітичних розрахунків;
        - інформацію про повноту аналізу.

    Параметри:
        report_name:
            Назва файлу звіту.
            Якщо розширення .json не вказано,
            воно буде додане автоматично.

        format:
            Формат звіту.
            Підтримується тільки json.

    Особливості:
        Експорт дозволений навіть тоді, коли не всі
        аналітичні розрахунки були виконані.

        Якщо певний KPI або аналіз аномалій відсутній,
        він позначається статусом not_calculated.

        Це дозволяє формувати як повні, так і часткові звіти.

    Збереження:
        Звіт зберігається у каталозі reports.

    Повертає:
        JSON-відповідь із назвою файлу, шляхом до нього,
        переліком звітних періодів та статусом повноти аналізу.
    """

    try:
        # ----------------------------------------------------
        # Перевірка вхідних параметрів.
        # ----------------------------------------------------

        if not report_name.strip():
            return make_response(
                "error",
                error="Назва звіту не може бути порожньою",
            )

        if format.lower() != "json":
            return make_response(
                "error",
                error="Підтримується тільки формат JSON",
            )

        available_periods = sorted(VALID_PERIODS)

        # Перелік KPI, які повинні бути включені до звіту.
        required_kpi_groups = [
            ("revenue", "region"),
            ("orders", "region"),
            ("avg_check", "region"),
            ("revenue", "all"),
        ]

        # Перелік показників, для яких необхідно перевірити аномалії.
        required_metrics = [
            "revenue",
            "orders",
            "avg_check",
        ]

        periods_report = {}

        # ----------------------------------------------------
        # Формування звіту для кожного доступного періоду.
        # ----------------------------------------------------

        for period in available_periods:

            period_data = get_period_data(period)

            # ================================================
            # РЕЗУЛЬТАТИ РОЗРАХУНКУ KPI
            # ================================================

            kpis = {}

            missing_kpis = []

            for metric, group_by in required_kpi_groups:

                key = (period, metric, group_by)

                if key in KPI_RESULTS:

                    kpis[f"{metric}_{group_by}"] = {
                        "status": "calculated",
                        "result": KPI_RESULTS[key],
                    }

                else:

                    # Якщо KPI ще не розраховувався,
                    # позначаємо його як відсутній.
                    kpis[f"{metric}_{group_by}"] = {
                        "status": "not_calculated",
                        "result": None,
                    }

                    missing_kpis.append({
                        "metric": metric,
                        "group_by": group_by,
                    })

            # ================================================
            # РЕЗУЛЬТАТИ ПОШУКУ АНОМАЛІЙ
            # ================================================

            anomalies = {}

            missing_anomalies = []

            for metric in required_metrics:

                key = (period, metric)

                if key in ANOMALY_RESULTS:

                    anomalies[metric] = {
                        "status": "calculated",
                        "result": ANOMALY_RESULTS[key],
                    }

                else:

                    # Якщо аналіз ще не виконувався,
                    # позначаємо його як відсутній.
                    anomalies[metric] = {
                        "status": "not_calculated",
                        "result": None,
                    }

                    missing_anomalies.append(metric)

            # ================================================
            # ЗАГАЛЬНІ ПОКАЗНИКИ ПРОДАЖІВ
            # ================================================

            total_revenue = sum(
                values["revenue"]
                for values in period_data.values()
            )

            total_orders = sum(
                values["orders"]
                for values in period_data.values()
            )

            overall = {
                "revenue": total_revenue,
                "orders": total_orders,
                "avg_check": round(
                    total_revenue / total_orders,
                    2,
                ) if total_orders else 0,
            }

            # ================================================
            # ПЕРЕВІРКА ПОВНОТИ АНАЛІЗУ
            # ================================================

            # Кількість усіх необхідних KPI.
            kpi_total = len(required_kpi_groups)

            # Кількість успішно розрахованих KPI.
            kpi_completed = kpi_total - len(missing_kpis)

            # Кількість усіх необхідних перевірок аномалій.
            anomaly_total = len(required_metrics)

            # Кількість виконаних перевірок аномалій.
            anomaly_completed = (
                anomaly_total - len(missing_anomalies)
            )

            # Визначаємо, чи виконано всі необхідні розрахунки.
            all_analyses_completed = (
                not missing_kpis
                and not missing_anomalies
            )

            # Формуємо інформацію за поточний період.
            periods_report[period] = {
                "scope": "All regions",

                "data": period_data,

                "overall": overall,

                "kpis": kpis,

                "anomalies": anomalies,

                "analysis_status": (
                    "completed"
                    if all_analyses_completed
                    else "partially_completed"
                ),

                "analysis_completeness": {
                    "kpis": {
                        "completed": kpi_completed,
                        "total": kpi_total,
                        "missing": missing_kpis,
                    },

                    "anomaly_analysis": {
                        "completed": anomaly_completed,
                        "total": anomaly_total,
                        "missing": missing_anomalies,
                    },

                    "all_completed": all_analyses_completed,
                },
            }

        # ----------------------------------------------------
        # Визначення загальної повноти звіту.
        # ----------------------------------------------------

        # Періоди, за якими виконано всі розрахунки.
        completed_periods = [
            period
            for period, result in periods_report.items()
            if result["analysis_status"] == "completed"
        ]

        # Періоди, за якими виконано не всі розрахунки.
        partially_completed_periods = [
            period
            for period, result in periods_report.items()
            if result["analysis_status"] == "partially_completed"
        ]

        # ----------------------------------------------------
        # Формування фінального звіту.
        # ----------------------------------------------------

        report = {
            "report_name": report_name,

            "periods": available_periods,

            "periods_count": len(available_periods),

            "scope": "All regions",

            "analysis_status": (
                "completed"
                if not partially_completed_periods
                else "partially_completed"
            ),

            "analysis_completeness": {
                "completed_periods": completed_periods,
                "partially_completed_periods": (
                    partially_completed_periods
                ),
                "total_periods": len(available_periods),
            },

            "results": periods_report,
        }

        # ----------------------------------------------------
        # Збереження звіту у форматі JSON.
        # ----------------------------------------------------

        # Використовуємо тільки ім'я файлу, без директорій
        # із вхідного параметра.
        safe_report_name = Path(report_name).name

        if not safe_report_name:
            return make_response(
                "error",
                error="Некоректна назва звіту",
            )

        # Автоматично додаємо розширення .json.
        if not safe_report_name.endswith(".json"):
            safe_report_name += ".json"

        report_path = REPORTS_DIR / safe_report_name

        with open(
            report_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # ----------------------------------------------------
        # Повернення результату експорту.
        # ----------------------------------------------------

        return make_response(
            "success",
            data={
                "message": (
                    "Аналітичний звіт успішно експортовано. "
                    "Відсутні результати аналізу позначені "
                    "статусом not_calculated."
                ),

                "report_name": safe_report_name,

                "report_path": str(report_path),

                "periods": available_periods,

                "analysis_status": report["analysis_status"],

                "analysis_completeness": (
                    report["analysis_completeness"]
                ),
            },
        )

    except Exception as e:

        return make_response(
            "error",
            error=str(e),
        )


# ============================================================
# ЗАПУСК MCP-СЕРВЕРА
# ============================================================

if __name__ == "__main__":

    # Запускаємо сервер через стандартний транспорт STDIO.
    # Цей транспорт використовується для взаємодії
    # MCP-клієнта із сервером через стандартні потоки вводу/виводу.
    mcp.run(transport="stdio")

# Запуск MCP Inspector:
# npx @modelcontextprotocol/inspector .venv/bin/python mcp_server.py