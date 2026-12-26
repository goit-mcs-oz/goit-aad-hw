"""
Unit tests для MCP-сервера аналітики продажів.

Запуск:
    pytest test_mcp_server.py -v
"""

import json
import pytest

import mcp_server as server


# ============================================================
# ДОПОМІЖНА ФУНКЦІЯ
# ============================================================

def parse_response(response: str) -> dict:
    """Перетворює JSON-відповідь MCP Tool у Python dict."""
    return json.loads(response)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(autouse=True)
def clear_results():
    """
    Очищаємо результати перед кожним тестом.

    Це дозволяє уникнути впливу попередніх тестів
    на KPI_RESULTS та ANOMALY_RESULTS.
    """
    server.KPI_RESULTS.clear()
    server.ANOMALY_RESULTS.clear()


# ============================================================
# TESTS: LOAD SALES DATA
# ============================================================

def test_load_sales_data_existing_region():
    """Для існуючого регіону повертаються коректні дані."""

    response = parse_response(
        server.load_sales_data("2026-Q1", "West")
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["period"] == "2026-Q1"
    assert data["region"] == "West"
    assert data["regions_count"] == 1

    assert data["regions"]["West"]["revenue"] == 245000
    assert data["regions"]["West"]["orders"] == 980


def test_load_sales_data_all_regions():
    """Можна отримати дані всіх регіонів."""

    response = parse_response(
        server.load_sales_data("2026-Q1", "All")
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["regions_count"] == 5
    assert len(data["regions"]) == 5


def test_load_sales_data_invalid_period():
    """Невідомий звітний період повертає помилку."""

    response = parse_response(
        server.load_sales_data("2025-Q1", "West")
    )

    assert response["status"] == "error"
    assert "error" in response
    assert response["error"] is not None


def test_load_sales_data_invalid_region():
    """Невідомий регіон повертає помилку."""

    response = parse_response(
        server.load_sales_data("2026-Q1", "Unknown")
    )

    assert response["status"] == "error"
    assert "Невідомий регіон" in response["error"]


# ============================================================
# TESTS: CALCULATE KPIs
# ============================================================

def test_calculate_kpis_revenue_by_region():
    """Розрахунок виручки окремо для кожного регіону."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "revenue",
            "region"
        )
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["period"] == "2026-Q1"
    assert data["metric"] == "revenue"
    assert data["group_by"] == "region"

    assert data["results"]["West"] == 245000
    assert data["results"]["Central"] == 310000
    assert len(data["results"]) == 5


def test_calculate_kpis_orders_by_region():
    """Розрахунок кількості замовлень за регіонами."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "orders",
            "region"
        )
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["results"]["West"] == 980
    assert data["results"]["Central"] == 1105


def test_calculate_kpis_avg_check_by_region():
    """Розрахунок середнього чека за регіонами."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "avg_check",
            "region"
        )
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["results"]["West"] == 250.0
    assert data["results"]["Central"] == 280.5


def test_calculate_kpis_total_revenue():
    """Перевірка агрегованої виручки всіх регіонів."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "revenue",
            "all"
        )
    )

    assert response["status"] == "success"

    assert response["data"]["value"] == 1190000


def test_calculate_kpis_total_orders():
    """Перевірка загальної кількості замовлень."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "orders",
            "all"
        )
    )

    assert response["status"] == "success"

    assert response["data"]["value"] == 4755


def test_calculate_kpis_weighted_avg_check():
    """
    Середній чек повинен розраховуватися
    як загальна виручка / загальна кількість замовлень.
    """

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "avg_check",
            "all"
        )
    )

    assert response["status"] == "success"

    expected = round(1190000 / 4755, 2)

    assert response["data"]["value"] == expected


def test_calculate_kpis_invalid_period():
    """Невідомий період повертає помилку."""

    response = parse_response(
        server.calculate_kpis(
            "2025-Q1",
            "revenue",
            "all"
        )
    )

    assert response["status"] == "error"


def test_calculate_kpis_invalid_metric():
    """Непідтримуваний показник повертає помилку."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "profit",
            "all"
        )
    )

    assert response["status"] == "error"
    assert "Непідтримуваний показник" in response["error"]


def test_calculate_kpis_invalid_group_by():
    """Непідтримуване групування повертає помилку."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "revenue",
            "country"
        )
    )

    assert response["status"] == "error"


def test_calculate_kpis_saves_result():
    """Результат KPI повинен зберігатися в пам'яті сервера."""

    response = parse_response(
        server.calculate_kpis(
            "2026-Q1",
            "revenue",
            "all"
        )
    )

    assert response["status"] == "success"

    key = ("2026-Q1", "revenue", "all")

    assert key in server.KPI_RESULTS
    assert server.KPI_RESULTS[key]["value"] == 1190000


# ============================================================
# TESTS: DETECT SALES ANOMALIES
# ============================================================

def test_detect_anomalies_success():
    """Аналіз аномалій повинен успішно виконуватися."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2026-Q1",
            "revenue"
        )
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["period"] == "2026-Q1"
    assert data["metric"] == "revenue"
    assert data["regions_analyzed"] == 5

    assert "anomalies" in data
    assert isinstance(data["anomalies"], list)


def test_detect_anomalies_invalid_period():
    """Невідомий період повертає помилку."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2025-Q1",
            "revenue"
        )
    )

    assert response["status"] == "error"


def test_detect_anomalies_invalid_metric():
    """Непідтримуваний показник повертає помилку."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2026-Q1",
            "profit"
        )
    )

    assert response["status"] == "error"


def test_detect_anomalies_result_status():
    """Статус повинен відповідати наявності аномалій."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2026-Q1",
            "revenue"
        )
    )

    data = response["data"]

    if data["anomalies"]:
        assert data["status"] == "anomalies_found"
    else:
        assert data["status"] == "no_anomalies"


def test_detect_anomalies_avg_check():
    """Для avg_check виконується додаткова перевірка."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2026-Q1",
            "avg_check"
        )
    )

    assert response["status"] == "success"

    anomalies = response["data"]["anomalies"]

    assert isinstance(anomalies, list)

    # Перевіряємо структуру додаткових аномалій,
    # пов'язаних із неправильним середнім чеком.
    for anomaly in anomalies:
        assert anomaly["metric"] == "avg_check"
        assert "reason" in anomaly


def test_detect_anomalies_saves_result():
    """Результат аналізу повинен зберігатися в пам'яті."""

    response = parse_response(
        server.detect_sales_anomalies(
            "2026-Q1",
            "revenue"
        )
    )

    assert response["status"] == "success"

    key = ("2026-Q1", "revenue")

    assert key in server.ANOMALY_RESULTS

    assert (
        server.ANOMALY_RESULTS[key]["regions_analyzed"] == 5
    )


# ============================================================
# TESTS: EXPORT DASHBOARD
# ============================================================

def test_export_dashboard_json(tmp_path, monkeypatch):
    """Звіт повинен успішно експортуватися у JSON."""

    # Перенаправляємо директорію звітів у тимчасовий каталог.
    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)

    response = parse_response(
        server.export_dashboard(
            "sales_report",
            "json"
        )
    )

    assert response["status"] == "success"

    data = response["data"]

    assert data["report_name"] == "sales_report.json"
    assert data["analysis_status"] == "partially_completed"

    report_path = tmp_path / "sales_report.json"

    assert report_path.exists()

    # Перевіряємо, що створений файл є валідним JSON.
    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)

    assert report["report_name"] == "sales_report"
    assert report["periods_count"] == 2
    assert "results" in report


def test_export_dashboard_empty_name():
    """Порожня назва звіту повинна відхилятися."""

    response = parse_response(
        server.export_dashboard(
            "",
            "json"
        )
    )

    assert response["status"] == "error"


def test_export_dashboard_invalid_format():
    """Непідтримуваний формат експорту повинен відхилятися."""

    response = parse_response(
        server.export_dashboard(
            "sales_report",
            "csv"
        )
    )

    assert response["status"] == "error"
    assert "JSON" in response["error"]


def test_export_dashboard_adds_json_extension(tmp_path, monkeypatch):
    """Розширення .json додається автоматично."""

    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)

    response = parse_response(
        server.export_dashboard(
            "quarterly_sales",
            "json"
        )
    )

    assert response["status"] == "success"

    assert (
        response["data"]["report_name"] == "quarterly_sales.json"
    )

    assert (tmp_path / "quarterly_sales.json").exists()


def test_export_dashboard_not_calculated_status(tmp_path, monkeypatch):
    """Нерозраховані KPI повинні мати статус not_calculated."""

    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)

    response = parse_response(
        server.export_dashboard(
            "partial_report",
            "json"
        )
    )

    assert response["status"] == "success"

    report_path = tmp_path / "partial_report.json"

    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)

    q1 = report["results"]["2026-Q1"]

    assert q1["kpis"]["revenue_region"]["status"] == "not_calculated"
    assert q1["anomalies"]["revenue"]["status"] == "not_calculated"

    assert q1["analysis_status"] == "partially_completed"


def test_export_dashboard_completed_analysis(tmp_path, monkeypatch):
    """Повний набір розрахунків повинен дати completed."""

    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)

    # Розраховуємо всі необхідні KPI та перевірки аномалій
    # для кожного доступного періоду.
    for period in server.VALID_PERIODS:

        for metric, group_by in [
            ("revenue", "region"),
            ("orders", "region"),
            ("avg_check", "region"),
            ("revenue", "all"),
        ]:
            server.calculate_kpis(period, metric, group_by)

        for metric in ["revenue", "orders", "avg_check"]:
            server.detect_sales_anomalies(period, metric)

    response = parse_response(
        server.export_dashboard(
            "full_report",
            "json"
        )
    )

    assert response["status"] == "success"

    assert response["data"]["analysis_status"] == "completed"

    assert (
        response["data"]["analysis_completeness"]["partially_completed_periods"]
        == []
    )

    assert (
        len(response["data"]["analysis_completeness"]["completed_periods"])
        == 2
    )