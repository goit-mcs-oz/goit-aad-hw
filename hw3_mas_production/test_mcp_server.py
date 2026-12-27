
import json
from datetime import date, timedelta

import pytest

from mcp_server import (
    WEATHER_DATA,
    mcp_get_weather,
    mcp_get_latitude_longitude,
    mcp_get_distance,
    get_available_cities,
    weather_analysis,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def future_date():
    """Завтрашня дата у форматі DD.MM.YYYY."""
    tomorrow = date.today() + timedelta(days=1)
    return tomorrow.strftime("%d.%m.%Y")


@pytest.fixture
def valid_distance_params():
    """Валідні координати Києва та Львова."""
    return {
        "start_latitude": "50.4501",
        "end_latitude": "49.8397",
        "start_longitude": "30.5234",
        "end_longitude": "24.0297",
    }


# ============================================================
# HELPER
# ============================================================

def get_original_function(function):
    """
    Отримує оригінальну Python-функцію
    з декоратора MCP, якщо вона доступна.
    """
    return getattr(function, "fn", function)


weather_tool = get_original_function(mcp_get_weather)
location_tool = get_original_function(mcp_get_latitude_longitude)
distance_tool = get_original_function(mcp_get_distance)

cities_resource = get_original_function(get_available_cities)
weather_prompt = get_original_function(weather_analysis)


# ============================================================
# TESTS: MCP GET WEATHER
# ============================================================

def test_mcp_get_weather_success(future_date):
    response = weather_tool(
        city="Kyiv",
        date=future_date
    )

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"] is not None
    assert result["error"] is None

    assert result["data"]["city"] == "Kyiv"
    assert result["data"]["date"] == future_date
    assert "weather" in result["data"]


def test_mcp_get_weather_lviv(future_date):
    response = weather_tool(
        city="Lviv",
        date=future_date
    )

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"]["city"] == "Lviv"
    assert "Lviv" in result["data"]["weather"]
    assert "12°C" in result["data"]["weather"]
    assert "Дощ" in result["data"]["weather"]
    assert future_date in result["data"]["weather"]


def test_mcp_get_weather_unknown_city(future_date):
    response = weather_tool(
        city="London",
        date=future_date
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None
    assert result["error"] is not None


def test_mcp_get_weather_invalid_city(future_date):
    response = weather_tool(
        city="K",
        date=future_date
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_weather_invalid_date():
    response = weather_tool(
        city="Kyiv",
        date="2026-12-30"
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_weather_past_date():
    response = weather_tool(
        city="Kyiv",
        date="01.01.2000"
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


# ============================================================
# TESTS: MCP GET LOCATION
# ============================================================

def test_mcp_get_location_success():
    response = location_tool(city="Kyiv")

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"] is not None
    assert result["error"] is None

    assert result["data"]["city"] == "Kyiv"
    assert result["data"]["latitude"] == 50.4501
    assert result["data"]["longitude"] == 30.5234


def test_mcp_get_location_lviv():
    response = location_tool(city="Lviv")

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"]["city"] == "Lviv"


def test_mcp_get_location_odesa():
    response = location_tool(city="Odesa")

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"]["city"] == "Odesa"


def test_mcp_get_location_unknown_city():
    response = location_tool(city="London")

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None

    # Сервер повертає KeyError з назвою міста.
    assert "London" in result["error"]


def test_mcp_get_location_invalid_city():
    response = location_tool(city=" ")

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


# ============================================================
# TESTS: MCP GET DISTANCE
# ============================================================

def test_mcp_get_distance_success(valid_distance_params):
    response = distance_tool(**valid_distance_params)

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"] is not None
    assert result["error"] is None

    assert "distance" in result["data"]

    distance = result["data"]["distance"]

    assert distance.endswith("км")


def test_mcp_get_distance_same_coordinates():
    response = distance_tool(
        start_latitude="50.4501",
        end_latitude="50.4501",
        start_longitude="30.5234",
        end_longitude="30.5234",
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_distance_invalid_latitude():
    response = distance_tool(
        start_latitude="91",
        end_latitude="49.8397",
        start_longitude="30.5234",
        end_longitude="24.0297",
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_distance_invalid_longitude():
    response = distance_tool(
        start_latitude="50.4501",
        end_latitude="49.8397",
        start_longitude="181",
        end_longitude="24.0297",
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_distance_invalid_number():
    response = distance_tool(
        start_latitude="abc",
        end_latitude="49.8397",
        start_longitude="30.5234",
        end_longitude="24.0297",
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


def test_mcp_get_distance_empty_coordinate():
    response = distance_tool(
        start_latitude="",
        end_latitude="49.8397",
        start_longitude="30.5234",
        end_longitude="24.0297",
    )

    result = json.loads(response)

    assert result["status"] == "error"
    assert result["data"] is None


# ============================================================
# TESTS: MCP RESOURCE
# ============================================================

def test_get_available_cities():
    response = cities_resource()

    result = json.loads(response)

    assert result["status"] == "success"
    assert result["data"] is not None
    assert result["error"] is None


def test_available_cities_weather_data():
    response = cities_resource()

    result = json.loads(response)

    cities = result["data"]

    assert "Kyiv" in cities
    assert "Lviv" in cities
    assert "Odesa" in cities


# ============================================================
# TESTS: MCP PROMPT
# ============================================================

def test_weather_analysis_prompt():
    prompt = weather_prompt(
        city="Kyiv",
        date="30.12.2026"
    )

    assert isinstance(prompt, str)
    assert len(prompt) > 0


def test_weather_analysis_prompt_instructions():
    prompt = weather_prompt(
        city="Kyiv",
        date="30.12.2026"
    )

    assert "Kyiv" in prompt
    assert "30.12.2026" in prompt
    assert "mcp_get_weather" in prompt
