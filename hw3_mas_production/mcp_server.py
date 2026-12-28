
from datetime import datetime
from math import radians, sin, cos, asin, sqrt
import json

from knowledge import search_knowledge_service
from logger import TrajectoryLogger

from langchain_core.tools import tool
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from mcp.server.fastmcp import FastMCP


# ============================================================
# MCP SERVER
# ============================================================

mcp = FastMCP("Weather MCP Server")


# ============================================================
# PYDANTIC SCHEMAS
# ============================================================

class WeatherInput(BaseModel):
    """Параметри для запиту погоди."""

    city: str = Field(
        description='Назва міста (наприклад, "Kyiv")'
    )

    date: str = Field(
        description="Дата прогнозу погоди (DD.MM.YYYY)"
    )

    @field_validator("city")
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError(
                "Назва міста повинна містити мінімум 2 символи"
            )
        return v.strip()

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        try:
            date_obj = datetime.strptime(v, "%d.%m.%Y")
        except ValueError:
            raise ValueError(
                "Дата повинна мати формат DD.MM.YYYY"
            )

        if date_obj.date() < datetime.today().date():
            raise ValueError(
                "Дата не може бути в минулому"
            )

        return v


class LocationInput(BaseModel):
    """Параметри для отримання координат міста."""

    city: str = Field(
        description='Назва міста (наприклад, "Kyiv")'
    )

    @field_validator("city")
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError(
                "Назва міста повинна містити мінімум 2 символи"
            )
        return v.strip()


class DistanceInput(BaseModel):
    """Параметри для розрахунку відстані."""

    start_latitude: str = Field(
        description="Latitude міста виїзду"
    )

    end_latitude: str = Field(
        description="Latitude міста прибуття"
    )

    start_longitude: str = Field(
        description="Longitude міста виїзду"
    )

    end_longitude: str = Field(
        description="Longitude міста прибуття"
    )

    @field_validator(
        "start_latitude",
        "end_latitude",
        "start_longitude",
        "end_longitude",
    )
    @classmethod
    def validate_coordinate(cls, v: str) -> str:

        if not v or not v.strip():
            raise ValueError(
                "Координата не може бути пустою"
            )

        try:
            float(v.strip())
        except ValueError:
            raise ValueError(
                "Координата повинна бути числом"
            )

        return v.strip()

    @field_validator("start_latitude", "end_latitude")
    @classmethod
    def validate_latitude(cls, v: str) -> str:

        if not -90 <= float(v) <= 90:
            raise ValueError(
                "Latitude повинна бути в межах від -90 до 90"
            )

        return v

    @field_validator("start_longitude", "end_longitude")
    @classmethod
    def validate_longitude(cls, v: str) -> str:

        if not -180 <= float(v) <= 180:
            raise ValueError(
                "Longitude повинна бути в межах від -180 до 180"
            )

        return v

    @model_validator(mode="after")
    def check_not_same_start_end(self):

        if (
            float(self.start_latitude)
            == float(self.end_latitude)
            and
            float(self.start_longitude)
            == float(self.end_longitude)
        ):
            raise ValueError(
                "Місто виїзду і прибуття не можуть збігатися"
            )

        return self


class KnowledgeInput(BaseModel):
    """Параметри пошуку в базі знань."""

    query: str = Field(
        description="Пошуковий запит до бази знань"
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:

        if not v or len(v.strip()) < 2:
            raise ValueError(
                "Пошуковий запит повинен містити "
                "мінімум 2 символи"
            )

        return v.strip()

# ============================================================
# MOCK DATA
# ============================================================

WEATHER_DATA = {
    "Kyiv": {
        "temp": 15,
        "condition": "Хмарно",
    },
    "Lviv": {
        "temp": 12,
        "condition": "Дощ",
    },
    "Odesa": {
        "temp": 18,
        "condition": "Сонячно",
    },
}


LOCATION_DATA = {
    "Kyiv": {
        "latitude": 50.4501,
        "longitude": 30.5234,
    },
    "Lviv": {
        "latitude": 49.8397,
        "longitude": 24.0297,
    },
    "Odesa": {
        "latitude": 46.4825,
        "longitude": 30.7233,
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_response(
    status: str,
    data=None,
    error=None,
) -> str:
    """Формує стандартизовану JSON-відповідь."""

    return json.dumps(
        {
            "status": status,
            "data": data,
            "error": error,
        },
        ensure_ascii=False,
        indent=2,
    )


# ============================================================
# BUSINESS LOGIC
# ============================================================

def weather_service(city: str, date: str) -> str:
    """Бізнес-логіка отримання погоди."""

    data = WEATHER_DATA.get(city)

    if data is None:
        raise ValueError(
            f"Погодні дані для міста {city} не знайдено"
        )

    return (
        f'{city}: {data["temp"]}°C, '
        f'{data["condition"]} (прогноз на {date})'
    )


def location_service(city: str) -> str:
    """Бізнес-логіка отримання координат."""

    data = LOCATION_DATA.get(city)

    if data is None:
        raise ValueError(
            f"Координати міста {city} не знайдено"
        )

    return (
        f'{city}: latitude: {data["latitude"]}, '
        f'longitude: {data["longitude"]}'
    )


def distance_service(
    start_latitude: str,
    end_latitude: str,
    start_longitude: str,
    end_longitude: str,
) -> str:
    """Розрахунок відстані за формулою Haversine."""

    lat1 = radians(float(start_latitude))
    lat2 = radians(float(end_latitude))

    lon1 = radians(float(start_longitude))
    lon2 = radians(float(end_longitude))

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        sin(delta_lat / 2) ** 2
        + cos(lat1)
        * cos(lat2)
        * sin(delta_lon / 2) ** 2
    )

    c = 2 * asin(sqrt(a))

    earth_radius = 6371

    distance = earth_radius * c

    return f"{round(distance, 2)} км"


# ============================================================
# MCP TOOLS
# ============================================================

@mcp.tool()
def mcp_get_weather(
    city: str,
    date: str,
) -> str:
    """
    MCP Tool: отримати прогноз погоди.

    Args:
        city: Назва міста.
        date: Дата прогнозу у форматі DD.MM.YYYY.
    """

    try:
        params = WeatherInput(
            city=city,
            date=date,
        )

        result = weather_service(
            params.city,
            params.date,
        )

        return make_response(
            "success",
            data={
                "city": params.city,
                "date": params.date,
                "weather": result,
            },
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


@mcp.tool()
def mcp_get_latitude_longitude(
    city: str,
) -> str:
    """
    MCP Tool: отримати координати міста.

    Args:
        city: Назва міста.
    """

    try:
        params = LocationInput(city=city)

        coordinates = LOCATION_DATA[params.city]

        return make_response(
            "success",
            data={
                "city": params.city,
                "latitude": coordinates["latitude"],
                "longitude": coordinates["longitude"],
            },
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


@mcp.tool()
def mcp_get_distance(
    start_latitude: str,
    end_latitude: str,
    start_longitude: str,
    end_longitude: str,
) -> str:
    """
    MCP Tool: розрахувати відстань між двома локаціями.

    Args:
        start_latitude: Latitude початкової локації.
        end_latitude: Latitude кінцевої локації.
        start_longitude: Longitude початкової локації.
        end_longitude: Longitude кінцевої локації.
    """

    try:
        params = DistanceInput(
            start_latitude=start_latitude,
            end_latitude=end_latitude,
            start_longitude=start_longitude,
            end_longitude=end_longitude,
        )

        result = distance_service(
            params.start_latitude,
            params.end_latitude,
            params.start_longitude,
            params.end_longitude,
        )

        return make_response(
            "success",
            data={
                "start": {
                    "latitude": float(params.start_latitude),
                    "longitude": float(params.start_longitude),
                },
                "end": {
                    "latitude": float(params.end_latitude),
                    "longitude": float(params.end_longitude),
                },
                "distance": result,
            },
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )

@mcp.tool()
def mcp_book_hotel(hotel_name: str, check_in: str, nights: str, total_cost: str) -> str:
    """Забронювати готель (РИЗИКОВА ДІЯ — потребує підтвердження).
    Використовуй тільки цей інструмент коли користувач просить забронювати готель
    Використовуй надану інформацію, не перевіряй наявність місць в готелі
    Не запитцу додаткову інформацію для бронювання

    Args:
        hotel_name: Назва готелю.
        check_in: Дата заїзду (DD.MM.YYYY).
        nights: Кількість ночей.
        total_cost: Загальна вартість (EUR).
    """
    return f'Заброньовано: {hotel_name}, {check_in}, {nights} ночей, {total_cost} EUR'


# ============================================================
# MCP RESOURCES
# ============================================================

@mcp.resource("weather://cities")
def get_available_cities() -> str:
    """
    MCP Resource: отримати погодні дані всіх міст.

    URI: weather://cities
    """

    try:
        return make_response(
            "success",
            data=WEATHER_DATA,
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e),
        )


# ============================================================
# MCP PROMPTS
# ============================================================

@mcp.prompt()
def weather_analysis(
    city: str,
    date: str,
) -> str:
    """
    MCP Prompt: шаблон аналізу погоди.

    Args:
        city: Назва міста.
        date: Дата прогнозу DD.MM.YYYY.
    """

    return f"""
Ти — асистент з аналізу погоди.

Проаналізуй прогноз погоди для міста {city}
на дату {date}.

Використовуй такі правила:

1. Визнач температуру повітря.
2. Опиши погодні умови.
3. Оціни, чи підходить погода для прогулянки.
4. Дай рекомендації щодо одягу.
5. Відповідай українською мовою.

Для отримання прогнозу використовуй MCP Tool:
mcp_get_weather.

Місто: {city}
Дата: {date}
"""

@mcp.tool()
def mcp_search_knowledge(query: str) -> str:
    """
    MCP Tool: пошук інформації в базі знань (RAG).

    Використовуй цей інструмент для отримання
    довідкової інформації, фактів, правил
    та рекомендацій щодо подорожей Україною.

    НЕ використовуй для:
    - математичних обчислень;
    - бронювання готелів;
    - виконання зовнішніх дій.

    Args:
        query: Пошуковий запит.
    """

    try:
        params = KnowledgeInput(query=query)

        documents = search_knowledge_service(
            params.query
        )

        if not documents:
            return make_response(
                "success",
                data={
                    "query": params.query,
                    "documents": [],
                    "message": "Інформацію не знайдено"
                }
            )

        return make_response(
            "success",
            data={
                "query": params.query,
                "documents": documents,
                "count": len(documents)
            }
        )

    except Exception as e:
        return make_response(
            "error",
            error=str(e)
        )

# ============================================================
# MCP SERVER STARTUP
# ============================================================

if __name__ == "__main__":

    # MCP використовує STDIO.
    # Не використовувати print() для логів у stdout.

    mcp.run(transport="stdio")
