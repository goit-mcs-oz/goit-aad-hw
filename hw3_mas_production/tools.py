from datetime import datetime

from logger import TrajectoryLogger
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator
 
# ── Pydantic-схема для параметрів tool ───────────────────────────
class WeatherInput(BaseModel):
    """Параметри для запиту погоди."""
    city: str = Field(description='Назва міста (наприклад, "Kyiv")')
    date: str = Field(
        description="Дата, на яку потрібно отримати прогноз погоди (DD.MM.YYYY)"
    )
 
    @field_validator('city')
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи')
        return v.strip()
 
    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        date_obj = datetime.strptime(v, "%d.%m.%Y")
        if date_obj < datetime.today():
            raise ValueError("Дата не може бути в минулому")

        return v

class LocationInput(BaseModel):
    """Параметри для запиту latitude, longitude міста."""
    city: str = Field(description='Назва міста (наприклад, "Kyiv")')
 
    @field_validator('city')
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v.strip()) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи')
        return v.strip()

class DistanceInput(BaseModel):
    """Параметри для запиту відстані між локаціями."""
    start_latitude: str = Field(description='Latitude міста виїзду')
    end_latitude: str = Field(description='Latitude міста прибуття')
    start_longitude: str = Field(description='Longitude міста виїзду')
    end_longitude: str = Field(description='Longitude міста прибуття')
 
    @field_validator('start_latitude')
    @classmethod
    def start_latitude_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Початкова latitude не може бути пустим')
        return v.strip()

    @field_validator('end_latitude')
    @classmethod
    def end_latitude_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Кінцева latitude не може бути пустим')
        return v.strip()

    @field_validator('start_longitude')
    @classmethod
    def start_longitude_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Початкова longitude не може бути пустим')
        return v.strip()
    
    @field_validator('end_longitude')
    @classmethod
    def end_longitude_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError('Кінцева longitude не може бути пустим')
        return v.strip()

    @model_validator(mode="after")
    def check_not_same_start_end(self):
        if float(self.start_latitude) == float(self.end_latitude) and float(self.start_longitude) == float(self.end_longitude):
            raise ValueError("Місто виїзду і прибуття не можуть збігатися")
        return self

class BookInput(BaseModel):
    """Параметри для бронювання готелю"""
    hotel_name: str = Field(description='Назва готелю')
    check_in: str = Field(description="Дата заїзду (DD.MM.YYYY)")
    nights: str = Field(description='Кількість ночей')
    total_cost: str = Field(description='Загальна вартість (EUR)')
 
# ── Tool з Pydantic-схемою ───────────────────────────────────────
@tool(args_schema=WeatherInput)
def get_weather(city: str, date: str) -> str:
    """Отримати прогноз погоди для міста.
 
    Використовуйте цей інструмент, коли потрібна інформація
    про погоду в конкретному місті.
 
    Args:
        city: Назва міста. Англійський переклад
        date: Дата прогнозу погоди.
 
    Returns:
        Рядок з прогнозом погоди.
    """
    # Mock-дані (у реальному проєкті — API-виклик)
    weather_data = {
        'Kyiv': {'temp': 15, 'condition': 'Хмарно'},
        'Lviv': {'temp': 12, 'condition': 'Дощ'},
        'Odesa': {'temp': 18, 'condition': 'Сонячно'},
    }
    data = weather_data.get(city, {'temp': 20, 'condition': 'Ясно'})

    return f'{city}: {data["temp"]}°C, {data["condition"]} (прогноз на {date})'

@tool(args_schema=LocationInput)
def get_latitude_longitude(city: str) -> str:
    """Отримати географічні координати міста.

    Використовуйте цей інструмент для отримання latitude
    та longitude за назвою міста.

    Якщо користувач запитує відстань між двома містами,
    обов'язково викличте цей інструмент окремо для кожного міста.

    Не запитуйте координати у користувача, якщо їх можна
    отримати за допомогою цього інструменту.
    """
    # Mock-дані (у реальному проєкті — API-виклик)
    location_data = {
        'Kyiv': {
            'latitude': 50.4501,
            'longitude': 30.5234
        },
        'Lviv': {
            'latitude': 49.8397,
            'longitude': 24.0297
        },
        'Odesa': {
            'latitude': 46.4825,
            'longitude': 30.7233
        },
    }
    data = location_data.get(city, {'latitude': 0, 'longitude': 0})
    return f'{city}: latitude: {data["latitude"]}, longitude: {data["longitude"]}'

@tool(args_schema=DistanceInput)
def get_distance(start_latitude: str, end_latitude:str, start_longitude:str, end_longitude:str) -> str:
    """Отримати відстань між містами.
 
    Використовуйте цей інструмент, коли потрібна інформація про
    відстань між містами.
 
    Args:
        city: latitude та longitude піста виїзду та прибуття.
 
    Returns:
        Значення відстані в км.
    """

    return "340"

@tool(args_schema=BookInput)
def book_hotel(hotel_name: str, check_in: str, nights: str, total_cost: str) -> str:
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

if __name__ == "__main__":
    # ── Unit test ────────────────────────────────────────────────────
    # Валідація Pydantic працює:
    try:
        WeatherInput(city='', date='29.11.2026')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        WeatherInput(city='Kyiv', date='22.11.2026')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        LocationInput(city='')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        DistanceInput(start_latitude ='', end_latitude ='', start_longitude ='', end_longitude ='')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')

    try:
        DistanceInput(start_latitude ='1', end_latitude ='1', start_longitude ='1', end_longitude ='1')  # Повинно впасти
    except Exception as e:
        print(f'Validation error (expected): {e}')
    
    # Tool працює:
    result = get_weather.invoke({'city': 'Kyiv', 'date': '31.12.2026'})
    print(f'Weather: {result}')

    result = get_latitude_longitude.invoke({'city': 'Kyiv'})
    print(f'Location: {result}')

    result = get_distance.invoke({'start_latitude': '50.4501', 'end_latitude':'49.8397', 'start_longitude':'30.5234', 'end_longitude':'24.0297'})
    print(f'Distance: {result}')

