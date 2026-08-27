from typing import Any

from src.data.api_client import APIClient


class OpenMeteoClient:
    """Client for Open-Meteo geocoding, weather and air-quality APIs."""

    def __init__(
        self,
        geocoding_url: str,
        weather_url: str,
        air_quality_url: str,
        historical_weather_url: str,
        timeout: int = 30,
    ):
        self.client = APIClient(timeout=timeout)

        self.geocoding_url = geocoding_url
        self.weather_url = weather_url
        self.air_quality_url = air_quality_url
        self.historical_weather_url = historical_weather_url

    def geocode_city(
        self,
        city: str,
    ) -> dict[str, Any]:
        """Convert a city name into latitude and longitude."""

        params = {
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json",
        }

        response = self.client.get(
            self.geocoding_url,
            params=params,
        )

        results = response.get(
            "results",
            [],
        )

        if not results:
            raise ValueError(
                f"Could not find coordinates for city: {city}"
            )

        location = results[0]

        return {
            "name": location["name"],
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "country": location.get("country"),
            "country_code": location.get("country_code"),
            "timezone": location.get("timezone"),
        }

    def get_air_quality(
        self,
        latitude: float,
        longitude: float,
        hourly_variables: list[str],
        timezone: str = "auto",
        forecast_days: int = 5,
    ) -> dict[str, Any]:
        """Fetch hourly air-quality forecast data."""

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(hourly_variables),
            "timezone": timezone,
            "forecast_days": forecast_days,
        }

        return self.client.get(
            self.air_quality_url,
            params=params,
        )

    def get_historical_air_quality(
        self,
        latitude: float,
        longitude: float,
        hourly_variables: list[str],
        start_date: str,
        end_date: str,
        timezone: str = "auto",
    ) -> dict[str, Any]:
        """Fetch historical hourly air-quality data."""

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(hourly_variables),
            "timezone": timezone,
            "start_date": start_date,
            "end_date": end_date,
        }

        return self.client.get(
            self.air_quality_url,
            params=params,
        )

    def get_weather(
        self,
        latitude: float,
        longitude: float,
        hourly_variables: list[str],
        timezone: str = "auto",
        forecast_days: int = 5,
    ) -> dict[str, Any]:
        """Fetch hourly weather forecast data."""

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(hourly_variables),
            "timezone": timezone,
            "forecast_days": forecast_days,
        }

        return self.client.get(
            self.weather_url,
            params=params,
        )

    def get_historical_weather(
        self,
        latitude: float,
        longitude: float,
        hourly_variables: list[str],
        start_date: str,
        end_date: str,
        timezone: str = "auto",
    ) -> dict[str, Any]:
        """Fetch historical hourly weather data."""

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(hourly_variables),
            "timezone": timezone,
            "start_date": start_date,
            "end_date": end_date,
        }

        return self.client.get(
            self.historical_weather_url,
            params=params,
        )