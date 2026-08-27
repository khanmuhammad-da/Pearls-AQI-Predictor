from pathlib import Path

import pandas as pd

from src.data.open_meteo import OpenMeteoClient
from src.data.validation import validate_dataframe


def build_dataset(
    client: OpenMeteoClient,
    city: str,
    air_quality_variables: list[str],
    weather_variables: list[str],
    timezone: str = "auto",
    forecast_days: int = 5,
) -> pd.DataFrame:
    """
    Fetch and combine weather and air-quality data
    for a city.
    """

    location = client.geocode_city(city)

    latitude = location["latitude"]
    longitude = location["longitude"]

    print(
        f"Location found: {location['name']}, "
        f"{location.get('country')}"
    )

    print(
        f"Coordinates: "
        f"{latitude}, {longitude}"
    )

    print("Fetching air-quality data...")

    air_quality = client.get_air_quality(
        latitude=latitude,
        longitude=longitude,
        hourly_variables=air_quality_variables,
        timezone=timezone,
        forecast_days=forecast_days,
    )

    print("Fetching weather data...")

    weather = client.get_weather(
        latitude=latitude,
        longitude=longitude,
        hourly_variables=weather_variables,
        timezone=timezone,
        forecast_days=forecast_days,
    )

    air_df = pd.DataFrame(
        air_quality["hourly"]
    )

    weather_df = pd.DataFrame(
        weather["hourly"]
    )

    air_df["timestamp"] = pd.to_datetime(
        air_df["time"]
    )

    weather_df["timestamp"] = pd.to_datetime(
        weather_df["time"]
    )

    air_df = air_df.drop(
        columns=["time"]
    )

    weather_df = weather_df.drop(
        columns=["time"]
    )

    df = pd.merge(
        air_df,
        weather_df,
        on="timestamp",
        how="inner",
    )

    df["city"] = location["name"]
    df["country"] = location.get("country")
    df["latitude"] = latitude
    df["longitude"] = longitude

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    validate_dataframe(df)

    return df

def build_historical_dataset(
    client: OpenMeteoClient,
    city: str,
    air_quality_variables: list[str],
    weather_variables: list[str],
    start_date: str,
    end_date: str,
    timezone: str = "auto",
) -> pd.DataFrame:
    """
    Fetch and combine historical weather and
    air-quality data for a city.
    """

    location = client.geocode_city(city)

    latitude = location["latitude"]
    longitude = location["longitude"]

    print(
        f"Location found: {location['name']}, "
        f"{location.get('country')}"
    )

    print(
        f"Coordinates: "
        f"{latitude}, {longitude}"
    )

    print(
        f"Historical period: "
        f"{start_date} → {end_date}"
    )

    print(
        "Fetching historical air-quality data..."
    )

    air_quality = client.get_historical_air_quality(
        latitude=latitude,
        longitude=longitude,
        hourly_variables=air_quality_variables,
        start_date=start_date,
        end_date=end_date,
        timezone=timezone,
    )

    print(
        "Fetching historical weather data..."
    )

    weather = client.get_historical_weather(
        latitude=latitude,
        longitude=longitude,
        hourly_variables=weather_variables,
        start_date=start_date,
        end_date=end_date,
        timezone=timezone,
    )

    air_df = pd.DataFrame(
        air_quality["hourly"]
    )

    weather_df = pd.DataFrame(
        weather["hourly"]
    )

    air_df["timestamp"] = pd.to_datetime(
        air_df["time"]
    )

    weather_df["timestamp"] = pd.to_datetime(
        weather_df["time"]
    )

    air_df = air_df.drop(
        columns=["time"]
    )

    weather_df = weather_df.drop(
        columns=["time"]
    )

    df = pd.merge(
        air_df,
        weather_df,
        on="timestamp",
        how="inner",
    )

    df["city"] = location["name"]
    df["country"] = location.get("country")
    df["latitude"] = latitude
    df["longitude"] = longitude

    df = (
        df
        .sort_values("timestamp")
        .drop_duplicates(
            subset=["timestamp"]
        )
        .reset_index(drop=True)
    )

    validate_dataframe(df)

    return df

def save_raw_data(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Save raw ingested data to CSV."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Raw data saved to: {output_path}"
    )