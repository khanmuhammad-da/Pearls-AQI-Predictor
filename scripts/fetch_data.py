import argparse
from pathlib import Path

import yaml

from src.data.ingestion import (
    build_dataset,
    save_raw_data,
)
from src.data.open_meteo import OpenMeteoClient
from src.data.validation import generate_quality_report


def load_config():
    """Load project configuration."""

    config_path = Path("config/config.yaml")

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def main():

    parser = argparse.ArgumentParser(
        description="Fetch AQI and weather data."
    )

    parser.add_argument(
        "--city",
        required=True,
        help="City name to fetch data for.",
    )

    parser.add_argument(
        "--forecast-days",
        type=int,
        default=5,
        help="Number of forecast days.",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config()

    api_config = config["api"]["open_meteo"]

    # Create API client
    client = OpenMeteoClient(
        geocoding_url=api_config["geocoding_url"],
        weather_url=api_config["weather_url"],
        air_quality_url=api_config["air_quality_url"],
        historical_weather_url=api_config["historical_weather_url"],
    )

    # Fetch and build dataset
    df = build_dataset(
        client=client,
        city=args.city,
        air_quality_variables=api_config[
            "air_quality_variables"
        ],
        weather_variables=api_config[
            "weather_variables"
        ],
        timezone=api_config["timezone"],
        forecast_days=args.forecast_days,
    )

    # Output path
    output_path = (
        Path(config["data"]["raw_dir"])
        / f"{args.city.lower().replace(' ', '_')}_raw.csv"
    )

    # Save raw dataset
    save_raw_data(
        df=df,
        output_path=output_path,
    )

    # Generate quality report
    quality_report = generate_quality_report(df)

    print("\nDataset summary")
    print("=" * 60)

    print(f"Rows:       {len(df):,}")
    print(f"Columns:    {len(df.columns):,}")

    print(
        f"Start:      {df['timestamp'].min()}"
    )

    print(
        f"End:        {df['timestamp'].max()}"
    )

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData quality report")
    print("=" * 60)

    print(quality_report)


if __name__ == "__main__":
    main()