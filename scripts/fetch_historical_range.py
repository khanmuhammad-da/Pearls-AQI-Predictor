import argparse
from pathlib import Path

import yaml

from src.data.historical import (
    collect_historical_data,
)
from src.data.ingestion import save_raw_data
from src.data.open_meteo import OpenMeteoClient
from src.data.validation import (
    generate_quality_report,
)


def load_config():
    """Load project configuration."""

    config_path = Path(
        "config/config.yaml"
    )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Collect historical AQI and weather data."
        )
    )

    parser.add_argument(
        "--city",
        required=True,
    )

    parser.add_argument(
        "--start-date",
        required=True,
    )

    parser.add_argument(
        "--end-date",
        required=True,
    )

    args = parser.parse_args()

    config = load_config()

    api_config = config[
        "api"
    ][
        "open_meteo"
    ]

    client = OpenMeteoClient(
        geocoding_url=api_config[
            "geocoding_url"
        ],
        weather_url=api_config[
            "weather_url"
        ],
        air_quality_url=api_config[
            "air_quality_url"
        ],
        historical_weather_url=api_config[
            "historical_weather_url"
        ],
    )

    df = collect_historical_data(
        client=client,
        city=args.city,
        air_quality_variables=api_config[
            "air_quality_variables"
        ],
        weather_variables=api_config[
            "weather_variables"
        ],
        start_date=args.start_date,
        end_date=args.end_date,
        timezone=api_config[
            "timezone"
        ],
    )

    output_path = (
        Path(
            config["data"]["raw_dir"]
        )
        / (
            f"{args.city.lower().replace(' ', '_')}"
            "_historical.csv"
        )
    )

    save_raw_data(
        df=df,
        output_path=output_path,
    )

    quality_report = (
        generate_quality_report(df)
    )

    print()
    print("=" * 60)
    print(
        "FINAL HISTORICAL DATASET"
    )
    print("=" * 60)

    print(
        f"Rows:       {len(df):,}"
    )

    print(
        f"Columns:    {len(df.columns):,}"
    )

    print(
        f"Start:      {df['timestamp'].min()}"
    )

    print(
        f"End:        {df['timestamp'].max()}"
    )

    print()
    print("Missing values:")
    print(
        quality_report[
            quality_report[
                "missing_count"
            ] > 0
        ]
    )


if __name__ == "__main__":
    main()