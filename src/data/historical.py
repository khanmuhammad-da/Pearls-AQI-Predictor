from datetime import date, timedelta

import pandas as pd

from src.data.ingestion import build_historical_dataset
from src.data.open_meteo import OpenMeteoClient


def generate_month_ranges(
    start_date: str,
    end_date: str,
):
    """
    Generate monthly date ranges between start_date
    and end_date.
    """

    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)

    current = start

    while current <= end:
        if current.month == 12:
            next_month = date(
                current.year + 1,
                1,
                1,
            )
        else:
            next_month = date(
                current.year,
                current.month + 1,
                1,
            )

        month_end = next_month - timedelta(
            days=1
        )

        chunk_end = min(
            month_end,
            end,
        )

        yield (
            current.isoformat(),
            chunk_end.isoformat(),
        )

        current = next_month


def collect_historical_data(
    client: OpenMeteoClient,
    city: str,
    air_quality_variables: list[str],
    weather_variables: list[str],
    start_date: str,
    end_date: str,
    timezone: str = "auto",
) -> pd.DataFrame:
    """
    Collect historical data month-by-month and
    combine into one dataframe.
    """

    datasets = []

    date_ranges = list(
        generate_month_ranges(
            start_date=start_date,
            end_date=end_date,
        )
    )

    print(
        f"Historical chunks: {len(date_ranges)}"
    )

    for index, (
        chunk_start,
        chunk_end,
    ) in enumerate(
        date_ranges,
        start=1,
    ):

        print()
        print("=" * 60)

        print(
            f"Chunk {index}/{len(date_ranges)}"
        )

        print(
            f"Period: "
            f"{chunk_start} → {chunk_end}"
        )

        df = build_historical_dataset(
            client=client,
            city=city,
            air_quality_variables=(
                air_quality_variables
            ),
            weather_variables=(
                weather_variables
            ),
            start_date=chunk_start,
            end_date=chunk_end,
            timezone=timezone,
        )

        print(
            f"Rows collected: {len(df):,}"
        )

        datasets.append(df)

    if not datasets:
        raise ValueError(
            "No historical datasets were collected."
        )

    combined = pd.concat(
        datasets,
        ignore_index=True,
    )

    combined = (
        combined
        .drop_duplicates(
            subset=["timestamp"]
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return combined