from pathlib import Path

import pandas as pd


def load_dataset(
    path: str | Path,
) -> pd.DataFrame:
    """Load the raw AQI dataset."""

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    return df


def basic_profile(
    df: pd.DataFrame,
) -> None:
    """Print basic dataset information."""

    print("=" * 70)
    print("AQI DATASET PROFILE")
    print("=" * 70)

    print()
    print("Shape")
    print("-" * 70)

    print(f"Rows:       {len(df):,}")
    print(f"Columns:    {len(df.columns):,}")

    print()
    print("Date Range")
    print("-" * 70)

    print(f"Start:      {df['timestamp'].min()}")
    print(f"End:        {df['timestamp'].max()}")

    print()
    print("Data Types")
    print("-" * 70)

    print(df.dtypes)

    print()
    print("Missing Values")
    print("-" * 70)

    missing = (
        df.isna()
        .sum()
        .sort_values(
            ascending=False
        )
    )

    missing = missing[
        missing > 0
    ]

    if missing.empty:
        print("No missing values.")
    else:
        print(missing)

    print()
    print("Duplicate Rows")
    print("-" * 70)

    print(
        f"Duplicate rows: "
        f"{df.duplicated().sum()}"
    )

    print()
    print("Duplicate Timestamps")
    print("-" * 70)

    print(
        f"Duplicate timestamps: "
        f"{df['timestamp'].duplicated().sum()}"
    )


def check_hourly_frequency(
    df: pd.DataFrame,
) -> None:
    """Check timestamp continuity."""

    print()
    print("Hourly Frequency Check")
    print("-" * 70)

    timestamps = (
        df["timestamp"]
        .sort_values()
    )

    gaps = (
        timestamps
        .diff()
        .dropna()
    )

    print(
        gaps.value_counts()
        .sort_index()
    )


def numeric_summary(
    df: pd.DataFrame,
) -> None:
    """Display descriptive statistics."""

    print()
    print("Numeric Summary")
    print("-" * 70)

    print(
        df.describe()
        .T
        .round(3)
    )


def target_summary(
    df: pd.DataFrame,
) -> None:
    """Display AQI target statistics."""

    print()
    print("AQI TARGET SUMMARY")
    print("-" * 70)

    for column in [
        "european_aqi",
        "us_aqi",
    ]:

        if column not in df.columns:
            continue

        print()
        print(column)

        print(
            df[column]
            .describe()
            .round(3)
        )


def pollutant_summary(
    df: pd.DataFrame,
) -> None:
    """Display pollutant statistics."""

    pollutants = [
        "pm2_5",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
    ]

    available = [
        column
        for column in pollutants
        if column in df.columns
    ]

    print()
    print("POLLUTANT SUMMARY")
    print("-" * 70)

    print(
        df[available]
        .describe()
        .T
        .round(3)
    )


def main():

    data_path = (
        "data/raw/lahore_historical.csv"
    )

    df = load_dataset(
        data_path
    )

    basic_profile(df)

    check_hourly_frequency(df)

    numeric_summary(df)

    target_summary(df)

    pollutant_summary(df)


if __name__ == "__main__":
    main()