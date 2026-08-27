from pathlib import Path

import pandas as pd


def main():

    file_path = Path("data/raw/lahore_raw.csv")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    print("=" * 70)
    print("AQI DATASET INSPECTION")
    print("=" * 70)

    print("\nShape")
    print("-" * 70)
    print(f"Rows:    {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]:,}")

    print("\nDate range")
    print("-" * 70)
    print(f"Start: {df['timestamp'].min()}")
    print(f"End:   {df['timestamp'].max()}")

    print("\nMissing values")
    print("-" * 70)

    missing = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    print(
        missing[missing > 0]
    )

    print("\nAQI statistics")
    print("-" * 70)

    print(
        df[
            ["european_aqi", "us_aqi"]
        ].describe()
    )

    print("\nPollutant statistics")
    print("-" * 70)

    pollutant_columns = [
        "pm2_5",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
    ]

    print(
        df[pollutant_columns].describe()
    )

    print("\nMissing-value timestamps")
    print("-" * 70)

    missing_pollution = df[
        df[pollutant_columns]
        .isna()
        .any(axis=1)
    ]

    print(
        missing_pollution[
            ["timestamp"] + pollutant_columns
        ].to_string(index=False)
    )

    print("\nHourly timestamp gaps")
    print("-" * 70)

    time_diff = (
        df["timestamp"]
        .sort_values()
        .diff()
        .value_counts()
    )

    print(time_diff)

    print("\nFirst 10 records")
    print("-" * 70)

    print(
        df.head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()