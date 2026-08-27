from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "european_aqi"


AQI_LAGS = [
    1,
    3,
    6,
    12,
    24,
    48,
    72,
    168,
]


POLLUTANTS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]


POLLUTANT_LAGS = [
    1,
    3,
    24,
]


ROLLING_WINDOWS = [
    3,
    6,
    12,
    24,
]


WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]


def load_data(input_path: str | Path) -> pd.DataFrame:
    """
    Load the raw historical dataset.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    return df


def add_time_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create calendar and cyclical time features.
    """

    df = df.copy()

    df["hour"] = df["timestamp"].dt.hour

    df["day_of_week"] = (
        df["timestamp"].dt.dayofweek
    )

    df["day_of_month"] = (
        df["timestamp"].dt.day
    )

    df["month"] = (
        df["timestamp"].dt.month
    )

    df["day_of_year"] = (
        df["timestamp"].dt.dayofyear
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Hour-of-day cyclic encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Day-of-week cyclic encoding
    df["dow_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # Month cyclic encoding
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    return df


def add_aqi_lag_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create historical AQI lag features.

    All features use only information available
    before the current observation.
    """

    df = df.copy()

    for lag in AQI_LAGS:
        df[f"aqi_lag_{lag}h"] = (
            df[TARGET].shift(lag)
        )

    return df


def add_aqi_rolling_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create rolling AQI statistics using only
    historical observations.
    """

    df = df.copy()

    historical_aqi = df[TARGET].shift(1)

    for window in ROLLING_WINDOWS:

        df[f"aqi_rolling_mean_{window}h"] = (
            historical_aqi
            .rolling(window=window)
            .mean()
        )

        df[f"aqi_rolling_std_{window}h"] = (
            historical_aqi
            .rolling(window=window)
            .std()
        )

        df[f"aqi_rolling_min_{window}h"] = (
            historical_aqi
            .rolling(window=window)
            .min()
        )

        df[f"aqi_rolling_max_{window}h"] = (
            historical_aqi
            .rolling(window=window)
            .max()
        )

    return df


def add_aqi_change_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create historical AQI change features.
    """

    df = df.copy()

    for lag in [1, 3, 6, 24]:

        df[f"aqi_change_{lag}h"] = (
            df[TARGET]
            - df[TARGET].shift(lag)
        )

    return df


def add_pollutant_lag_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create historical pollutant lag features.
    """

    df = df.copy()

    for pollutant in POLLUTANTS:

        for lag in POLLUTANT_LAGS:

            column_name = (
                f"{pollutant}_lag_{lag}h"
            )

            df[column_name] = (
                df[pollutant].shift(lag)
            )

    return df


def add_weather_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Keep weather variables used as model inputs.
    """

    df = df.copy()

    available_weather = [
        column
        for column in WEATHER_FEATURES
        if column in df.columns
    ]

    if not available_weather:
        raise ValueError(
            "No weather features found in dataset."
        )

    return df


def build_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Complete feature-engineering pipeline.
    """

    print("Building time features...")
    df = add_time_features(df)

    print("Building AQI lag features...")
    df = add_aqi_lag_features(df)

    print("Building AQI rolling features...")
    df = add_aqi_rolling_features(df)

    print("Building AQI change features...")
    df = add_aqi_change_features(df)

    print("Building pollutant lag features...")
    df = add_pollutant_lag_features(df)

    print("Adding weather features...")
    df = add_weather_features(df)

    return df


def save_features(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save engineered features.
    """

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
        f"Features saved to: {output_path}"
    )


def main():

    input_path = (
        "data/raw/lahore_historical.csv"
    )

    output_path = (
        "data/processed/features.csv"
    )

    print("=" * 70)
    print("AQI FEATURE ENGINEERING")
    print("=" * 70)

    print("\nLoading dataset...")

    df = load_data(input_path)

    print(
        f"Original rows: {len(df)}"
    )

    print(
        f"Original columns: {len(df.columns)}"
    )

    df = build_features(df)

    print("\nFeature engineering completed.")

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print("\nFeature columns:")

    for column in df.columns:
        print(f"  {column}")

    save_features(
        df,
        output_path,
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()