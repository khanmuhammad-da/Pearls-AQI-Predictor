import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "european_aqi",
    "us_aqi",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]


def validate_columns(df: pd.DataFrame) -> None:
    """Validate that all required columns exist."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def validate_timestamp(df: pd.DataFrame) -> None:
    """Validate timestamp quality."""

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        raise TypeError(
            "timestamp column must be datetime."
        )

    if df["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected."
        )

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError(
            "Timestamps are not sorted chronologically."
        )


def validate_numeric_columns(df: pd.DataFrame) -> None:
    """Validate that measurement columns are numeric."""

    numeric_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column != "timestamp"
    ]

    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"Column '{column}' must be numeric."
            )


def validate_dataframe(df: pd.DataFrame) -> None:
    """Run all dataframe validation checks."""

    if df.empty:
        raise ValueError(
            "Dataframe is empty."
        )

    validate_columns(df)
    validate_timestamp(df)
    validate_numeric_columns(df)
def generate_quality_report(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a basic data-quality report."""

    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_percentage": (
                df.isna().mean() * 100
            ).round(2),
            "unique_values": df.nunique(),
        }
    )

    return report