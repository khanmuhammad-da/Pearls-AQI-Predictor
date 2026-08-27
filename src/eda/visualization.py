from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# Configuration
# ============================================================

DATA_PATH = Path(
    "data/raw/lahore_historical.csv"
)

OUTPUT_DIR = Path(
    "data/processed/eda"
)


POLLUTANTS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]


WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]


# ============================================================
# Data Loading
# ============================================================

def load_dataset(
    path: str | Path,
) -> pd.DataFrame:
    """
    Load the historical AQI dataset.

    Parameters
    ----------
    path : str or Path
        Path to the CSV dataset.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    return df


# ============================================================
# Utility
# ============================================================

def prepare_output_directory(
    output_dir: str | Path,
) -> Path:
    """
    Create the output directory if it does not exist.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


# ============================================================
# 1. AQI Time Series
# ============================================================

def plot_aqi_timeseries(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot European AQI over time.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    plt.figure(
        figsize=(14, 6)
    )

    plt.plot(
        df["timestamp"],
        df["european_aqi"],
        linewidth=1,
    )

    plt.title(
        "Lahore European AQI Over Time"
    )

    plt.xlabel(
        "Timestamp"
    )

    plt.ylabel(
        "European AQI"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "aqi_timeseries.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 2. AQI Distribution
# ============================================================

def plot_aqi_distribution(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot the distribution of European AQI.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.hist(
        df["european_aqi"],
        bins=40,
    )

    plt.title(
        "European AQI Distribution"
    )

    plt.xlabel(
        "European AQI"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "aqi_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 3. Pollutant Distributions
# ============================================================

def plot_pollutant_distributions(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot individual distributions for all pollutants.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    available_pollutants = [
        column
        for column in POLLUTANTS
        if column in df.columns
    ]

    for pollutant in available_pollutants:

        plt.figure(
            figsize=(10, 6)
        )

        plt.hist(
            df[pollutant],
            bins=40,
        )

        plt.title(
            f"{pollutant} Distribution"
        )

        plt.xlabel(
            pollutant
        )

        plt.ylabel(
            "Frequency"
        )

        plt.grid(
            axis="y",
            alpha=0.3,
        )

        plt.tight_layout()

        plt.savefig(
            output_dir
            / f"{pollutant}_distribution.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close()


# ============================================================
# 4. AQI by Hour
# ============================================================

def plot_hourly_aqi_pattern(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot average European AQI by hour of day.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    temp = df.copy()

    temp["hour"] = (
        temp["timestamp"].dt.hour
    )

    hourly_aqi = (
        temp.groupby("hour")[
            "european_aqi"
        ]
        .mean()
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        hourly_aqi.index,
        hourly_aqi.values,
        marker="o",
    )

    plt.title(
        "Average European AQI by Hour of Day"
    )

    plt.xlabel(
        "Hour of Day"
    )

    plt.ylabel(
        "Average European AQI"
    )

    plt.xticks(
        range(24)
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "aqi_by_hour.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 5. AQI by Day of Week
# ============================================================

def plot_daily_aqi_pattern(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot average European AQI by day of week.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    temp = df.copy()

    temp["day_of_week"] = (
        temp["timestamp"].dt.dayofweek
    )

    daily_aqi = (
        temp.groupby("day_of_week")[
            "european_aqi"
        ]
        .mean()
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        daily_aqi.index,
        daily_aqi.values,
        marker="o",
    )

    plt.title(
        "Average European AQI by Day of Week"
    )

    plt.xlabel(
        "Day of Week"
    )

    plt.ylabel(
        "Average European AQI"
    )

    plt.xticks(
        range(7),
        [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ],
        rotation=20,
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "aqi_by_day_of_week.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 6. Correlation Matrix
# ============================================================

def plot_correlation_matrix(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """
    Plot a correlation matrix for numeric variables.
    """

    output_dir = prepare_output_directory(
        output_dir
    )

    numeric_df = df.select_dtypes(
        include="number"
    )

    correlation = (
        numeric_df.corr()
    )

    plt.figure(
        figsize=(14, 11)
    )

    plt.imshow(
        correlation,
        aspect="auto",
    )

    plt.colorbar(
        label="Correlation"
    )

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90,
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns,
    )

    plt.title(
        "Correlation Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "correlation_matrix.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 7. AQI Correlation Ranking
# ============================================================

def print_aqi_correlations(
    df: pd.DataFrame,
) -> None:
    """
    Print Pearson correlations between
    European AQI and numeric variables.
    """

    numeric_df = df.select_dtypes(
        include="number"
    )

    correlations = (
        numeric_df
        .corr()["european_aqi"]
        .drop("european_aqi")
        .sort_values(
            ascending=False
        )
    )

    print()
    print("=" * 70)
    print("CORRELATION WITH EUROPEAN AQI")
    print("=" * 70)

    print(
        correlations.round(4)
    )


# ============================================================
# 8. Print Dataset Information
# ============================================================

def print_eda_summary(
    df: pd.DataFrame,
) -> None:
    """
    Print a concise EDA summary.
    """

    print()
    print("=" * 70)
    print("EDA SUMMARY")
    print("=" * 70)

    print()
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

    print(
        f"Missing:    {df.isna().sum().sum():,}"
    )

    print(
        f"Duplicates: {df.duplicated().sum():,}"
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AQI EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    print()
    print(
        f"Loading dataset: {DATA_PATH}"
    )

    df = load_dataset(
        DATA_PATH
    )

    print_eda_summary(
        df
    )

    print()
    print("Generating AQI time-series plot...")

    plot_aqi_timeseries(
        df,
        OUTPUT_DIR,
    )

    print(
        "Generating AQI distribution..."
    )

    plot_aqi_distribution(
        df,
        OUTPUT_DIR,
    )

    print(
        "Generating pollutant distributions..."
    )

    plot_pollutant_distributions(
        df,
        OUTPUT_DIR,
    )

    print(
        "Generating hourly AQI pattern..."
    )

    plot_hourly_aqi_pattern(
        df,
        OUTPUT_DIR,
    )

    print(
        "Generating day-of-week AQI pattern..."
    )

    plot_daily_aqi_pattern(
        df,
        OUTPUT_DIR,
    )

    print(
        "Generating correlation matrix..."
    )

    plot_correlation_matrix(
        df,
        OUTPUT_DIR,
    )

    print_aqi_correlations(
        df
    )

    print()
    print("=" * 70)
    print("EDA COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Plots saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()