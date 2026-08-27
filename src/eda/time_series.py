"""
Temporal analysis for Lahore AQI forecasting.

This module analyzes:
    1. AQI time series
    2. AQI autocorrelation
    3. Lag correlations
    4. Hourly patterns
    5. Weekly patterns
    6. Rolling statistics
    7. AQI volatility

Input:
    data/raw/lahore_historical.csv

Output:
    data/processed/eda/time_series/

Author:
    Muhammad Khan
"""


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "data/raw/lahore_historical.csv"
)

OUTPUT_DIR = Path(
    "data/processed/eda/time_series"
)

TARGET = "european_aqi"
TIMESTAMP = "timestamp"


# Lags that are particularly relevant for hourly AQI forecasting.
LAGS = [
    1,
    2,
    3,
    6,
    12,
    18,
    24,
    36,
    48,
    72,
    96,
    120,
    144,
    168,
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def load_data() -> pd.DataFrame:
    """
    Load and prepare the historical AQI dataset.
    """

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=[TIMESTAMP],
    )

    required_columns = [
        TIMESTAMP,
        TARGET,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns are missing: "
            f"{missing_columns}"
        )

    df = (
        df[
            required_columns
        ]
        .dropna(subset=[TARGET])
        .sort_values(TIMESTAMP)
        .reset_index(drop=True)
    )

    return df


def ensure_output_directory() -> None:
    """
    Create output directory if it does not exist.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 1. BASIC TEMPORAL INFORMATION
# ============================================================

def print_temporal_information(
    df: pd.DataFrame,
) -> None:
    """
    Print basic temporal information about the dataset.
    """

    print("=" * 70)
    print("TEMPORAL DATASET INFORMATION")
    print("=" * 70)

    print()

    print("Rows:")
    print("-" * 70)
    print(len(df))

    print()

    print("Start:")
    print("-" * 70)
    print(df[TIMESTAMP].min())

    print()

    print("End:")
    print("-" * 70)
    print(df[TIMESTAMP].max())

    print()

    print("Duration:")
    print("-" * 70)

    duration = (
        df[TIMESTAMP].max()
        - df[TIMESTAMP].min()
    )

    print(duration)

    print()

    print("Expected hourly observations:")
    print("-" * 70)

    expected_hours = int(
        duration.total_seconds() / 3600
    ) + 1

    print(expected_hours)

    print()

    print("Actual observations:")
    print("-" * 70)

    print(len(df))

    print()

    if expected_hours == len(df):
        print("Frequency check: PASS")
    else:
        print(
            "Frequency check: WARNING - "
            "expected observations do not match actual observations."
        )

    print()


# ============================================================
# 2. AQI TIME SERIES
# ============================================================

def plot_aqi_time_series(
    df: pd.DataFrame,
) -> None:
    """
    Plot the complete AQI time series.
    """

    plt.figure(
        figsize=(14, 6)
    )

    plt.plot(
        df[TIMESTAMP],
        df[TARGET],
        linewidth=1,
    )

    plt.title(
        "European AQI Time Series"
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

    output_path = (
        OUTPUT_DIR
        / "aqi_time_series.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 3. LAG CORRELATION
# ============================================================

def calculate_lag_correlations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate correlation between current AQI
    and historical AQI values.

    Example:

        lag_1:
            AQI(t) vs AQI(t-1)

        lag_24:
            AQI(t) vs AQI(t-24)

        lag_168:
            AQI(t) vs AQI(t-168)

    Since the data is hourly:

        1   = previous hour
        3   = previous 3 hours
        6   = previous 6 hours
        12  = previous 12 hours
        24  = previous day
        48  = previous 2 days
        168 = previous 7 days
    """

    results = []

    for lag in LAGS:

        lagged_target = df[TARGET].shift(lag)

        valid = pd.concat(
            [
                df[TARGET],
                lagged_target,
            ],
            axis=1,
        ).dropna()

        correlation = valid.iloc[:, 0].corr(
            valid.iloc[:, 1]
        )

        results.append(
            {
                "lag_hours": lag,
                "lag_days": lag / 24,
                "correlation": correlation,
                "absolute_correlation": abs(
                    correlation
                ),
                "samples": len(valid),
            }
        )

    result_df = pd.DataFrame(
        results
    )

    return result_df


def save_lag_correlations(
    lag_df: pd.DataFrame,
) -> None:
    """
    Save lag correlation results to CSV.
    """

    output_path = (
        OUTPUT_DIR
        / "lag_correlations.csv"
    )

    lag_df.to_csv(
        output_path,
        index=False,
    )


def print_lag_correlations(
    lag_df: pd.DataFrame,
) -> None:
    """
    Print lag correlation results.
    """

    print("=" * 70)
    print("AQI LAG CORRELATION")
    print("=" * 70)

    print()

    print(
        lag_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()


# ============================================================
# 4. LAG CORRELATION PLOT
# ============================================================

def plot_lag_correlations(
    lag_df: pd.DataFrame,
) -> None:
    """
    Plot correlation between AQI and historical AQI.
    """

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        lag_df["lag_hours"],
        lag_df["correlation"],
        marker="o",
        linewidth=2,
    )

    plt.axhline(
        y=0,
        linewidth=1,
    )

    plt.axvline(
        x=24,
        linestyle="--",
        linewidth=1,
        label="24 hours",
    )

    plt.axvline(
        x=168,
        linestyle="--",
        linewidth=1,
        label="168 hours",
    )

    plt.title(
        "AQI Autocorrelation at Selected Lags"
    )

    plt.xlabel(
        "Lag (hours)"
    )

    plt.ylabel(
        "Correlation with Current AQI"
    )

    plt.xticks(
        lag_df["lag_hours"]
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "aqi_lag_correlations.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 5. HOURLY AQI PATTERN
# ============================================================

def calculate_hourly_pattern(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate AQI statistics by hour of day.
    """

    temp = df.copy()

    temp["hour"] = (
        temp[TIMESTAMP]
        .dt.hour
    )

    hourly = (
        temp.groupby("hour")[TARGET]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
        .reset_index()
    )

    return hourly


def save_hourly_pattern(
    hourly: pd.DataFrame,
) -> None:
    """
    Save hourly AQI statistics.
    """

    output_path = (
        OUTPUT_DIR
        / "aqi_hourly_statistics.csv"
    )

    hourly.to_csv(
        output_path,
        index=False,
    )


def plot_hourly_pattern(
    hourly: pd.DataFrame,
) -> None:
    """
    Plot average AQI by hour.
    """

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        hourly["hour"],
        hourly["mean"],
        marker="o",
        linewidth=2,
    )

    plt.title(
        "Average European AQI by Hour of Day"
    )

    plt.xlabel(
        "Hour of Day"
    )

    plt.ylabel(
        "Mean European AQI"
    )

    plt.xticks(
        range(0, 24)
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "aqi_by_hour.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 6. DAY-OF-WEEK PATTERN
# ============================================================

def calculate_weekly_pattern(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate AQI statistics by day of week.
    """

    temp = df.copy()

    temp["day_of_week"] = (
        temp[TIMESTAMP]
        .dt.dayofweek
    )

    temp["day_name"] = (
        temp[TIMESTAMP]
        .dt.day_name()
    )

    weekly = (
        temp.groupby(
            [
                "day_of_week",
                "day_name",
            ]
        )[TARGET]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
        .reset_index()
        .sort_values(
            "day_of_week"
        )
    )

    return weekly


def save_weekly_pattern(
    weekly: pd.DataFrame,
) -> None:
    """
    Save day-of-week statistics.
    """

    output_path = (
        OUTPUT_DIR
        / "aqi_weekly_statistics.csv"
    )

    weekly.to_csv(
        output_path,
        index=False,
    )


def plot_weekly_pattern(
    weekly: pd.DataFrame,
) -> None:
    """
    Plot average AQI by day of week.
    """

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        weekly["day_name"],
        weekly["mean"],
        marker="o",
        linewidth=2,
    )

    plt.title(
        "Average European AQI by Day of Week"
    )

    plt.xlabel(
        "Day of Week"
    )

    plt.ylabel(
        "Mean European AQI"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "aqi_by_day_of_week.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 7. ROLLING STATISTICS
# ============================================================

def calculate_rolling_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate rolling AQI statistics.

    Windows:

        6 hours
        12 hours
        24 hours
        48 hours
        72 hours
        168 hours = 7 days
    """

    temp = df.copy()

    temp["aqi_rolling_mean_6h"] = (
        temp[TARGET]
        .rolling(window=6)
        .mean()
    )

    temp["aqi_rolling_std_6h"] = (
        temp[TARGET]
        .rolling(window=6)
        .std()
    )

    temp["aqi_rolling_mean_12h"] = (
        temp[TARGET]
        .rolling(window=12)
        .mean()
    )

    temp["aqi_rolling_std_12h"] = (
        temp[TARGET]
        .rolling(window=12)
        .std()
    )

    temp["aqi_rolling_mean_24h"] = (
        temp[TARGET]
        .rolling(window=24)
        .mean()
    )

    temp["aqi_rolling_std_24h"] = (
        temp[TARGET]
        .rolling(window=24)
        .std()
    )

    temp["aqi_rolling_mean_48h"] = (
        temp[TARGET]
        .rolling(window=48)
        .mean()
    )

    temp["aqi_rolling_mean_72h"] = (
        temp[TARGET]
        .rolling(window=72)
        .mean()
    )

    temp["aqi_rolling_mean_168h"] = (
        temp[TARGET]
        .rolling(window=168)
        .mean()
    )

    temp["aqi_rolling_std_168h"] = (
        temp[TARGET]
        .rolling(window=168)
        .std()
    )

    return temp


def plot_rolling_statistics(
    rolling_df: pd.DataFrame,
) -> None:
    """
    Plot AQI together with rolling averages.
    """

    plt.figure(
        figsize=(14, 7)
    )

    plt.plot(
        rolling_df[TIMESTAMP],
        rolling_df[TARGET],
        linewidth=0.8,
        alpha=0.5,
        label="Hourly AQI",
    )

    plt.plot(
        rolling_df[TIMESTAMP],
        rolling_df["aqi_rolling_mean_24h"],
        linewidth=2,
        label="24h Rolling Mean",
    )

    plt.plot(
        rolling_df[TIMESTAMP],
        rolling_df["aqi_rolling_mean_168h"],
        linewidth=2,
        label="7d Rolling Mean",
    )

    plt.title(
        "AQI Rolling Statistics"
    )

    plt.xlabel(
        "Timestamp"
    )

    plt.ylabel(
        "European AQI"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "aqi_rolling_statistics.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 8. AQI CHANGE / VOLATILITY
# ============================================================

def calculate_aqi_changes(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate hourly AQI changes and volatility.
    """

    temp = df.copy()

    temp["aqi_change_1h"] = (
        temp[TARGET]
        .diff(1)
    )

    temp["aqi_change_3h"] = (
        temp[TARGET]
        .diff(3)
    )

    temp["aqi_change_6h"] = (
        temp[TARGET]
        .diff(6)
    )

    temp["aqi_change_24h"] = (
        temp[TARGET]
        .diff(24)
    )

    temp["aqi_absolute_change_1h"] = (
        temp["aqi_change_1h"]
        .abs()
    )

    temp["aqi_volatility_24h"] = (
        temp["aqi_change_1h"]
        .rolling(24)
        .std()
    )

    return temp


def print_volatility_statistics(
    change_df: pd.DataFrame,
) -> None:
    """
    Print AQI change and volatility statistics.
    """

    print("=" * 70)
    print("AQI CHANGE / VOLATILITY")
    print("=" * 70)

    print()

    columns = [
        "aqi_change_1h",
        "aqi_change_3h",
        "aqi_change_6h",
        "aqi_change_24h",
        "aqi_absolute_change_1h",
        "aqi_volatility_24h",
    ]

    print(
        change_df[columns]
        .describe()
        .round(3)
        .to_string()
    )

    print()


# ============================================================
# 9. AUTOCORRELATION TABLE
# ============================================================

def calculate_extended_autocorrelation(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate autocorrelation for every lag
    from 1 hour through 168 hours.
    """

    records = []

    series = df[TARGET]

    for lag in range(1, 169):

        correlation = (
            series.autocorr(
                lag=lag
            )
        )

        records.append(
            {
                "lag_hours": lag,
                "lag_days": lag / 24,
                "autocorrelation": correlation,
            }
        )

    result = pd.DataFrame(
        records
    )

    return result


def save_extended_autocorrelation(
    autocorr_df: pd.DataFrame,
) -> None:
    """
    Save full autocorrelation table.
    """

    output_path = (
        OUTPUT_DIR
        / "aqi_autocorrelation_1_to_168h.csv"
    )

    autocorr_df.to_csv(
        output_path,
        index=False,
    )


def plot_extended_autocorrelation(
    autocorr_df: pd.DataFrame,
) -> None:
    """
    Plot AQI autocorrelation from 1 to 168 hours.
    """

    plt.figure(
        figsize=(14, 6)
    )

    plt.plot(
        autocorr_df["lag_hours"],
        autocorr_df["autocorrelation"],
        linewidth=1.5,
    )

    plt.axhline(
        y=0,
        linewidth=1,
    )

    plt.axvline(
        x=24,
        linestyle="--",
        linewidth=1,
        label="24h",
    )

    plt.axvline(
        x=168,
        linestyle="--",
        linewidth=1,
        label="168h",
    )

    plt.title(
        "European AQI Autocorrelation: 1–168 Hours"
    )

    plt.xlabel(
        "Lag (hours)"
    )

    plt.ylabel(
        "Autocorrelation"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "aqi_autocorrelation_1_168h.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 10. DAILY AQI STATISTICS
# ============================================================

def calculate_daily_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate daily AQI statistics.
    """

    temp = df.copy()

    temp["date"] = (
        temp[TIMESTAMP]
        .dt.date
    )

    daily = (
        temp.groupby("date")[TARGET]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
        .reset_index()
    )

    return daily


def save_daily_statistics(
    daily: pd.DataFrame,
) -> None:
    """
    Save daily AQI statistics.
    """

    output_path = (
        OUTPUT_DIR
        / "aqi_daily_statistics.csv"
    )

    daily.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# 11. DAILY AQI PLOT
# ============================================================

def plot_daily_aqi(
    daily: pd.DataFrame,
) -> None:
    """
    Plot daily average AQI.
    """

    plt.figure(
        figsize=(14, 6)
    )

    plt.plot(
        pd.to_datetime(daily["date"]),
        daily["mean"],
        marker="o",
        linewidth=1.5,
    )

    plt.title(
        "Daily Average European AQI"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Average European AQI"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "daily_average_aqi.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 12. SUMMARY
# ============================================================

def print_summary(
    lag_df: pd.DataFrame,
) -> None:
    """
    Print the most important temporal findings.
    """

    print("=" * 70)
    print("TEMPORAL ANALYSIS SUMMARY")
    print("=" * 70)

    print()

    strongest = (
        lag_df
        .sort_values(
            "absolute_correlation",
            ascending=False,
        )
        .iloc[0]
    )

    print(
        "Strongest selected lag:"
    )

    print(
        f"  {int(strongest['lag_hours'])} hours "
        f"({strongest['lag_days']:.2f} days)"
    )

    print(
        f"  Correlation: "
        f"{strongest['correlation']:.4f}"
    )

    print()

    important_lags = (
        lag_df[
            lag_df["lag_hours"].isin(
                [1, 3, 6, 12, 24, 48, 72, 168]
            )
        ]
    )

    print(
        "Important forecasting lags:"
    )

    print()

    print(
        important_lags[
            [
                "lag_hours",
                "lag_days",
                "correlation",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print()


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> None:
    """
    Execute the complete temporal EDA pipeline.
    """

    print()
    print("=" * 70)
    print("AQI TEMPORAL ANALYSIS")
    print("=" * 70)
    print()

    ensure_output_directory()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = load_data()

    print_temporal_information(
        df
    )

    # --------------------------------------------------------
    # AQI time series
    # --------------------------------------------------------

    print(
        "Generating AQI time-series plot..."
    )

    plot_aqi_time_series(
        df
    )

    # --------------------------------------------------------
    # Lag correlations
    # --------------------------------------------------------

    print(
        "Calculating selected lag correlations..."
    )

    lag_df = calculate_lag_correlations(
        df
    )

    print_lag_correlations(
        lag_df
    )

    save_lag_correlations(
        lag_df
    )

    plot_lag_correlations(
        lag_df
    )

    # --------------------------------------------------------
    # Hourly pattern
    # --------------------------------------------------------

    print(
        "Analyzing hourly AQI pattern..."
    )

    hourly = calculate_hourly_pattern(
        df
    )

    save_hourly_pattern(
        hourly
    )

    plot_hourly_pattern(
        hourly
    )

    # --------------------------------------------------------
    # Weekly pattern
    # --------------------------------------------------------

    print(
        "Analyzing day-of-week AQI pattern..."
    )

    weekly = calculate_weekly_pattern(
        df
    )

    save_weekly_pattern(
        weekly
    )

    plot_weekly_pattern(
        weekly
    )

    # --------------------------------------------------------
    # Rolling statistics
    # --------------------------------------------------------

    print(
        "Calculating rolling AQI statistics..."
    )

    rolling_df = calculate_rolling_statistics(
        df
    )

    plot_rolling_statistics(
        rolling_df
    )

    # --------------------------------------------------------
    # AQI changes / volatility
    # --------------------------------------------------------

    print(
        "Calculating AQI volatility..."
    )

    change_df = calculate_aqi_changes(
        df
    )

    print_volatility_statistics(
        change_df
    )

    # --------------------------------------------------------
    # Extended autocorrelation
    # --------------------------------------------------------

    print(
        "Calculating autocorrelation from 1h to 168h..."
    )

    autocorr_df = (
        calculate_extended_autocorrelation(
            df
        )
    )

    save_extended_autocorrelation(
        autocorr_df
    )

    plot_extended_autocorrelation(
        autocorr_df
    )

    # --------------------------------------------------------
    # Daily statistics
    # --------------------------------------------------------

    print(
        "Calculating daily AQI statistics..."
    )

    daily = calculate_daily_statistics(
        df
    )

    save_daily_statistics(
        daily
    )

    plot_daily_aqi(
        daily
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_summary(
        lag_df
    )

    print("=" * 70)
    print("TEMPORAL ANALYSIS COMPLETED")
    print("=" * 70)

    print()

    print(
        f"Results saved to:\n{OUTPUT_DIR}"
    )

    print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()