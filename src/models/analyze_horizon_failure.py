"""
Multi-Horizon AQI Forecast Failure Analysis

Purpose
-------
Diagnose why the direct XGBoost models perform well at short horizons
but degrade at 24h and 72h.

This script DOES NOT:
    - retrain models
    - tune hyperparameters
    - modify datasets
    - use the test set for model selection

It analyses the already-generated prediction files.

Analyses:
    1. Overall model error
    2. Prediction vs actual distribution
    3. Forecast change vs actual change
    4. Rising vs falling AQI periods
    5. Error by AQI range
    6. Error by absolute AQI change
    7. Bias by AQI range
    8. Prediction range / clipping behaviour
    9. Worst errors
   10. Horizon comparison

Outputs:
    data/processed/models/error_analysis/
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "models"

OUTPUT_DIR = MODEL_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# CONFIGURATION
# ======================================================================

HORIZONS = {
    1: "xgboost_1h_predictions.csv",
    6: "xgboost_6h_predictions.csv",
    24: "xgboost_24h_predictions.csv",
    72: "xgboost_72h_predictions.csv",
}


# ======================================================================
# DISPLAY HELPERS
# ======================================================================

WIDTH = 70


def header(title):
    print()
    print("=" * WIDTH)
    print(title)
    print("=" * WIDTH)


def section(title):
    print()
    print("-" * WIDTH)
    print(title)
    print("-" * WIDTH)


# ======================================================================
# LOAD PREDICTIONS
# ======================================================================

def load_predictions(horizon):
    filename = HORIZONS[horizon]
    path = MODEL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required = [
        "timestamp",
        "target_timestamp",
        "actual_aqi",
        "predicted_aqi",
        "error",
        "absolute_error",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])

    numeric_columns = [
        "actual_aqi",
        "predicted_aqi",
        "error",
        "absolute_error",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "timestamp",
            "target_timestamp",
            "actual_aqi",
            "predicted_aqi",
        ]
    ).copy()

    return df


# ======================================================================
# AQI RANGE
# ======================================================================

def aqi_range(aqi):
    if aqi <= 50:
        return "0-50 Good"
    elif aqi <= 100:
        return "51-100 Moderate"
    elif aqi <= 150:
        return "101-150 Unhealthy for sensitive groups"
    elif aqi <= 200:
        return "151-200 Unhealthy"
    elif aqi <= 300:
        return "201-300 Very Unhealthy"
    else:
        return "301+ Hazardous"


# ======================================================================
# ERROR MAGNITUDE CATEGORY
# ======================================================================

def change_category(change):

    absolute_change = abs(change)

    if absolute_change <= 5:
        return "0-5 Stable"

    elif absolute_change <= 10:
        return "6-10 Small change"

    elif absolute_change <= 20:
        return "11-20 Moderate change"

    elif absolute_change <= 40:
        return "21-40 Large change"

    else:
        return "40+ Extreme change"


# ======================================================================
# PREPARE ANALYSIS DATA
# ======================================================================

def prepare_analysis(df):

    result = df.copy()

    # --------------------------------------------------------------
    # Prediction error
    # --------------------------------------------------------------

    result["error_calculated"] = (
        result["predicted_aqi"] - result["actual_aqi"]
    )

    result["absolute_error_calculated"] = (
        result["error_calculated"].abs()
    )

    # --------------------------------------------------------------
    # Target hour
    # --------------------------------------------------------------

    result["target_hour"] = (
        result["target_timestamp"].dt.hour
    )

    # --------------------------------------------------------------
    # Target date
    # --------------------------------------------------------------

    result["target_date"] = (
        result["target_timestamp"].dt.date
    )

    # --------------------------------------------------------------
    # Actual AQI range
    # --------------------------------------------------------------

    result["aqi_range"] = (
        result["actual_aqi"].apply(aqi_range)
    )

    # --------------------------------------------------------------
    # Reconstruct origin AQI
    #
    # For a horizon H, the prediction timestamp represents the
    # forecast origin.
    #
    # We reconstruct origin AQI by matching the target timestamp
    # of an earlier prediction with the current origin timestamp.
    # --------------------------------------------------------------

    lookup = result[
        [
            "target_timestamp",
            "actual_aqi",
        ]
    ].copy()

    lookup = lookup.rename(
        columns={
            "target_timestamp": "origin_lookup_timestamp",
            "actual_aqi": "origin_aqi",
        }
    )

    result = result.merge(
        lookup,
        left_on="timestamp",
        right_on="origin_lookup_timestamp",
        how="left",
    )

    result.drop(
        columns=["origin_lookup_timestamp"],
        inplace=True,
    )

    # --------------------------------------------------------------
    # Actual future change
    # --------------------------------------------------------------

    result["actual_change"] = (
        result["actual_aqi"] - result["origin_aqi"]
    )

    # --------------------------------------------------------------
    # Model forecast change
    #
    # Prediction minus current/origin AQI.
    # --------------------------------------------------------------

    result["predicted_change"] = (
        result["predicted_aqi"] - result["origin_aqi"]
    )

    # --------------------------------------------------------------
    # Change forecasting error
    # --------------------------------------------------------------

    result["change_error"] = (
        result["predicted_change"]
        - result["actual_change"]
    )

    # --------------------------------------------------------------
    # Direction
    # --------------------------------------------------------------

    result["actual_direction"] = np.select(
        [
            result["actual_change"] > 2,
            result["actual_change"] < -2,
        ],
        [
            "Rising",
            "Falling",
        ],
        default="Stable",
    )

    # --------------------------------------------------------------
    # Change magnitude
    # --------------------------------------------------------------

    result["change_category"] = (
        result["actual_change"]
        .apply(
            lambda x:
            change_category(x)
            if pd.notna(x)
            else "Unknown"
        )
    )

    # --------------------------------------------------------------
    # Month
    # --------------------------------------------------------------

    result["month"] = (
        result["target_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    return result


# ======================================================================
# METRICS
# ======================================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    bias = np.mean(error)

    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    if ss_tot == 0:
        r2 = np.nan
    else:
        r2 = 1 - (ss_res / ss_tot)

    return {
        "samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
    }


# ======================================================================
# OVERALL ANALYSIS
# ======================================================================

def overall_analysis(df, horizon):

    metrics = calculate_metrics(
        df["actual_aqi"],
        df["predicted_aqi"],
    )

    metrics["horizon"] = horizon

    return metrics


# ======================================================================
# ERROR BY AQI RANGE
# ======================================================================

def analyse_by_aqi_range(df):

    rows = []

    for name, group in df.groupby("aqi_range", sort=False):

        if len(group) == 0:
            continue

        metrics = calculate_metrics(
            group["actual_aqi"],
            group["predicted_aqi"],
        )

        metrics["aqi_range"] = name

        rows.append(metrics)

    return pd.DataFrame(rows)


# ======================================================================
# ERROR BY ACTUAL AQI CHANGE
# ======================================================================

def analyse_by_change(df):

    rows = []

    valid = df.dropna(subset=["actual_change"]).copy()

    for name, group in valid.groupby(
        "change_category",
        sort=False,
    ):

        metrics = calculate_metrics(
            group["actual_aqi"],
            group["predicted_aqi"],
        )

        metrics["change_category"] = name

        metrics["mean_actual_change"] = (
            group["actual_change"].mean()
        )

        metrics["mean_predicted_change"] = (
            group["predicted_change"].mean()
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ======================================================================
# ERROR BY DIRECTION
# ======================================================================

def analyse_by_direction(df):

    rows = []

    valid = df.dropna(subset=["actual_change"])

    for name, group in valid.groupby(
        "actual_direction",
        sort=False,
    ):

        metrics = calculate_metrics(
            group["actual_aqi"],
            group["predicted_aqi"],
        )

        metrics["direction"] = name

        metrics["mean_actual_change"] = (
            group["actual_change"].mean()
        )

        metrics["mean_predicted_change"] = (
            group["predicted_change"].mean()
        )

        rows.append(metrics)

    return pd.DataFrame(rows)


# ======================================================================
# ERROR BY TARGET HOUR
# ======================================================================

def analyse_by_hour(df):

    rows = []

    for hour, group in df.groupby("target_hour"):

        metrics = calculate_metrics(
            group["actual_aqi"],
            group["predicted_aqi"],
        )

        metrics["target_hour"] = int(hour)

        rows.append(metrics)

    return pd.DataFrame(rows)


# ======================================================================
# ERROR BY MONTH
# ======================================================================

def analyse_by_month(df):

    rows = []

    for month, group in df.groupby("month"):

        metrics = calculate_metrics(
            group["actual_aqi"],
            group["predicted_aqi"],
        )

        metrics["month"] = month

        rows.append(metrics)

    return pd.DataFrame(rows)


# ======================================================================
# PREDICTION DISTRIBUTION
# ======================================================================

def prediction_distribution(df, horizon):

    actual = df["actual_aqi"]
    predicted = df["predicted_aqi"]

    rows = [
        {
            "horizon": horizon,
            "actual_min": actual.min(),
            "actual_max": actual.max(),
            "actual_mean": actual.mean(),
            "actual_median": actual.median(),
            "actual_std": actual.std(),
            "predicted_min": predicted.min(),
            "predicted_max": predicted.max(),
            "predicted_mean": predicted.mean(),
            "predicted_median": predicted.median(),
            "predicted_std": predicted.std(),
        }
    ]

    return pd.DataFrame(rows)


# ======================================================================
# EXTREME ERRORS
# ======================================================================

def worst_errors(df, horizon, n=10):

    columns = [
        "timestamp",
        "target_timestamp",
        "actual_aqi",
        "predicted_aqi",
        "origin_aqi",
        "actual_change",
        "predicted_change",
        "error",
        "absolute_error",
        "actual_direction",
        "aqi_range",
    ]

    available = [
        c for c in columns
        if c in df.columns
    ]

    result = (
        df.sort_values(
            "absolute_error",
            ascending=False,
        )
        .head(n)
        [available]
        .copy()
    )

    result.insert(0, "horizon", horizon)

    return result


# ======================================================================
# HORIZON COMPARISON
# ======================================================================

def print_horizon_comparison(summary):

    header("HORIZON FAILURE COMPARISON")

    print(
        summary[
            [
                "horizon",
                "samples",
                "MAE",
                "RMSE",
                "R2",
                "Bias",
            ]
        ]
        .to_string(index=False)
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    header("MULTI-HORIZON AQI FORECAST FAILURE ANALYSIS")

    print(f"Project root:  {PROJECT_ROOT}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    summary_rows = []
    distribution_rows = []
    worst_rows = []

    for horizon in HORIZONS:

        header(
            f"ANALYSING {horizon}-HOUR FORECAST"
        )

        df = load_predictions(horizon)

        print(
            f"Prediction rows loaded: {len(df):,}"
        )

        print(
            f"Origin: {df['timestamp'].min()} "
            f"→ {df['timestamp'].max()}"
        )

        print(
            f"Target: {df['target_timestamp'].min()} "
            f"→ {df['target_timestamp'].max()}"
        )

        df = prepare_analysis(df)

        # ----------------------------------------------------------
        # Overall
        # ----------------------------------------------------------

        summary = overall_analysis(
            df,
            horizon,
        )

        summary_rows.append(summary)

        # ----------------------------------------------------------
        # Distribution
        # ----------------------------------------------------------

        distribution_rows.append(
            prediction_distribution(
                df,
                horizon,
            )
        )

        # ----------------------------------------------------------
        # AQI range
        # ----------------------------------------------------------

        section(
            f"{horizon}-HOUR ERROR BY AQI RANGE"
        )

        aqi_table = analyse_by_aqi_range(df)

        print(
            aqi_table.to_string(index=False)
        )

        aqi_table.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_error_by_aqi_range.csv",
            index=False,
        )

        # ----------------------------------------------------------
        # AQI change
        # ----------------------------------------------------------

        section(
            f"{horizon}-HOUR ERROR BY ACTUAL AQI CHANGE"
        )

        change_table = analyse_by_change(df)

        print(
            change_table.to_string(index=False)
        )

        change_table.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_error_by_change.csv",
            index=False,
        )

        # ----------------------------------------------------------
        # Rising / falling
        # ----------------------------------------------------------

        section(
            f"{horizon}-HOUR ERROR BY AQI DIRECTION"
        )

        direction_table = analyse_by_direction(df)

        print(
            direction_table.to_string(index=False)
        )

        direction_table.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_error_by_direction.csv",
            index=False,
        )

        # ----------------------------------------------------------
        # Target hour
        # ----------------------------------------------------------

        hour_table = analyse_by_hour(df)

        hour_table.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_error_by_target_hour.csv",
            index=False,
        )

        # ----------------------------------------------------------
        # Month
        # ----------------------------------------------------------

        month_table = analyse_by_month(df)

        month_table.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_error_by_month.csv",
            index=False,
        )

        # ----------------------------------------------------------
        # Distribution
        # ----------------------------------------------------------

        section(
            f"{horizon}-HOUR PREDICTION DISTRIBUTION"
        )

        dist = distribution_rows[-1]

        print(
            dist.to_string(index=False)
        )

        # ----------------------------------------------------------
        # Worst errors
        # ----------------------------------------------------------

        section(
            f"WORST {horizon}-HOUR ERRORS"
        )

        worst = worst_errors(
            df,
            horizon,
            n=10,
        )

        print(
            worst.to_string(index=False)
        )

        worst_rows.append(worst)

        # ----------------------------------------------------------
        # Save enriched row-level analysis
        # ----------------------------------------------------------

        df.to_csv(
            OUTPUT_DIR
            / f"xgboost_{horizon}h_failure_analysis.csv",
            index=False,
        )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    summary = pd.DataFrame(summary_rows)

    distribution = pd.concat(
        distribution_rows,
        ignore_index=True,
    )

    worst_all = pd.concat(
        worst_rows,
        ignore_index=True,
    )

    print_horizon_comparison(summary)

    # ==================================================================
    # SAVE SUMMARY
    # ==================================================================

    summary_path = (
        OUTPUT_DIR
        / "horizon_failure_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    distribution.to_csv(
        OUTPUT_DIR
        / "horizon_prediction_distribution.csv",
        index=False,
    )

    worst_all.to_csv(
        OUTPUT_DIR
        / "horizon_worst_errors.csv",
        index=False,
    )

    # ==================================================================
    # AUTOMATIC DIAGNOSTIC INTERPRETATION
    # ==================================================================

    header("AUTOMATIC DIAGNOSTIC INTERPRETATION")

    for _, row in summary.iterrows():

        horizon = int(row["horizon"])

        mae = row["MAE"]
        r2 = row["R2"]
        bias = row["Bias"]

        print()

        print(
            f"{horizon:>3}h | "
            f"MAE={mae:8.3f} | "
            f"R2={r2:8.4f} | "
            f"Bias={bias:8.3f}"
        )

        if horizon <= 6 and r2 > 0.8:
            print(
                "     → Short-horizon forecasting is strong."
            )

        elif horizon >= 24 and r2 < 0:
            print(
                "     → Model does not generalise well "
                "to this long horizon."
            )

        if abs(bias) > mae * 0.25:
            print(
                "     → Material systematic bias detected."
            )

    print()

    # ==================================================================
    # IMPORTANT INTERPRETATION
    # ==================================================================

    print(
        "Key diagnostic files:"
    )

    print(
        f"    {summary_path}"
    )

    print(
        f"    {OUTPUT_DIR / 'horizon_prediction_distribution.csv'}"
    )

    print(
        f"    {OUTPUT_DIR / 'horizon_worst_errors.csv'}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "This script is diagnostic only."
    )

    print(
        "It does not tune or retrain any model."
    )

    print(
        "Use its findings to decide the next modelling change."
    )

    print()

    print(
        "FAILURE ANALYSIS COMPLETED"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()