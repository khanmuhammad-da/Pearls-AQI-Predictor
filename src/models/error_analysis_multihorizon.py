"""
======================================================================
MULTI-HORIZON AQI ERROR ANALYSIS
======================================================================

Purpose:
    Perform detailed error analysis for direct XGBoost European AQI
    forecasting models.

Forecast horizons:
    1 hour
    6 hours
    24 hours
    72 hours

Primary AQI:
    european_aqi

Models:
    XGBoost direct forecasting models

Prediction files:
    xgboost_1h_predictions.csv
    xgboost_6h_predictions.csv
    xgboost_24h_predictions.csv
    xgboost_72h_predictions.csv

Analysis:
    1. Overall performance
    2. Error distribution
    3. AQI-range performance
    4. Hour-of-day performance
    5. Month performance
    6. AQI-change performance
    7. Worst predictions
    8. Bias analysis
    9. XGBoost vs persistence
   10. Horizon degradation
   11. Automatic diagnostic summary

IMPORTANT:
    Test predictions are analyzed only.
    No model retraining or hyperparameter tuning is performed here.
======================================================================
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")


# ======================================================================
# PATH CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "models"

OUTPUT_DIR = MODEL_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# CONFIGURATION
# ======================================================================

HORIZONS = {
    1: {
        "name": "1h",
        "file": "xgboost_1h_predictions.csv",
        "target": "target_aqi_next_1h",
    },
    6: {
        "name": "6h",
        "file": "xgboost_6h_predictions.csv",
        "target": "target_aqi_next_6h",
    },
    24: {
        "name": "24h",
        "file": "xgboost_24h_predictions.csv",
        "target": "target_aqi_next_24h",
    },
    72: {
        "name": "72h",
        "file": "xgboost_72h_predictions.csv",
        "target": "target_aqi_next_72h",
    },
}


# ======================================================================
# DISPLAY HELPERS
# ======================================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_section(title):
    print()
    print(title)
    print("-" * 70)


# ======================================================================
# LOAD PREDICTIONS
# ======================================================================

def load_prediction_file(horizon, config):
    """
    Load one horizon's prediction file.
    """

    path = MODEL_DIR / config["file"]

    print_section(f"LOADING {config['name'].upper()} PREDICTIONS")

    print(f"Path: {path}")

    if not path.exists():
        raise FileNotFoundError(
            f"\nPrediction file not found:\n{path}\n\n"
            f"Run train_multihorizon_xgboost.py first."
        )

    df = pd.read_csv(path)

    print(f"Rows:    {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


# ======================================================================
# IDENTIFY COLUMNS
# ======================================================================

def identify_columns(df, horizon, config):
    """
    Identify timestamp, actual target, prediction and persistence columns.
    """

    target = config["target"]

    possible_timestamp = [
        "timestamp",
        "datetime",
        "date_time",
        "date",
    ]

    timestamp_col = None

    for col in possible_timestamp:
        if col in df.columns:
            timestamp_col = col
            break

    possible_prediction = [
        "prediction",
        "predicted_aqi",
        "predicted",
        "y_pred",
        "xgboost_prediction",
        f"xgboost_{config['name']}_prediction",
    ]

    prediction_col = None

    for col in possible_prediction:
        if col in df.columns:
            prediction_col = col
            break

    possible_actual = [
        target,
        "actual",
        "actual_aqi",
        "y_true",
        "target",
    ]

    actual_col = None

    for col in possible_actual:
        if col in df.columns:
            actual_col = col
            break

    possible_persistence = [
        "persistence_prediction",
        "persistence_pred",
        "baseline_prediction",
        "baseline_pred",
        "european_aqi",
    ]

    persistence_col = None

    for col in possible_persistence:
        if col in df.columns:
            persistence_col = col
            break

    # Fallback: identify numeric columns
    if prediction_col is None:
        prediction_candidates = [
            c for c in df.columns
            if "pred" in c.lower()
        ]

        if prediction_candidates:
            prediction_col = prediction_candidates[0]

    if actual_col is None:
        actual_candidates = [
            c for c in df.columns
            if target.lower() in c.lower()
        ]

        if actual_candidates:
            actual_col = actual_candidates[0]

    print(f"Timestamp column:      {timestamp_col}")
    print(f"Actual target column:  {actual_col}")
    print(f"Prediction column:     {prediction_col}")
    print(f"Persistence column:    {persistence_col}")

    if actual_col is None:
        raise ValueError(
            f"Could not identify actual target column for {horizon}h."
        )

    if prediction_col is None:
        raise ValueError(
            f"Could not identify XGBoost prediction column for {horizon}h."
        )

    return (
        timestamp_col,
        actual_col,
        prediction_col,
        persistence_col,
    )


# ======================================================================
# PREPARE DATA
# ======================================================================

def prepare_data(
    df,
    timestamp_col,
    actual_col,
    prediction_col,
    persistence_col,
):
    """
    Prepare standardized error-analysis dataframe.
    """

    result = pd.DataFrame()

    if timestamp_col is not None:
        result["timestamp"] = pd.to_datetime(
            df[timestamp_col],
            errors="coerce",
        )
    else:
        result["timestamp"] = pd.NaT

    result["actual"] = pd.to_numeric(
        df[actual_col],
        errors="coerce",
    )

    result["prediction"] = pd.to_numeric(
        df[prediction_col],
        errors="coerce",
    )

    if persistence_col is not None:
        result["persistence"] = pd.to_numeric(
            df[persistence_col],
            errors="coerce",
        )
    else:
        result["persistence"] = np.nan

    # Remove invalid rows
    result = result.dropna(
        subset=[
            "actual",
            "prediction",
        ]
    ).copy()

    # Sort chronologically
    if result["timestamp"].notna().any():
        result = result.sort_values("timestamp")

    result = result.reset_index(drop=True)

    # --------------------------------------------------------------
    # Errors
    # --------------------------------------------------------------

    result["error"] = (
        result["prediction"] - result["actual"]
    )

    result["absolute_error"] = (
        result["error"].abs()
    )

    result["squared_error"] = (
        result["error"] ** 2
    )

    # --------------------------------------------------------------
    # Direction
    # --------------------------------------------------------------

    result["error_direction"] = np.where(
        result["error"] > 0,
        "Overprediction",
        np.where(
            result["error"] < 0,
            "Underprediction",
            "Exact",
        ),
    )

    # --------------------------------------------------------------
    # AQI ranges
    # --------------------------------------------------------------

    bins = [
        -np.inf,
        50,
        100,
        150,
        200,
        300,
        np.inf,
    ]

    labels = [
        "0-50",
        "51-100",
        "101-150",
        "151-200",
        "201-300",
        "301+",
    ]

    result["aqi_range"] = pd.cut(
        result["actual"],
        bins=bins,
        labels=labels,
        right=True,
    )

    # --------------------------------------------------------------
    # Time features
    # --------------------------------------------------------------

    if result["timestamp"].notna().any():

        result["hour"] = result["timestamp"].dt.hour

        result["month"] = result["timestamp"].dt.month

        result["month_name"] = (
            result["timestamp"]
            .dt.month_name()
        )

        result["day_of_week"] = (
            result["timestamp"]
            .dt.day_name()
        )

        result["day_of_year"] = (
            result["timestamp"]
            .dt.dayofyear
        )

    else:

        result["hour"] = np.nan
        result["month"] = np.nan
        result["month_name"] = np.nan
        result["day_of_week"] = np.nan
        result["day_of_year"] = np.nan

    # --------------------------------------------------------------
    # Actual AQI change
    # --------------------------------------------------------------

    result["actual_change"] = (
        result["actual"].diff()
    )

    result["absolute_actual_change"] = (
        result["actual_change"].abs()
    )

    result["change_category"] = pd.cut(
        result["absolute_actual_change"],
        bins=[
            -np.inf,
            2,
            5,
            10,
            20,
            50,
            np.inf,
        ],
        labels=[
            "<=2",
            "2-5",
            "5-10",
            "10-20",
            "20-50",
            ">50",
        ],
    )

    return result


# ======================================================================
# METRICS
# ======================================================================

def calculate_metrics(actual, prediction):
    """
    Calculate regression metrics.
    """

    mae = mean_absolute_error(
        actual,
        prediction,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            prediction,
        )
    )

    r2 = r2_score(
        actual,
        prediction,
    )

    bias = np.mean(
        prediction - actual
    )

    max_error = np.max(
        np.abs(prediction - actual)
    )

    median_absolute_error = np.median(
        np.abs(prediction - actual)
    )

    p90_error = np.percentile(
        np.abs(prediction - actual),
        90,
    )

    p95_error = np.percentile(
        np.abs(prediction - actual),
        95,
    )

    p99_error = np.percentile(
        np.abs(prediction - actual),
        99,
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "Max Absolute Error": max_error,
        "Median Absolute Error": median_absolute_error,
        "90th Percentile Error": p90_error,
        "95th Percentile Error": p95_error,
        "99th Percentile Error": p99_error,
    }


# ======================================================================
# OVERALL ANALYSIS
# ======================================================================

def overall_analysis(data, horizon):
    """
    Overall XGBoost and persistence performance.
    """

    print_section(
        f"{horizon}-HOUR OVERALL ERROR ANALYSIS"
    )

    metrics = calculate_metrics(
        data["actual"],
        data["prediction"],
    )

    print(
        f"MAE:                  {metrics['MAE']:.4f}"
    )

    print(
        f"RMSE:                 {metrics['RMSE']:.4f}"
    )

    print(
        f"R²:                   {metrics['R2']:.4f}"
    )

    print(
        f"Bias:                 {metrics['Bias']:.4f}"
    )

    print(
        f"Maximum absolute error: "
        f"{metrics['Max Absolute Error']:.4f}"
    )

    print(
        f"Median absolute error:  "
        f"{metrics['Median Absolute Error']:.4f}"
    )

    print(
        f"90th percentile error:   "
        f"{metrics['90th Percentile Error']:.4f}"
    )

    print(
        f"95th percentile error:   "
        f"{metrics['95th Percentile Error']:.4f}"
    )

    print(
        f"99th percentile error:   "
        f"{metrics['99th Percentile Error']:.4f}"
    )

    result = {
        "horizon_hours": horizon,
        **metrics,
    }

    # Persistence
    if data["persistence"].notna().sum() > 0:

        persistence_data = data.dropna(
            subset=["persistence"]
        )

        persistence_metrics = calculate_metrics(
            persistence_data["actual"],
            persistence_data["persistence"],
        )

        improvement = (
            (
                persistence_metrics["MAE"]
                - metrics["MAE"]
            )
            / persistence_metrics["MAE"]
            * 100
        )

        result["Persistence MAE"] = (
            persistence_metrics["MAE"]
        )

        result["Persistence RMSE"] = (
            persistence_metrics["RMSE"]
        )

        result["Persistence R2"] = (
            persistence_metrics["R2"]
        )

        result["Persistence Bias"] = (
            persistence_metrics["Bias"]
        )

        result["MAE Improvement %"] = improvement

        print()
        print("PERSISTENCE COMPARISON")
        print("-" * 70)

        print(
            f"Persistence MAE:       "
            f"{persistence_metrics['MAE']:.4f}"
        )

        print(
            f"Persistence RMSE:      "
            f"{persistence_metrics['RMSE']:.4f}"
        )

        print(
            f"Persistence R²:        "
            f"{persistence_metrics['R2']:.4f}"
        )

        print(
            f"MAE improvement:       "
            f"{improvement:.2f}%"
        )

    return result


# ======================================================================
# AQI RANGE ANALYSIS
# ======================================================================

def analyze_aqi_ranges(data, horizon):
    """
    Analyze performance by actual AQI range.
    """

    print_section(
        f"{horizon}-HOUR ERROR BY AQI RANGE"
    )

    rows = []

    for aqi_range, group in data.groupby(
        "aqi_range",
        observed=True,
    ):

        if len(group) == 0:
            continue

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"],
        )

        rows.append(
            {
                "horizon_hours": horizon,
                "aqi_range": str(aqi_range),
                "samples": len(group),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Bias": metrics["Bias"],
                "Max_Error": metrics[
                    "Max Absolute Error"
                ],
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        print(result.to_string(index=False))

    return result


# ======================================================================
# HOUR ANALYSIS
# ======================================================================

def analyze_by_hour(data, horizon):
    """
    Analyze error by hour of day.
    """

    print_section(
        f"{horizon}-HOUR ERROR BY HOUR OF DAY"
    )

    rows = []

    for hour, group in data.groupby("hour"):

        if len(group) == 0:
            continue

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"],
        )

        rows.append(
            {
                "horizon_hours": horizon,
                "hour": int(hour),
                "samples": len(group),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Bias": metrics["Bias"],
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        print(result.to_string(index=False))

    return result


# ======================================================================
# MONTH ANALYSIS
# ======================================================================

def analyze_by_month(data, horizon):
    """
    Analyze error by month.
    """

    print_section(
        f"{horizon}-HOUR ERROR BY MONTH"
    )

    rows = []

    for month, group in data.groupby("month"):

        if len(group) == 0:
            continue

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"],
        )

        month_name = (
            group["month_name"].iloc[0]
        )

        rows.append(
            {
                "horizon_hours": horizon,
                "month": int(month),
                "month_name": month_name,
                "samples": len(group),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Bias": metrics["Bias"],
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        print(result.to_string(index=False))

    return result


# ======================================================================
# AQI CHANGE ANALYSIS
# ======================================================================

def analyze_by_aqi_change(data, horizon):
    """
    Analyze error according to how rapidly AQI is changing.
    """

    print_section(
        f"{horizon}-HOUR ERROR BY AQI CHANGE"
    )

    rows = []

    for category, group in data.groupby(
        "change_category",
        observed=True,
    ):

        if len(group) == 0:
            continue

        metrics = calculate_metrics(
            group["actual"],
            group["prediction"],
        )

        rows.append(
            {
                "horizon_hours": horizon,
                "aqi_change_category": str(category),
                "samples": len(group),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Bias": metrics["Bias"],
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        print(result.to_string(index=False))

    return result


# ======================================================================
# ERROR DISTRIBUTION
# ======================================================================

def error_distribution(data, horizon):
    """
    Summarize error distribution.
    """

    print_section(
        f"{horizon}-HOUR ERROR DISTRIBUTION"
    )

    error = data["error"]

    result = pd.DataFrame(
        {
            "horizon_hours": [horizon],
            "mean_error": [error.mean()],
            "std_error": [error.std()],
            "median_error": [error.median()],
            "mean_absolute_error": [
                error.abs().mean()
            ],
            "q90_absolute_error": [
                error.abs().quantile(0.90)
            ],
            "q95_absolute_error": [
                error.abs().quantile(0.95)
            ],
            "q99_absolute_error": [
                error.abs().quantile(0.99)
            ],
            "overprediction_count": [
                (error > 0).sum()
            ],
            "underprediction_count": [
                (error < 0).sum()
            ],
            "exact_count": [
                (error == 0).sum()
            ],
        }
    )

    print(result.to_string(index=False))

    return result


# ======================================================================
# WORST PREDICTIONS
# ======================================================================

def worst_predictions(data, horizon, n=20):
    """
    Identify largest prediction errors.
    """

    print_section(
        f"{horizon}-HOUR WORST PREDICTIONS"
    )

    columns = [
        "timestamp",
        "actual",
        "prediction",
        "error",
        "absolute_error",
        "aqi_range",
    ]

    available_columns = [
        c for c in columns
        if c in data.columns
    ]

    result = (
        data.sort_values(
            "absolute_error",
            ascending=False,
        )
        .head(n)
        [available_columns]
        .copy()
    )

    print(result.to_string(index=False))

    return result


# ======================================================================
# DIAGNOSTIC ANALYSIS
# ======================================================================

def diagnose_model(summary):
    """
    Automatically interpret model behavior.
    """

    print_header(
        "AUTOMATIC MULTI-HORIZON DIAGNOSTIC"
    )

    for _, row in summary.iterrows():

        horizon = int(row["horizon_hours"])

        mae = row["MAE"]
        r2 = row["R2"]
        bias = row["Bias"]
        improvement = row.get(
            "MAE Improvement %",
            np.nan,
        )

        print()
        print(
            f"{horizon}-HOUR FORECAST"
        )
        print("-" * 50)

        # ----------------------------------------------------------
        # Performance
        # ----------------------------------------------------------

        if r2 >= 0.90:
            print(
                "✓ Strong predictive performance."
            )

        elif r2 >= 0.50:
            print(
                "⚠ Moderate predictive performance."
            )

        elif r2 >= 0:
            print(
                "⚠ Weak predictive performance."
            )

        else:
            print(
                "✗ R² below zero: model is worse "
                "than a mean-prediction benchmark."
            )

        # ----------------------------------------------------------
        # Persistence
        # ----------------------------------------------------------

        if not np.isnan(improvement):

            if improvement > 10:
                print(
                    f"✓ XGBoost clearly improves over "
                    f"persistence ({improvement:.2f}%)."
                )

            elif improvement > 0:
                print(
                    f"✓ XGBoost slightly improves over "
                    f"persistence ({improvement:.2f}%)."
                )

            else:
                print(
                    f"✗ XGBoost is worse than persistence "
                    f"({improvement:.2f}%)."
                )

        # ----------------------------------------------------------
        # Bias
        # ----------------------------------------------------------

        if abs(bias) < 1:
            print(
                f"✓ Low systematic bias ({bias:.2f})."
            )

        elif bias > 0:
            print(
                f"⚠ Positive bias ({bias:.2f}): "
                f"model tends to overpredict."
            )

        else:
            print(
                f"⚠ Negative bias ({bias:.2f}): "
                f"model tends to underpredict."
            )

        # ----------------------------------------------------------
        # Horizon interpretation
        # ----------------------------------------------------------

        if horizon <= 1:
            print(
                "Interpretation: Short-term AQI dynamics "
                "are highly predictable."
            )

        elif horizon <= 6:
            print(
                "Interpretation: Short-term forecast remains "
                "predictive but uncertainty is increasing."
            )

        elif horizon <= 24:
            print(
                "Interpretation: Daily-scale forecasting requires "
                "stronger temporal and meteorological signal."
            )

        else:
            print(
                "Interpretation: Extended-range forecasting "
                "is substantially more difficult with the "
                "current feature set."
            )


# ======================================================================
# HORIZON COMPARISON
# ======================================================================

def horizon_comparison(summary):
    """
    Compare model performance across horizons.
    """

    print_header(
        "HORIZON PERFORMANCE COMPARISON"
    )

    display_columns = [
        "horizon_hours",
        "MAE",
        "RMSE",
        "R2",
        "Bias",
        "Max Absolute Error",
        "Persistence MAE",
        "MAE Improvement %",
    ]

    display_columns = [
        c for c in display_columns
        if c in summary.columns
    ]

    print(
        summary[display_columns]
        .to_string(index=False)
    )

    output = OUTPUT_DIR / (
        "multihorizon_performance_summary.csv"
    )

    summary.to_csv(
        output,
        index=False,
    )

    print()
    print(
        f"Saved: {output}"
    )


# ======================================================================
# PLOTS
# ======================================================================

def plot_actual_vs_prediction(data, horizon):
    """
    Plot actual vs predicted AQI.
    """

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        data["actual"].values,
        label="Actual",
    )

    plt.plot(
        data["prediction"].values,
        label="XGBoost Prediction",
    )

    plt.title(
        f"{horizon}-Hour European AQI — "
        f"Actual vs XGBoost Prediction"
    )

    plt.xlabel("Test Sample")
    plt.ylabel("European AQI")

    plt.legend()

    plt.tight_layout()

    path = OUTPUT_DIR / (
        f"{horizon}h_actual_vs_prediction.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def plot_error_distribution(data, horizon):
    """
    Plot error distribution.
    """

    plt.figure(
        figsize=(10, 6)
    )

    plt.hist(
        data["error"],
        bins=50,
    )

    plt.axvline(
        0,
        linestyle="--",
    )

    plt.title(
        f"{horizon}-Hour AQI Forecast Error Distribution"
    )

    plt.xlabel(
        "Prediction Error "
        "(Predicted - Actual)"
    )

    plt.ylabel("Frequency")

    plt.tight_layout()

    path = OUTPUT_DIR / (
        f"{horizon}h_error_distribution.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def plot_error_by_aqi_range(data, horizon):
    """
    Plot MAE by AQI range.
    """

    grouped = (
        data.groupby(
            "aqi_range",
            observed=True,
        )["absolute_error"]
        .mean()
    )

    plt.figure(
        figsize=(10, 6)
    )

    grouped.plot(
        kind="bar",
    )

    plt.title(
        f"{horizon}-Hour MAE by AQI Range"
    )

    plt.xlabel("Actual AQI Range")
    plt.ylabel("MAE")

    plt.xticks(
        rotation=0
    )

    plt.tight_layout()

    path = OUTPUT_DIR / (
        f"{horizon}h_mae_by_aqi_range.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def plot_error_by_hour(data, horizon):
    """
    Plot MAE by hour.
    """

    grouped = (
        data.groupby("hour")["absolute_error"]
        .mean()
    )

    plt.figure(
        figsize=(12, 6)
    )

    grouped.plot(
        marker="o",
    )

    plt.title(
        f"{horizon}-Hour MAE by Hour of Day"
    )

    plt.xlabel("Hour")
    plt.ylabel("MAE")

    plt.xticks(
        range(24)
    )

    plt.tight_layout()

    path = OUTPUT_DIR / (
        f"{horizon}h_mae_by_hour.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def plot_error_by_month(data, horizon):
    """
    Plot MAE by month.
    """

    grouped = (
        data.groupby("month")["absolute_error"]
        .mean()
    )

    plt.figure(
        figsize=(10, 6)
    )

    grouped.plot(
        kind="bar",
    )

    plt.title(
        f"{horizon}-Hour MAE by Month"
    )

    plt.xlabel("Month")
    plt.ylabel("MAE")

    plt.xticks(
        rotation=0
    )

    plt.tight_layout()

    path = OUTPUT_DIR / (
        f"{horizon}h_mae_by_month.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ======================================================================
# HORIZON DEGRADATION PLOT
# ======================================================================

def plot_horizon_degradation(summary):
    """
    Plot MAE and R² across forecasting horizons.
    """

    horizons = summary[
        "horizon_hours"
    ]

    mae = summary["MAE"]

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        horizons,
        mae,
        marker="o",
    )

    plt.title(
        "XGBoost MAE vs Forecast Horizon"
    )

    plt.xlabel("Forecast Horizon (hours)")
    plt.ylabel("MAE")

    plt.xticks(
        horizons
    )

    plt.tight_layout()

    path = OUTPUT_DIR / (
        "multihorizon_mae_degradation.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------------
    # R2
    # --------------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        horizons,
        summary["R2"],
        marker="o",
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.title(
        "XGBoost R² vs Forecast Horizon"
    )

    plt.xlabel("Forecast Horizon (hours)")
    plt.ylabel("R²")

    plt.xticks(
        horizons
    )

    plt.tight_layout()

    path = OUTPUT_DIR / (
        "multihorizon_r2_degradation.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


# ======================================================================
# SAVE ALL ANALYSIS TABLES
# ======================================================================

def save_analysis_tables(
    overall_results,
    range_results,
    hour_results,
    month_results,
    change_results,
    distribution_results,
    worst_results,
):
    """
    Save all analysis outputs.
    """

    print_header(
        "SAVING ERROR ANALYSIS RESULTS"
    )

    files = {
        "multihorizon_overall_metrics.csv":
            overall_results,

        "multihorizon_error_by_aqi_range.csv":
            range_results,

        "multihorizon_error_by_hour.csv":
            hour_results,

        "multihorizon_error_by_month.csv":
            month_results,

        "multihorizon_error_by_aqi_change.csv":
            change_results,

        "multihorizon_error_distribution.csv":
            distribution_results,

        "multihorizon_worst_predictions.csv":
            worst_results,
    }

    for filename, dataframe in files.items():

        if dataframe is None:
            continue

        path = OUTPUT_DIR / filename

        dataframe.to_csv(
            path,
            index=False,
        )

        print(
            f"Saved: {path}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header(
        "MULTI-HORIZON EUROPEAN AQI ERROR ANALYSIS"
    )

    print(
        """
Primary AQI:
    european_aqi

Forecast horizons:
    1 hour
    6 hours
    24 hours
    72 hours

Purpose:
    Diagnose model errors before additional
    feature engineering or hyperparameter tuning.

Models:
    Direct XGBoost

Test set:
    Analysis only — no retraining
"""
    )

    # --------------------------------------------------------------
    # Storage
    # --------------------------------------------------------------

    all_data = {}

    overall_results = []

    range_results = []
    hour_results = []
    month_results = []
    change_results = []
    distribution_results = []
    worst_results = []

    # --------------------------------------------------------------
    # Process every horizon
    # --------------------------------------------------------------

    for horizon, config in HORIZONS.items():

        raw = load_prediction_file(
            horizon,
            config,
        )

        (
            timestamp_col,
            actual_col,
            prediction_col,
            persistence_col,
        ) = identify_columns(
            raw,
            horizon,
            config,
        )

        data = prepare_data(
            raw,
            timestamp_col,
            actual_col,
            prediction_col,
            persistence_col,
        )

        all_data[horizon] = data

        print_section(
            f"{horizon}-HOUR DATA VALIDATION"
        )

        print(
            f"Valid rows:             {len(data):,}"
        )

        print(
            f"Missing actual values:  "
            f"{data['actual'].isna().sum()}"
        )

        print(
            f"Missing predictions:    "
            f"{data['prediction'].isna().sum()}"
        )

        # ----------------------------------------------------------
        # Overall
        # ----------------------------------------------------------

        metrics = overall_analysis(
            data,
            horizon,
        )

        overall_results.append(metrics)

        # ----------------------------------------------------------
        # Detailed analysis
        # ----------------------------------------------------------

        range_df = analyze_aqi_ranges(
            data,
            horizon,
        )

        hour_df = analyze_by_hour(
            data,
            horizon,
        )

        month_df = analyze_by_month(
            data,
            horizon,
        )

        change_df = analyze_by_aqi_change(
            data,
            horizon,
        )

        distribution_df = error_distribution(
            data,
            horizon,
        )

        worst_df = worst_predictions(
            data,
            horizon,
            n=20,
        )

        range_results.append(range_df)
        hour_results.append(hour_df)
        month_results.append(month_df)
        change_results.append(change_df)
        distribution_results.append(
            distribution_df
        )

        worst_df.insert(
            0,
            "horizon_hours",
            horizon,
        )

        worst_results.append(
            worst_df
        )

        # ----------------------------------------------------------
        # Plots
        # ----------------------------------------------------------

        print_section(
            f"GENERATING {horizon}-HOUR VISUALIZATIONS"
        )

        plot_actual_vs_prediction(
            data,
            horizon,
        )

        plot_error_distribution(
            data,
            horizon,
        )

        plot_error_by_aqi_range(
            data,
            horizon,
        )

        plot_error_by_hour(
            data,
            horizon,
        )

        plot_error_by_month(
            data,
            horizon,
        )

        print(
            "Visualization generation: PASS"
        )

    # ==================================================================
    # COMBINE RESULTS
    # ==================================================================

    overall_df = pd.DataFrame(
        overall_results
    )

    range_df = pd.concat(
        range_results,
        ignore_index=True,
    )

    hour_df = pd.concat(
        hour_results,
        ignore_index=True,
    )

    month_df = pd.concat(
        month_results,
        ignore_index=True,
    )

    change_df = pd.concat(
        change_results,
        ignore_index=True,
    )

    distribution_df = pd.concat(
        distribution_results,
        ignore_index=True,
    )

    worst_df = pd.concat(
        worst_results,
        ignore_index=True,
    )

    # ==================================================================
    # HORIZON COMPARISON
    # ==================================================================

    horizon_comparison(
        overall_df
    )

    # ==================================================================
    # DIAGNOSTIC
    # ==================================================================

    diagnose_model(
        overall_df
    )

    # ==================================================================
    # DEGRADATION PLOT
    # ==================================================================

    print_section(
        "GENERATING HORIZON DEGRADATION PLOTS"
    )

    plot_horizon_degradation(
        overall_df
    )

    print(
        "Horizon degradation plots: PASS"
    )

    # ==================================================================
    # SAVE TABLES
    # ==================================================================

    save_analysis_tables(
        overall_df,
        range_df,
        hour_df,
        month_df,
        change_df,
        distribution_df,
        worst_df,
    )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print_header(
        "MULTI-HORIZON ERROR ANALYSIS SUMMARY"
    )

    print(
        overall_df[
            [
                "horizon_hours",
                "MAE",
                "RMSE",
                "R2",
                "Bias",
                "Max Absolute Error",
            ]
        ].to_string(index=False)
    )

    print()
    print(
        "Analysis outputs saved to:"
    )

    print(
        f"    {OUTPUT_DIR}"
    )

    print()
    print(
        "IMPORTANT INTERPRETATION:"
    )

    print(
        """
The purpose of this analysis is to determine why
forecast accuracy deteriorates as the horizon increases.

Pay particular attention to:

    1. AQI-range error
    2. AQI-change error
    3. Hour-of-day error
    4. Monthly error
    5. Bias
    6. Worst prediction episodes
    7. XGBoost vs persistence
    8. MAE/R² degradation from 1h → 72h

Do NOT tune the 24h and 72h models blindly before
reviewing these diagnostics.
"""
    )

    print_header(
        "MULTI-HORIZON ERROR ANALYSIS COMPLETED"
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()