"""
Evaluate multi-horizon XGBoost predictions against a persistence baseline
and perform structured error analysis.

Input:
    data/processed/models/xgboost_{1h,6h,24h,72h}_predictions.csv

Expected prediction schema:
    timestamp
    target_timestamp
    actual_aqi
    predicted_aqi
    error
    absolute_error

The script does NOT modify the existing split or training pipeline.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "models"
OUTPUT_DIR = MODEL_DIR / "error_analysis"

HORIZONS = [1, 6, 24, 72]


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    error = predicted - actual

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "Bias": float(np.mean(error)),
        "Max_Absolute_Error": float(np.max(np.abs(error))),
        "Median_Absolute_Error": float(np.median(np.abs(error))),
        "P95_Absolute_Error": float(np.percentile(np.abs(error), 95)),
    }


def load_predictions(horizon):
    path = MODEL_DIR / f"xgboost_{horizon}h_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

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
            f"{horizon}h prediction file is missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])

    numeric_cols = [
        "actual_aqi",
        "predicted_aqi",
        "error",
        "absolute_error",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[numeric_cols].isna().any().any():
        raise ValueError(
            f"{horizon}h prediction file contains missing/non-numeric "
            "prediction values."
        )

    return df


# ---------------------------------------------------------------------
# PERSISTENCE BASELINE
# ---------------------------------------------------------------------

def add_persistence_baseline(df, horizon):
    """
    Persistence baseline:

        predicted_AQI(t+h) = AQI(t)

    The prediction files contain only the actual target AQI, not the
    current-origin AQI. Therefore we reconstruct AQI(t) from the
    target observations available in the prediction file whenever
    the required timestamp is present.

    This is possible for the contiguous test prediction period because
    target_timestamp is one horizon ahead of timestamp.
    """

    lookup = (
        df[["target_timestamp", "actual_aqi"]]
        .drop_duplicates("target_timestamp")
        .set_index("target_timestamp")["actual_aqi"]
    )

    current_aqi = df["timestamp"].map(lookup)

    # Some rows may not have their origin AQI inside the prediction file.
    # We retain only rows where it can be reconstructed without guessing.
    df = df.copy()
    df["persistence_aqi"] = current_aqi

    before = len(df)
    df = df.dropna(subset=["persistence_aqi"]).copy()
    removed = before - len(df)

    if removed:
        print(
            f"Persistence baseline: {removed} rows excluded because "
            "origin AQI could not be reconstructed from the prediction file."
        )

    df["persistence_error"] = df["persistence_aqi"] - df["actual_aqi"]
    df["persistence_absolute_error"] = df["persistence_error"].abs()

    return df


# ---------------------------------------------------------------------
# AQI RANGE ANALYSIS
# ---------------------------------------------------------------------

def aqi_range_analysis(df):
    bins = [-np.inf, 50, 100, 150, 200, 300, np.inf]
    labels = [
        "0-50 Good",
        "51-100 Moderate",
        "101-150 Unhealthy for sensitive groups",
        "151-200 Unhealthy",
        "201-300 Very unhealthy",
        "301+ Hazardous",
    ]

    df = df.copy()

    df["aqi_range"] = pd.cut(
        df["actual_aqi"],
        bins=bins,
        labels=labels,
        right=True,
    )

    rows = []

    for group, part in df.groupby("aqi_range", observed=False):
        if len(part) == 0:
            continue

        xgb = calculate_metrics(
            part["actual_aqi"],
            part["predicted_aqi"],
        )

        persistence = calculate_metrics(
            part["actual_aqi"],
            part["persistence_aqi"],
        )

        rows.append(
            {
                "aqi_range": str(group),
                "samples": len(part),
                "xgb_mae": xgb["MAE"],
                "persistence_mae": persistence["MAE"],
                "xgb_rmse": xgb["RMSE"],
                "persistence_rmse": persistence["RMSE"],
                "xgb_bias": xgb["Bias"],
                "persistence_bias": persistence["Bias"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# MONTH ANALYSIS
# ---------------------------------------------------------------------

def monthly_analysis(df):
    df = df.copy()

    df["month"] = df["target_timestamp"].dt.to_period("M").astype(str)

    rows = []

    for month, part in df.groupby("month"):
        xgb = calculate_metrics(
            part["actual_aqi"],
            part["predicted_aqi"],
        )

        persistence = calculate_metrics(
            part["actual_aqi"],
            part["persistence_aqi"],
        )

        rows.append(
            {
                "month": month,
                "samples": len(part),
                "xgb_mae": xgb["MAE"],
                "persistence_mae": persistence["MAE"],
                "xgb_rmse": xgb["RMSE"],
                "persistence_rmse": persistence["RMSE"],
                "xgb_r2": xgb["R2"],
                "persistence_r2": persistence["R2"],
                "xgb_bias": xgb["Bias"],
                "persistence_bias": persistence["Bias"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# HOUR-OF-DAY ANALYSIS
# ---------------------------------------------------------------------

def hourly_analysis(df):
    df = df.copy()
    df["target_hour"] = df["target_timestamp"].dt.hour

    rows = []

    for hour, part in df.groupby("target_hour"):
        xgb = calculate_metrics(
            part["actual_aqi"],
            part["predicted_aqi"],
        )

        persistence = calculate_metrics(
            part["actual_aqi"],
            part["persistence_aqi"],
        )

        rows.append(
            {
                "target_hour": int(hour),
                "samples": len(part),
                "xgb_mae": xgb["MAE"],
                "persistence_mae": persistence["MAE"],
                "xgb_bias": xgb["Bias"],
                "persistence_bias": persistence["Bias"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# WORST ERRORS
# ---------------------------------------------------------------------

def worst_errors(df, n=20):
    cols = [
        "timestamp",
        "target_timestamp",
        "actual_aqi",
        "predicted_aqi",
        "persistence_aqi",
        "error",
        "absolute_error",
        "persistence_error",
        "persistence_absolute_error",
    ]

    return (
        df.sort_values("absolute_error", ascending=False)
        .head(n)[cols]
        .copy()
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    banner("MULTI-HORIZON BASELINE + ERROR ANALYSIS")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    all_summary = []

    for horizon in HORIZONS:

        banner(f"ANALYSING {horizon}-HOUR FORECAST")

        df = load_predictions(horizon)

        print(f"Prediction rows loaded: {len(df):,}")
        print(
            f"Origin: {df['timestamp'].min()} → "
            f"{df['timestamp'].max()}"
        )
        print(
            f"Target: {df['target_timestamp'].min()} → "
            f"{df['target_timestamp'].max()}"
        )

        # -------------------------------------------------------------
        # Validate supplied model errors
        # -------------------------------------------------------------

        calculated_error = (
            df["predicted_aqi"] - df["actual_aqi"]
        )

        error_difference = np.max(
            np.abs(calculated_error - df["error"])
        )

        if error_difference > 1e-5:
            raise ValueError(
                f"{horizon}h: prediction-file error column is inconsistent "
                f"with predicted_aqi - actual_aqi. "
                f"Maximum difference={error_difference}"
            )

        print("Prediction error consistency: PASS")

        # -------------------------------------------------------------
        # Persistence
        # -------------------------------------------------------------

        df = add_persistence_baseline(df, horizon)

        if len(df) == 0:
            raise ValueError(
                f"{horizon}h: no rows remain for persistence baseline."
            )

        xgb_metrics = calculate_metrics(
            df["actual_aqi"],
            df["predicted_aqi"],
        )

        persistence_metrics = calculate_metrics(
            df["actual_aqi"],
            df["persistence_aqi"],
        )

        improvement_mae = (
            (persistence_metrics["MAE"] - xgb_metrics["MAE"])
            / persistence_metrics["MAE"]
            * 100
            if persistence_metrics["MAE"] != 0
            else np.nan
        )

        improvement_rmse = (
            (persistence_metrics["RMSE"] - xgb_metrics["RMSE"])
            / persistence_metrics["RMSE"]
            * 100
            if persistence_metrics["RMSE"] != 0
            else np.nan
        )

        print("\nMODEL VS PERSISTENCE")
        print("-" * 70)

        print(
            f"XGBoost       | "
            f"MAE={xgb_metrics['MAE']:.4f} | "
            f"RMSE={xgb_metrics['RMSE']:.4f} | "
            f"R2={xgb_metrics['R2']:.4f} | "
            f"Bias={xgb_metrics['Bias']:.4f}"
        )

        print(
            f"Persistence   | "
            f"MAE={persistence_metrics['MAE']:.4f} | "
            f"RMSE={persistence_metrics['RMSE']:.4f} | "
            f"R2={persistence_metrics['R2']:.4f} | "
            f"Bias={persistence_metrics['Bias']:.4f}"
        )

        print(
            f"\nXGBoost MAE improvement vs persistence: "
            f"{improvement_mae:.2f}%"
        )

        print(
            f"XGBoost RMSE improvement vs persistence: "
            f"{improvement_rmse:.2f}%"
        )

        # -------------------------------------------------------------
        # Error statistics
        # -------------------------------------------------------------

        error_stats = {
            "horizon": f"{horizon}h",
            "samples": len(df),
            **xgb_metrics,
            "Persistence_MAE": persistence_metrics["MAE"],
            "Persistence_RMSE": persistence_metrics["RMSE"],
            "Persistence_R2": persistence_metrics["R2"],
            "Persistence_Bias": persistence_metrics["Bias"],
            "MAE_Improvement_vs_Persistence_pct": improvement_mae,
            "RMSE_Improvement_vs_Persistence_pct": improvement_rmse,
        }

        all_summary.append(error_stats)

        print("\nERROR DISTRIBUTION")
        print("-" * 70)
        print(
            f"Median absolute error : "
            f"{xgb_metrics['Median_Absolute_Error']:.4f}"
        )
        print(
            f"95th percentile error: "
            f"{xgb_metrics['P95_Absolute_Error']:.4f}"
        )
        print(
            f"Maximum absolute error: "
            f"{xgb_metrics['Max_Absolute_Error']:.4f}"
        )

        # -------------------------------------------------------------
        # AQI ranges
        # -------------------------------------------------------------

        range_df = aqi_range_analysis(df)

        print("\nPERFORMANCE BY ACTUAL AQI RANGE")
        print(range_df.to_string(index=False))

        range_df.to_csv(
            OUTPUT_DIR / f"{horizon}h_aqi_range_analysis.csv",
            index=False,
        )

        # -------------------------------------------------------------
        # Monthly
        # -------------------------------------------------------------

        month_df = monthly_analysis(df)

        print("\nPERFORMANCE BY MONTH")
        print(month_df.to_string(index=False))

        month_df.to_csv(
            OUTPUT_DIR / f"{horizon}h_monthly_analysis.csv",
            index=False,
        )

        # -------------------------------------------------------------
        # Hour of day
        # -------------------------------------------------------------

        hour_df = hourly_analysis(df)

        print("\nPERFORMANCE BY TARGET HOUR")
        print(hour_df.to_string(index=False))

        hour_df.to_csv(
            OUTPUT_DIR / f"{horizon}h_hourly_analysis.csv",
            index=False,
        )

        # -------------------------------------------------------------
        # Worst predictions
        # -------------------------------------------------------------

        worst_df = worst_errors(df)

        worst_df.to_csv(
            OUTPUT_DIR / f"{horizon}h_worst_errors.csv",
            index=False,
        )

        print("\nWORST 5 XGBOOST ERRORS")
        print(worst_df.head(5).to_string(index=False))

        # -------------------------------------------------------------
        # Save enriched prediction data
        # -------------------------------------------------------------

        df.to_csv(
            OUTPUT_DIR / f"{horizon}h_predictions_with_baseline.csv",
            index=False,
        )

        # -------------------------------------------------------------
        # Save metrics JSON
        # -------------------------------------------------------------

        with open(
            OUTPUT_DIR / f"{horizon}h_baseline_metrics.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(error_stats, f, indent=4)

    # -----------------------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------------------

    banner("FINAL MULTI-HORIZON BASELINE COMPARISON")

    summary_df = pd.DataFrame(all_summary)

    display_cols = [
        "horizon",
        "samples",
        "MAE",
        "RMSE",
        "R2",
        "Bias",
        "Persistence_MAE",
        "Persistence_RMSE",
        "Persistence_R2",
        "Persistence_Bias",
        "MAE_Improvement_vs_Persistence_pct",
        "RMSE_Improvement_vs_Persistence_pct",
    ]

    print(summary_df[display_cols].to_string(index=False))

    summary_path = OUTPUT_DIR / "multihorizon_baseline_comparison.csv"
    summary_df[display_cols].to_csv(summary_path, index=False)

    # -----------------------------------------------------------------
    # INTERPRETATION
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    for _, row in summary_df.iterrows():

        horizon = row["horizon"]
        xgb_r2 = row["R2"]
        improvement = row["MAE_Improvement_vs_Persistence_pct"]

        if xgb_r2 >= 0.90 and improvement > 0:
            verdict = "STRONG"
        elif xgb_r2 >= 0.50 and improvement > 0:
            verdict = "USEFUL"
        elif improvement > 0:
            verdict = "IMPROVES OVER BASELINE BUT NEEDS WORK"
        else:
            verdict = "DOES NOT BEAT PERSISTENCE"

        print(
            f"{horizon:>4} | "
            f"XGBoost R2={xgb_r2:8.4f} | "
            f"MAE improvement={improvement:8.2f}% | "
            f"{verdict}"
        )

    print("\n" + "=" * 70)
    print("BASELINE + ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"\nSummary saved to:")
    print(summary_path)

    print("\nDetailed files saved under:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
