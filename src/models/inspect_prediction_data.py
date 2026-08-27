"""
Inspect multi-horizon AQI prediction files.

Purpose:
- Verify prediction file structure
- Check timestamp alignment
- Verify exact forecast horizons
- Detect duplicate timestamps
- Detect missing values
- Inspect origin AQI reconstruction
- Check gaps in target timestamps
- Check whether predictions are physically/plausibly bounded
- Compare horizon-specific prediction behaviour

This script is diagnostic only.
It does NOT train, tune, or modify any model.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "models"

FILES = {
    1: MODEL_DIR / "xgboost_1h_predictions.csv",
    6: MODEL_DIR / "xgboost_6h_predictions.csv",
    24: MODEL_DIR / "xgboost_24h_predictions.csv",
    72: MODEL_DIR / "xgboost_72h_predictions.csv",
}


# ======================================================================
# HELPERS
# ======================================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def subsection(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def inspect_file(horizon, path):
    section(f"INSPECTING {horizon}-HOUR PREDICTION FILE")

    print(f"File: {path}")

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        return None

    df = pd.read_csv(path)

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")

    required = [
        "timestamp",
        "target_timestamp",
        "actual_aqi",
        "predicted_aqi",
        "error",
        "absolute_error",
    ]

    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        print()
        print(f"WARNING: Missing columns: {missing_columns}")
        return df

    # --------------------------------------------------------------
    # Timestamp parsing
    # --------------------------------------------------------------

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"], errors="coerce"
    )

    print()
    print("TIMESTAMP VALIDATION")
    print(f"Invalid origin timestamps: {df['timestamp'].isna().sum()}")
    print(f"Invalid target timestamps: {df['target_timestamp'].isna().sum()}")

    valid_ts = df["timestamp"].notna() & df["target_timestamp"].notna()

    # --------------------------------------------------------------
    # Actual / prediction missing values
    # --------------------------------------------------------------

    subsection("MISSING VALUES")

    for col in required:
        if col in df.columns:
            print(f"{col:25s}: {df[col].isna().sum():5d}")

    # --------------------------------------------------------------
    # Exact forecast horizon
    # --------------------------------------------------------------

    subsection("FORECAST HORIZON VALIDATION")

    valid = df.loc[valid_ts].copy()

    valid["actual_horizon_hours"] = (
        valid["target_timestamp"] - valid["timestamp"]
    ).dt.total_seconds() / 3600

    horizon_counts = (
        valid["actual_horizon_hours"]
        .value_counts()
        .sort_index()
    )

    print("Observed horizon distribution:")
    print(horizon_counts.to_string())

    exact_count = (
        valid["actual_horizon_hours"] == horizon
    ).sum()

    incorrect_count = len(valid) - exact_count

    print()
    print(f"Expected horizon : {horizon} hours")
    print(f"Correct rows     : {exact_count:,}")
    print(f"Incorrect rows   : {incorrect_count:,}")

    if incorrect_count == 0:
        print("Horizon alignment: PASS")
    else:
        print("Horizon alignment: FAIL")

        print()
        print("Examples of incorrect horizon rows:")
        print(
            valid.loc[
                valid["actual_horizon_hours"] != horizon,
                [
                    "timestamp",
                    "target_timestamp",
                    "actual_horizon_hours",
                ],
            ]
            .head(10)
            .to_string(index=False)
        )

    # --------------------------------------------------------------
    # Duplicate origin timestamps
    # --------------------------------------------------------------

    subsection("DUPLICATE TIMESTAMPS")

    duplicate_origin = df["timestamp"].duplicated(keep=False)

    duplicate_target = df["target_timestamp"].duplicated(keep=False)

    print(
        f"Duplicate origin timestamps : "
        f"{duplicate_origin.sum():,}"
    )

    print(
        f"Duplicate target timestamps : "
        f"{duplicate_target.sum():,}"
    )

    if duplicate_origin.any():
        print()
        print("Duplicate origin examples:")
        print(
            df.loc[
                duplicate_origin,
                ["timestamp", "target_timestamp", "predicted_aqi"],
            ]
            .head(20)
            .to_string(index=False)
        )

    if duplicate_target.any():
        print()
        print("Duplicate target examples:")
        print(
            df.loc[
                duplicate_target,
                ["timestamp", "target_timestamp", "predicted_aqi"],
            ]
            .head(20)
            .to_string(index=False)
        )

    # --------------------------------------------------------------
    # Timestamp continuity
    # --------------------------------------------------------------

    subsection("ORIGIN TIMESTAMP CONTINUITY")

    sorted_df = df.sort_values("timestamp").copy()

    origin_diff = (
        sorted_df["timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    gap_counts = origin_diff.value_counts().sort_index()

    print("Origin timestamp interval distribution:")
    print(gap_counts.to_string())

    abnormal = sorted_df.loc[
        origin_diff.notna() & (origin_diff != 1),
        ["timestamp", "target_timestamp"],
    ].copy()

    print()
    print(f"Non-1-hour origin intervals: {len(abnormal):,}")

    if len(abnormal) > 0:
        abnormal = abnormal.copy()
        abnormal["previous_timestamp"] = sorted_df[
            "timestamp"
        ].shift(1).loc[abnormal.index]

        print()
        print("Examples:")
        print(
            abnormal[
                [
                    "previous_timestamp",
                    "timestamp",
                    "target_timestamp",
                ]
            ]
            .head(15)
            .to_string(index=False)
        )

    # --------------------------------------------------------------
    # Target continuity
    # --------------------------------------------------------------

    subsection("TARGET TIMESTAMP CONTINUITY")

    target_sorted = df.sort_values("target_timestamp").copy()

    target_diff = (
        target_sorted["target_timestamp"]
        .diff()
        .dt.total_seconds()
        / 3600
    )

    target_gap_counts = target_diff.value_counts().sort_index()

    print("Target timestamp interval distribution:")
    print(target_gap_counts.to_string())

    abnormal_target = target_sorted.loc[
        target_diff.notna() & (target_diff != 1),
        ["timestamp", "target_timestamp"],
    ].copy()

    print()
    print(f"Non-1-hour target intervals: {len(abnormal_target):,}")

    # --------------------------------------------------------------
    # Prediction error consistency
    # --------------------------------------------------------------

    subsection("ERROR CONSISTENCY")

    calculated_error = (
        df["predicted_aqi"] - df["actual_aqi"]
    )

    calculated_absolute_error = calculated_error.abs()

    error_difference = (
        calculated_error - df["error"]
    ).abs()

    absolute_error_difference = (
        calculated_absolute_error
        - df["absolute_error"]
    ).abs()

    error_ok = (
        error_difference.fillna(0) < 1e-6
    ).all()

    abs_error_ok = (
        absolute_error_difference.fillna(0) < 1e-6
    ).all()

    print(
        f"error = predicted - actual      : "
        f"{'PASS' if error_ok else 'FAIL'}"
    )

    print(
        f"absolute_error = |error|         : "
        f"{'PASS' if abs_error_ok else 'FAIL'}"
    )

    # --------------------------------------------------------------
    # Origin AQI reconstruction
    # --------------------------------------------------------------

    subsection("ORIGIN AQI RECONSTRUCTION")

    # For horizon > 1, origin AQI should normally be the AQI at
    # the prediction timestamp. We attempt to reconstruct it from
    # actual AQI values available in the prediction file.

    actual_lookup = (
        df[["timestamp", "actual_aqi"]]
        .dropna(subset=["timestamp"])
        .drop_duplicates("timestamp")
        .set_index("timestamp")["actual_aqi"]
    )

    df["reconstructed_origin_aqi"] = (
        df["timestamp"].map(actual_lookup)
    )

    missing_origin = df["reconstructed_origin_aqi"].isna()

    print(
        f"Rows where origin AQI can be reconstructed: "
        f"{(~missing_origin).sum():,}"
    )

    print(
        f"Rows where origin AQI CANNOT be reconstructed: "
        f"{missing_origin.sum():,}"
    )

    if missing_origin.any():
        print()
        print("Examples with missing reconstructed origin AQI:")
        print(
            df.loc[
                missing_origin,
                [
                    "timestamp",
                    "target_timestamp",
                    "actual_aqi",
                    "predicted_aqi",
                ],
            ]
            .head(15)
            .to_string(index=False)
        )

    # --------------------------------------------------------------
    # Prediction range
    # --------------------------------------------------------------

    subsection("PREDICTION DISTRIBUTION")

    prediction = df["predicted_aqi"].dropna()
    actual = df["actual_aqi"].dropna()

    if len(prediction) > 0:
        print("ACTUAL AQI")
        print(f"Min    : {actual.min():.3f}")
        print(f"Max    : {actual.max():.3f}")
        print(f"Mean   : {actual.mean():.3f}")
        print(f"Median : {actual.median():.3f}")
        print(f"Std    : {actual.std():.3f}")

        print()
        print("PREDICTED AQI")
        print(f"Min    : {prediction.min():.3f}")
        print(f"Max    : {prediction.max():.3f}")
        print(f"Mean   : {prediction.mean():.3f}")
        print(f"Median : {prediction.median():.3f}")
        print(f"Std    : {prediction.std():.3f}")

    # --------------------------------------------------------------
    # Negative / extreme predictions
    # --------------------------------------------------------------

    subsection("EXTREME PREDICTIONS")

    negative_predictions = df["predicted_aqi"] < 0

    print(
        f"Negative predictions: "
        f"{negative_predictions.sum():,}"
    )

    # AQI values in this dataset appear to be roughly 46–118,
    # so flag predictions substantially outside observed actual range.
    if len(actual) > 0:
        actual_min = actual.min()
        actual_max = actual.max()

        outside_actual_range = (
            (df["predicted_aqi"] < actual_min)
            | (df["predicted_aqi"] > actual_max)
        )

        print(
            f"Predictions outside observed actual range "
            f"({actual_min:.1f}–{actual_max:.1f}): "
            f"{outside_actual_range.sum():,}"
        )

        if outside_actual_range.any():
            print()
            print("Largest out-of-range predictions:")

            print(
                df.loc[
                    outside_actual_range,
                    [
                        "timestamp",
                        "target_timestamp",
                        "actual_aqi",
                        "predicted_aqi",
                        "error",
                        "absolute_error",
                    ],
                ]
                .sort_values(
                    "predicted_aqi",
                    ascending=False
                )
                .head(15)
                .to_string(index=False)
            )

    # --------------------------------------------------------------
    # Worst errors
    # --------------------------------------------------------------

    subsection("WORST 10 ERRORS")

    print(
        df[
            [
                "timestamp",
                "target_timestamp",
                "actual_aqi",
                "predicted_aqi",
                "error",
                "absolute_error",
            ]
        ]
        .sort_values("absolute_error", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------------
    # Save diagnostic copy
    # --------------------------------------------------------------

    output_dir = MODEL_DIR / "error_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_dir
        / f"prediction_data_inspection_{horizon}h.csv"
    )

    save_columns = [
        "timestamp",
        "target_timestamp",
        "actual_aqi",
        "predicted_aqi",
        "error",
        "absolute_error",
        "reconstructed_origin_aqi",
        "actual_horizon_hours",
    ]

    existing_save_columns = [
        c for c in save_columns if c in df.columns
    ]

    df[existing_save_columns].to_csv(
        output_file,
        index=False,
    )

    print()
    print(f"Diagnostic file saved:")
    print(output_file)

    return df


# ======================================================================
# CROSS-HORIZON COMPARISON
# ======================================================================

def cross_horizon_summary(results):
    section("CROSS-HORIZON DATA INTEGRITY SUMMARY")

    rows = []

    for horizon, df in results.items():

        if df is None:
            continue

        expected_horizon = horizon

        valid_horizon = (
            df["target_timestamp"]
            - df["timestamp"]
        ).dt.total_seconds() / 3600

        exact_horizon = (
            valid_horizon == expected_horizon
        )

        duplicate_origin = df["timestamp"].duplicated(
            keep=False
        ).sum()

        duplicate_target = df["target_timestamp"].duplicated(
            keep=False
        ).sum()

        missing_actual = df["actual_aqi"].isna().sum()
        missing_prediction = df["predicted_aqi"].isna().sum()

        origin_lookup = (
            df[["timestamp", "actual_aqi"]]
            .dropna(subset=["timestamp"])
            .drop_duplicates("timestamp")
            .set_index("timestamp")["actual_aqi"]
        )

        reconstructed_origin = df["timestamp"].map(
            origin_lookup
        )

        missing_origin = reconstructed_origin.isna().sum()

        rows.append(
            {
                "horizon": f"{horizon}h",
                "rows": len(df),
                "exact_horizon_rows": int(exact_horizon.sum()),
                "wrong_horizon_rows": int(
                    (~exact_horizon).sum()
                ),
                "duplicate_origin_rows": int(
                    duplicate_origin
                ),
                "duplicate_target_rows": int(
                    duplicate_target
                ),
                "missing_actual": int(
                    missing_actual
                ),
                "missing_prediction": int(
                    missing_prediction
                ),
                "missing_origin_aqi": int(
                    missing_origin
                ),
            }
        )

    summary = pd.DataFrame(rows)

    print(summary.to_string(index=False))

    output_file = (
        MODEL_DIR
        / "error_analysis"
        / "prediction_data_integrity_summary.csv"
    )

    summary.to_csv(output_file, index=False)

    print()
    print("Cross-horizon summary saved:")
    print(output_file)


# ======================================================================
# MAIN
# ======================================================================

def main():

    section("MULTI-HORIZON AQI PREDICTION DATA INSPECTION")

    print(f"Project root:  {PROJECT_ROOT}")
    print(f"Model directory: {MODEL_DIR}")

    results = {}

    for horizon, path in FILES.items():
        results[horizon] = inspect_file(
            horizon,
            path,
        )

    cross_horizon_summary(results)

    section("INSPECTION COMPLETED")

    print()
    print("IMPORTANT:")
    print("This script is diagnostic only.")
    print("No model was trained or modified.")
    print("Review the integrity summary before changing the forecasting architecture.")


if __name__ == "__main__":
    main()