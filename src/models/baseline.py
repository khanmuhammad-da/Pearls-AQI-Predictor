from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed/model_ready")
OUTPUT_DIR = Path("data/processed/models")

TRAIN_FILE = DATA_DIR / "train_ready.csv"
VALIDATION_FILE = DATA_DIR / "validation_ready.csv"
TEST_FILE = DATA_DIR / "test_ready.csv"

TARGET_COLUMN = "target_aqi_next_1h"

# Persistence baseline:
# AQI at t+1 is predicted as AQI at t
PERSISTENCE_FEATURE = "european_aqi"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    """Load train, validation and test datasets."""

    print("Loading model-ready datasets...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    test = pd.read_csv(TEST_FILE)

    return train, validation, test


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:
    """Calculate regression evaluation metrics."""

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    bias = np.mean(
        y_pred - y_true
    )

    max_error = np.max(
        np.abs(y_pred - y_true)
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "Max_Absolute_Error": max_error,
    }


# ============================================================
# PERSISTENCE BASELINE
# ============================================================

def evaluate_persistence(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> dict:
    """
    Persistence forecast.

    Prediction:
        AQI(t+1) = AQI(t)

    This is our most important baseline because
    AQI is strongly autocorrelated.
    """

    y_true = dataframe[TARGET_COLUMN]

    y_pred = dataframe[PERSISTENCE_FEATURE]

    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    print()
    print("=" * 70)
    print(f"{dataset_name.upper()} — PERSISTENCE BASELINE")
    print("=" * 70)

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
        f"{metrics['Max_Absolute_Error']:.4f}"
    )

    return metrics


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results: dict):
    """Save baseline metrics."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(
        results
    )

    output_file = (
        OUTPUT_DIR /
        "baseline_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        f"Baseline results saved to: "
        f"{output_file}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("AQI FORECASTING BASELINE")
    print("=" * 70)

    train, validation, test = load_data()

    print()
    print("Dataset sizes")
    print("-" * 70)

    print(
        f"Train:       {len(train):,}"
    )

    print(
        f"Validation:  {len(validation):,}"
    )

    print(
        f"Test:        {len(test):,}"
    )

    print()
    print("Target")
    print("-" * 70)

    print(
        f"Target column: {TARGET_COLUMN}"
    )

    print(
        "Forecast horizon: 1 hour"
    )

    print(
        "Baseline: AQI(t+1) = AQI(t)"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_metrics = evaluate_persistence(
        train,
        "train",
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    validation_metrics = evaluate_persistence(
        validation,
        "validation",
    )

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    test_metrics = evaluate_persistence(
        test,
        "test",
    )

    # --------------------------------------------------------
    # RESULTS TABLE
    # --------------------------------------------------------

    results = [
        {
            "model": "Persistence",
            "dataset": "train",
            **train_metrics,
        },
        {
            "model": "Persistence",
            "dataset": "validation",
            **validation_metrics,
        },
        {
            "model": "Persistence",
            "dataset": "test",
            **test_metrics,
        },
    ]

    save_results(results)

    print()
    print("=" * 70)
    print("BASELINE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()