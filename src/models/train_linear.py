from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_PATH = Path("data/processed/model_ready/train_ready.csv")
VALIDATION_PATH = Path("data/processed/model_ready/validation_ready.csv")
TEST_PATH = Path("data/processed/model_ready/test_ready.csv")

MODEL_DIR = Path("data/processed/models")
MODEL_PATH = MODEL_DIR / "linear_regression.joblib"
RESULTS_PATH = MODEL_DIR / "linear_results.csv"
PREDICTIONS_PATH = MODEL_DIR / "linear_predictions.csv"
COEFFICIENTS_PATH = MODEL_DIR / "linear_coefficients.csv"

TARGET_COLUMN = "target_aqi_next_1h"

# These columns must never be used as model features.
EXCLUDED_COLUMNS = [
    "timestamp",
    "city",
    "country",
    "latitude",
    "longitude",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title: str) -> None:
    """Print a formatted section heading."""

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_subsection(title: str) -> None:
    """Print a formatted subsection heading."""

    print()
    print(title)
    print("-" * 70)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a CSV dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


def validate_dataset(
    df: pd.DataFrame,
    name: str,
) -> None:
    """Validate basic dataset structure."""

    print_subsection(f"{name.upper()} VALIDATION")

    print(f"Rows:       {len(df):,}")
    print(f"Columns:    {len(df.columns)}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"{TARGET_COLUMN} not found in {name} dataset."
        )

    if "timestamp" in df.columns:
        timestamp = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
        )

        print(
            f"Start:      {timestamp.min()}"
        )
        print(
            f"End:        {timestamp.max()}"
        )

    target_missing = df[TARGET_COLUMN].isna().sum()

    print(
        f"Target NaNs: {target_missing}"
    )

    if target_missing > 0:
        raise ValueError(
            f"{name} contains {target_missing} missing target values."
        )

    if "timestamp" in df.columns:
        duplicate_timestamps = df["timestamp"].duplicated().sum()

        print(
            f"Duplicate timestamps: "
            f"{duplicate_timestamps}"
        )

        if duplicate_timestamps > 0:
            raise ValueError(
                f"{name} contains duplicate timestamps."
            )


def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate model features and target.

    Explicitly excludes metadata, timestamp, and target.
    """

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    y = df[TARGET_COLUMN].copy()

    columns_to_drop = [
        column
        for column in EXCLUDED_COLUMNS
        if column in df.columns
    ]

    columns_to_drop.append(TARGET_COLUMN)

    X = df.drop(
        columns=columns_to_drop,
        errors="ignore",
    ).copy()

    return X, y


def validate_features(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
) -> None:
    """Validate feature consistency and numeric data."""

    print_section("FEATURE VALIDATION")

    print(
        f"Training features:   {X_train.shape[1]}"
    )
    print(
        f"Validation features: {X_validation.shape[1]}"
    )
    print(
        f"Test features:       {X_test.shape[1]}"
    )

    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError(
            "Training and validation feature columns do not match."
        )

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and test feature columns do not match."
        )

    print(
        "Feature consistency: PASS"
    )

    # Check for non-numeric columns.
    non_numeric_train = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    non_numeric_validation = X_validation.select_dtypes(
        exclude="number"
    ).columns.tolist()

    non_numeric_test = X_test.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if non_numeric_train:
        raise ValueError(
            "Non-numeric training features found: "
            f"{non_numeric_train}"
        )

    if non_numeric_validation:
        raise ValueError(
            "Non-numeric validation features found: "
            f"{non_numeric_validation}"
        )

    if non_numeric_test:
        raise ValueError(
            "Non-numeric test features found: "
            f"{non_numeric_test}"
        )

    print(
        "All model features numeric: PASS"
    )

    # Explicit timestamp protection.
    forbidden_features = [
        column
        for column in X_train.columns
        if column in EXCLUDED_COLUMNS
    ]

    if forbidden_features:
        raise ValueError(
            "Excluded columns accidentally included as features: "
            f"{forbidden_features}"
        )

    print(
        "Excluded-column leakage check: PASS"
    )


def calculate_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate regression metrics."""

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

    max_abs_error = np.max(
        np.abs(
            y_pred - y_true
        )
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "Max_Absolute_Error": max_abs_error,
    }


def print_metrics(
    dataset_name: str,
    metrics: dict[str, float],
) -> None:
    """Print evaluation metrics."""

    print_subsection(
        f"{dataset_name.upper()} — LINEAR REGRESSION"
    )

    print(
        f"MAE:                  "
        f"{metrics['MAE']:.4f}"
    )

    print(
        f"RMSE:                 "
        f"{metrics['RMSE']:.4f}"
    )

    print(
        f"R²:                   "
        f"{metrics['R2']:.4f}"
    )

    print(
        f"Bias:                 "
        f"{metrics['Bias']:.4f}"
    )

    print(
        f"Maximum absolute error: "
        f"{metrics['Max_Absolute_Error']:.4f}"
    )


def save_predictions(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    train_pred: np.ndarray,
    validation_pred: np.ndarray,
    test_pred: np.ndarray,
) -> None:
    """Save predictions for all datasets."""

    records = []

    datasets = [
        ("train", train, train_pred),
        ("validation", validation, validation_pred),
        ("test", test, test_pred),
    ]

    for dataset_name, df, predictions in datasets:

        timestamps = (
            df["timestamp"]
            if "timestamp" in df.columns
            else pd.Series(
                range(len(df))
            )
        )

        for timestamp, actual, prediction in zip(
            timestamps,
            df[TARGET_COLUMN],
            predictions,
        ):
            records.append(
                {
                    "dataset": dataset_name,
                    "timestamp": timestamp,
                    "actual_aqi": actual,
                    "predicted_aqi": prediction,
                    "error": prediction - actual,
                    "absolute_error": abs(
                        prediction - actual
                    ),
                }
            )

    predictions_df = pd.DataFrame(
        records
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print(
        f"Predictions saved to: "
        f"{PREDICTIONS_PATH}"
    )


def save_coefficients(
    model: Pipeline,
    feature_names: list[str],
) -> None:
    """Save linear regression coefficients."""

    linear_model = model.named_steps[
        "model"
    ]

    scaler = model.named_steps[
        "scaler"
    ]

    coefficients = linear_model.coef_

    coefficients_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(
                coefficients
            ),
        }
    )

    # The model uses standardized features.
    # Therefore coefficient magnitude is directly
    # comparable across features.
    coefficients_df = coefficients_df.sort_values(
        "absolute_coefficient",
        ascending=False,
    ).reset_index(drop=True)

    coefficients_df["standardized_coefficient"] = (
        coefficients_df["coefficient"]
    )

    coefficients_df.to_csv(
        COEFFICIENTS_PATH,
        index=False,
    )

    print(
        f"Coefficients saved to: "
        f"{COEFFICIENTS_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print_section(
        "AQI LINEAR REGRESSION MODEL"
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print(
        "Loading model-ready datasets..."
    )

    train = load_dataset(
        TRAIN_PATH
    )

    validation = load_dataset(
        VALIDATION_PATH
    )

    test = load_dataset(
        TEST_PATH
    )

    # --------------------------------------------------------
    # DATASET VALIDATION
    # --------------------------------------------------------

    print_section(
        "DATASET VALIDATION"
    )

    validate_dataset(
        train,
        "train",
    )

    validate_dataset(
        validation,
        "validation",
    )

    validate_dataset(
        test,
        "test",
    )

    # --------------------------------------------------------
    # PREPARE FEATURES
    # --------------------------------------------------------

    print_section(
        "FEATURE PREPARATION"
    )

    X_train, y_train = prepare_features(
        train
    )

    X_validation, y_validation = prepare_features(
        validation
    )

    X_test, y_test = prepare_features(
        test
    )

    print(
        f"Training samples:   {X_train.shape[0]:,}"
    )

    print(
        f"Validation samples: {X_validation.shape[0]:,}"
    )

    print(
        f"Test samples:       {X_test.shape[0]:,}"
    )

    print(
        f"Number of features:  {X_train.shape[1]}"
    )

    # --------------------------------------------------------
    # FEATURE VALIDATION
    # --------------------------------------------------------

    validate_features(
        X_train,
        X_validation,
        X_test,
    )

    # --------------------------------------------------------
    # DISPLAY FEATURES
    # --------------------------------------------------------

    print_subsection(
        "MODEL FEATURES"
    )

    for i, feature in enumerate(
        X_train.columns,
        start=1,
    ):
        print(
            f"{i:3}. {feature}"
        )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    print_section(
        "MISSING VALUE CHECK"
    )

    print(
        f"Train missing values:       "
        f"{X_train.isna().sum().sum():,}"
    )

    print(
        f"Validation missing values:  "
        f"{X_validation.isna().sum().sum():,}"
    )

    print(
        f"Test missing values:        "
        f"{X_test.isna().sum().sum():,}"
    )

    # --------------------------------------------------------
    # TARGET INFORMATION
    # --------------------------------------------------------

    print_section(
        "TARGET INFORMATION"
    )

    print(
        f"Target column:    "
        f"{TARGET_COLUMN}"
    )

    print(
        "Forecast horizon: 1 hour"
    )

    print(
        "Model:             Linear Regression"
    )

    # --------------------------------------------------------
    # BUILD PIPELINE
    # --------------------------------------------------------

    print_section(
        "MODEL PIPELINE"
    )

    print(
        "1. Median imputation"
    )

    print(
        "2. StandardScaler"
    )

    print(
        "3. LinearRegression"
    )

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                LinearRegression(),
            ),
        ]
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print_section(
        "TRAINING"
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "Linear Regression training: PASS"
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    print_section(
        "GENERATING PREDICTIONS"
    )

    train_pred = model.predict(
        X_train
    )

    validation_pred = model.predict(
        X_validation
    )

    test_pred = model.predict(
        X_test
    )

    print(
        "Predictions generated: PASS"
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    train_metrics = calculate_metrics(
        y_train,
        train_pred,
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_pred,
    )

    test_metrics = calculate_metrics(
        y_test,
        test_pred,
    )

    # --------------------------------------------------------
    # PRINT METRICS
    # --------------------------------------------------------

    print_section(
        "MODEL EVALUATION"
    )

    print_metrics(
        "Train",
        train_metrics,
    )

    print_metrics(
        "Validation",
        validation_metrics,
    )

    print_metrics(
        "Test",
        test_metrics,
    )

    # --------------------------------------------------------
    # COMPARE WITH PERSISTENCE BASELINE
    # --------------------------------------------------------

    print_section(
        "BASELINE COMPARISON"
    )

    print(
        "Persistence baseline:"
    )

    print(
        "AQI(t+1) = AQI(t)"
    )

    # For the current 1-hour forecasting problem,
    # the current European AQI is the persistence prediction.
    #
    # IMPORTANT:
    # We use the model-ready datasets after cleaning.
    # european_aqi is available in the feature set.

    baseline_train_pred = train["european_aqi"].values
    baseline_validation_pred = validation["european_aqi"].values
    baseline_test_pred = test["european_aqi"].values

    baseline_train_metrics = calculate_metrics(
        y_train,
        baseline_train_pred,
    )

    baseline_validation_metrics = calculate_metrics(
        y_validation,
        baseline_validation_pred,
    )

    baseline_test_metrics = calculate_metrics(
        y_test,
        baseline_test_pred,
    )

    print_metrics(
        "Train — Persistence Baseline",
        baseline_train_metrics,
    )

    print_metrics(
        "Validation — Persistence Baseline",
        baseline_validation_metrics,
    )

    print_metrics(
        "Test — Persistence Baseline",
        baseline_test_metrics,
    )

    # --------------------------------------------------------
    # IMPROVEMENT OVER BASELINE
    # --------------------------------------------------------

    print_section(
        "LINEAR REGRESSION VS BASELINE"
    )

    def improvement(
        baseline_mae: float,
        model_mae: float,
    ) -> float:

        if baseline_mae == 0:
            return 0.0

        return (
            (baseline_mae - model_mae)
            / baseline_mae
            * 100
        )

    train_improvement = improvement(
        baseline_train_metrics["MAE"],
        train_metrics["MAE"],
    )

    validation_improvement = improvement(
        baseline_validation_metrics["MAE"],
        validation_metrics["MAE"],
    )

    test_improvement = improvement(
        baseline_test_metrics["MAE"],
        test_metrics["MAE"],
    )

    print(
        f"Train MAE improvement:       "
        f"{train_improvement:.2f}%"
    )

    print(
        f"Validation MAE improvement:  "
        f"{validation_improvement:.2f}%"
    )

    print(
        f"Test MAE improvement:        "
        f"{test_improvement:.2f}%"
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    print_section(
        "SAVING RESULTS"
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.DataFrame(
        [
            {
                "model": "linear_regression",
                "dataset": "train",
                **train_metrics,
            },
            {
                "model": "linear_regression",
                "dataset": "validation",
                **validation_metrics,
            },
            {
                "model": "linear_regression",
                "dataset": "test",
                **test_metrics,
            },
            {
                "model": "persistence_baseline",
                "dataset": "train",
                **baseline_train_metrics,
            },
            {
                "model": "persistence_baseline",
                "dataset": "validation",
                **baseline_validation_metrics,
            },
            {
                "model": "persistence_baseline",
                "dataset": "test",
                **baseline_test_metrics,
            },
        ]
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print(
        f"Results saved to: "
        f"{RESULTS_PATH}"
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print(
        f"Model saved to: "
        f"{MODEL_PATH}"
    )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    save_predictions(
        train,
        validation,
        test,
        train_pred,
        validation_pred,
        test_pred,
    )

    # --------------------------------------------------------
    # SAVE COEFFICIENTS
    # --------------------------------------------------------

    save_coefficients(
        model,
        X_train.columns.tolist(),
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_section(
        "LINEAR REGRESSION SUMMARY"
    )

    print(
        f"Features:              "
        f"{X_train.shape[1]}"
    )

    print(
        f"Training samples:      "
        f"{len(X_train):,}"
    )

    print(
        f"Validation samples:    "
        f"{len(X_validation):,}"
    )

    print(
        f"Test samples:          "
        f"{len(X_test):,}"
    )

    print()
    print(
        "Test MAE:              "
        f"{test_metrics['MAE']:.4f}"
    )

    print(
        "Test RMSE:             "
        f"{test_metrics['RMSE']:.4f}"
    )

    print(
        "Test R²:               "
        f"{test_metrics['R2']:.4f}"
    )

    print(
        "Test Bias:             "
        f"{test_metrics['Bias']:.4f}"
    )

    print()
    print(
        "Persistence Test MAE:  "
        f"{baseline_test_metrics['MAE']:.4f}"
    )

    print(
        "MAE improvement:       "
        f"{test_improvement:.2f}%"
    )

    print()
    print("=" * 70)
    print(
        "LINEAR REGRESSION COMPLETED"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()