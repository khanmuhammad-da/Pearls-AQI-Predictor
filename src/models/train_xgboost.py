from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed" / "model_ready"
MODEL_DIR = BASE_DIR / "data" / "processed" / "models"

TRAIN_PATH = DATA_DIR / "train_ready.csv"
VALIDATION_PATH = DATA_DIR / "validation_ready.csv"
TEST_PATH = DATA_DIR / "test_ready.csv"

MODEL_PATH = MODEL_DIR / "xgboost.joblib"
RESULTS_PATH = MODEL_DIR / "xgboost_results.csv"
PREDICTIONS_PATH = MODEL_DIR / "xgboost_predictions.csv"
FEATURE_IMPORTANCE_PATH = (
    MODEL_DIR / "xgboost_feature_importance.csv"
)

TARGET = "target_aqi_next_1h"

EXCLUDED_COLUMNS = {
    "timestamp",
    "city",
    "country",
    "latitude",
    "longitude",
    TARGET,
}


# ============================================================
# PRINT HELPERS
# ============================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_section(title: str) -> None:
    print()
    print(title)
    print("-" * 70)


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(
    path: Path,
    name: str,
) -> pd.DataFrame:

    df = pd.read_csv(path)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"]
        )

    print_section(
        f"{name.upper()} VALIDATION"
    )

    print(
        f"Rows:       {len(df):,}"
    )

    print(
        f"Columns:    {len(df.columns)}"
    )

    if "timestamp" in df.columns:
        print(
            f"Start:      {df['timestamp'].min()}"
        )

        print(
            f"End:        {df['timestamp'].max()}"
        )

    print(
        f"Target NaNs: "
        f"{df[TARGET].isna().sum()}"
    )

    print(
        f"Duplicate timestamps: "
        f"{df['timestamp'].duplicated().sum()}"
    )

    return df


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    y_true: pd.Series,
    predictions: np.ndarray,
) -> dict:

    errors = predictions - y_true

    mae = mean_absolute_error(
        y_true,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions,
        )
    )

    r2 = r2_score(
        y_true,
        predictions,
    )

    bias = np.mean(errors)

    max_abs_error = np.max(
        np.abs(errors)
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "Maximum absolute error": max_abs_error,
    }


def print_metrics(
    dataset_name: str,
    model_name: str,
    metrics: dict,
) -> None:

    print()
    print(
        f"{dataset_name.upper()} — "
        f"{model_name.upper()}"
    )

    print("-" * 70)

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
        f"{metrics['Maximum absolute error']:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print_header(
        "AQI XGBOOST REGRESSION MODEL"
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print(
        "Loading model-ready datasets..."
    )

    train_df = load_dataset(
        TRAIN_PATH,
        "Train",
    )

    validation_df = load_dataset(
        VALIDATION_PATH,
        "Validation",
    )

    test_df = load_dataset(
        TEST_PATH,
        "Test",
    )

    # --------------------------------------------------------
    # FEATURE PREPARATION
    # --------------------------------------------------------

    print_header(
        "FEATURE PREPARATION"
    )

    feature_columns = [
        column
        for column in train_df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    X_train = train_df[
        feature_columns
    ].copy()

    X_validation = validation_df[
        feature_columns
    ].copy()

    X_test = test_df[
        feature_columns
    ].copy()

    y_train = train_df[
        TARGET
    ].copy()

    y_validation = validation_df[
        TARGET
    ].copy()

    y_test = test_df[
        TARGET
    ].copy()

    print(
        f"Training samples:   "
        f"{len(X_train):,}"
    )

    print(
        f"Validation samples: "
        f"{len(X_validation):,}"
    )

    print(
        f"Test samples:       "
        f"{len(X_test):,}"
    )

    print(
        f"Number of features:  "
        f"{len(feature_columns)}"
    )

    # --------------------------------------------------------
    # FEATURE VALIDATION
    # --------------------------------------------------------

    print_header(
        "FEATURE VALIDATION"
    )

    print(
        f"Training features:   "
        f"{X_train.shape[1]}"
    )

    print(
        f"Validation features: "
        f"{X_validation.shape[1]}"
    )

    print(
        f"Test features:       "
        f"{X_test.shape[1]}"
    )

    if list(X_train.columns) != list(
        X_validation.columns
    ):
        raise ValueError(
            "Training and validation features do not match."
        )

    if list(X_train.columns) != list(
        X_test.columns
    ):
        raise ValueError(
            "Training and test features do not match."
        )

    print(
        "Feature consistency: PASS"
    )

    non_numeric = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    if non_numeric:
        raise TypeError(
            "Non-numeric model features found: "
            f"{non_numeric}"
        )

    print(
        "All model features numeric: PASS"
    )

    leakage_columns = [
        column
        for column in feature_columns
        if column in EXCLUDED_COLUMNS
    ]

    if leakage_columns:
        raise ValueError(
            "Potential leakage columns found: "
            f"{leakage_columns}"
        )

    print(
        "Excluded-column leakage check: PASS"
    )

    # --------------------------------------------------------
    # VERIFY EUROPEAN AQI
    # --------------------------------------------------------

    print_header(
        "AQI FEATURE CHECK"
    )

    if "european_aqi" not in feature_columns:
        raise ValueError(
            "european_aqi is missing from model features."
        )

    print(
        "Primary current-AQI feature: "
        "european_aqi"
    )

    print(
        "Target: "
        "target_aqi_next_1h"
    )

    print(
        "Forecast relationship:"
    )

    print(
        "european_aqi(t) → european_aqi(t+1)"
    )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    print_header(
        "MISSING VALUE CHECK"
    )

    print(
        f"Train missing values:       "
        f"{X_train.isna().sum().sum()}"
    )

    print(
        f"Validation missing values:  "
        f"{X_validation.isna().sum().sum()}"
    )

    print(
        f"Test missing values:        "
        f"{X_test.isna().sum().sum()}"
    )

    # --------------------------------------------------------
    # TARGET INFORMATION
    # --------------------------------------------------------

    print_header(
        "TARGET INFORMATION"
    )

    print(
        f"Target column:    "
        f"{TARGET}"
    )

    print(
        "Forecast horizon: 1 hour"
    )

    print(
        "Model:             XGBoost Regressor"
    )

    # --------------------------------------------------------
    # MODEL PIPELINE
    # --------------------------------------------------------

    print_header(
        "MODEL PIPELINE"
    )

    print(
        "1. Median imputation"
    )

    print(
        "2. XGBRegressor"
    )

    print(
        "3. No feature scaling required"
    )

    # --------------------------------------------------------
    # XGBOOST MODEL
    # --------------------------------------------------------

    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "model",
                XGBRegressor(
                    n_estimators=500,
                    learning_rate=0.03,
                    max_depth=5,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.0,
                    reg_lambda=1.0,
                    objective="reg:squarederror",
                    eval_metric="mae",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print_header(
        "TRAINING"
    )

    print(
        "XGBoost training started..."
    )

    model.fit(
        X_train,
        y_train,
    )

    print(
        "XGBoost training: PASS"
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    print_header(
        "GENERATING PREDICTIONS"
    )

    train_predictions = model.predict(
        X_train
    )

    validation_predictions = model.predict(
        X_validation
    )

    test_predictions = model.predict(
        X_test
    )

    print(
        "Predictions generated: PASS"
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    print_header(
        "MODEL EVALUATION"
    )

    train_metrics = evaluate_model(
        y_train,
        train_predictions,
    )

    validation_metrics = evaluate_model(
        y_validation,
        validation_predictions,
    )

    test_metrics = evaluate_model(
        y_test,
        test_predictions,
    )

    print_metrics(
        "Train",
        "XGBoost",
        train_metrics,
    )

    print_metrics(
        "Validation",
        "XGBoost",
        validation_metrics,
    )

    print_metrics(
        "Test",
        "XGBoost",
        test_metrics,
    )

    # --------------------------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------------------------

    print_header(
        "BASELINE COMPARISON"
    )

    print(
        "Persistence baseline:"
    )

    print(
        "AQI(t+1) = AQI(t)"
    )

    baseline_train_predictions = (
        train_df[
            "european_aqi"
        ].values
    )

    baseline_validation_predictions = (
        validation_df[
            "european_aqi"
        ].values
    )

    baseline_test_predictions = (
        test_df[
            "european_aqi"
        ].values
    )

    baseline_train_metrics = evaluate_model(
        y_train,
        baseline_train_predictions,
    )

    baseline_validation_metrics = evaluate_model(
        y_validation,
        baseline_validation_predictions,
    )

    baseline_test_metrics = evaluate_model(
        y_test,
        baseline_test_predictions,
    )

    print_metrics(
        "Train",
        "Persistence Baseline",
        baseline_train_metrics,
    )

    print_metrics(
        "Validation",
        "Persistence Baseline",
        baseline_validation_metrics,
    )

    print_metrics(
        "Test",
        "Persistence Baseline",
        baseline_test_metrics,
    )

    # --------------------------------------------------------
    # LINEAR REGRESSION COMPARISON
    # --------------------------------------------------------

    print_header(
        "MODEL COMPARISON"
    )

    print(
        "Previously obtained Linear Regression "
        "test performance:"
    )

    print(
        "MAE:  0.5847"
    )

    print(
        "RMSE: 1.1321"
    )

    print(
        "R²:   0.9920"
    )

    print()

    print(
        "Current XGBoost performance:"
    )

    print(
        f"MAE:  {test_metrics['MAE']:.4f}"
    )

    print(
        f"RMSE: {test_metrics['RMSE']:.4f}"
    )

    print(
        f"R²:   {test_metrics['R2']:.4f}"
    )

    # --------------------------------------------------------
    # IMPROVEMENT VS BASELINE
    # --------------------------------------------------------

    print_header(
        "XGBOOST VS BASELINE"
    )

    train_improvement = (
        (
            baseline_train_metrics["MAE"]
            - train_metrics["MAE"]
        )
        / baseline_train_metrics["MAE"]
        * 100
    )

    validation_improvement = (
        (
            baseline_validation_metrics["MAE"]
            - validation_metrics["MAE"]
        )
        / baseline_validation_metrics["MAE"]
        * 100
    )

    test_improvement = (
        (
            baseline_test_metrics["MAE"]
            - test_metrics["MAE"]
        )
        / baseline_test_metrics["MAE"]
        * 100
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
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    print_header(
        "FEATURE IMPORTANCE"
    )

    xgb_model = model.named_steps[
        "model"
    ]

    importances = (
        xgb_model.feature_importances_
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": importances,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    importance_df[
        "importance_percentage"
    ] = (
        importance_df["importance"] * 100
    )

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    print_header(
        "SAVING RESULTS"
    )

    results = pd.DataFrame(
        [
            {
                "model": "xgboost",
                "dataset": "train",
                "samples": len(y_train),
                "mae": train_metrics["MAE"],
                "rmse": train_metrics["RMSE"],
                "r2": train_metrics["R2"],
                "bias": train_metrics["Bias"],
                "max_abs_error": train_metrics[
                    "Maximum absolute error"
                ],
            },
            {
                "model": "xgboost",
                "dataset": "validation",
                "samples": len(y_validation),
                "mae": validation_metrics["MAE"],
                "rmse": validation_metrics["RMSE"],
                "r2": validation_metrics["R2"],
                "bias": validation_metrics["Bias"],
                "max_abs_error": validation_metrics[
                    "Maximum absolute error"
                ],
            },
            {
                "model": "xgboost",
                "dataset": "test",
                "samples": len(y_test),
                "mae": test_metrics["MAE"],
                "rmse": test_metrics["RMSE"],
                "r2": test_metrics["R2"],
                "bias": test_metrics["Bias"],
                "max_abs_error": test_metrics[
                    "Maximum absolute error"
                ],
            },
            {
                "model": "persistence_baseline",
                "dataset": "train",
                "samples": len(y_train),
                "mae": baseline_train_metrics["MAE"],
                "rmse": baseline_train_metrics["RMSE"],
                "r2": baseline_train_metrics["R2"],
                "bias": baseline_train_metrics["Bias"],
                "max_abs_error": baseline_train_metrics[
                    "Maximum absolute error"
                ],
            },
            {
                "model": "persistence_baseline",
                "dataset": "validation",
                "samples": len(y_validation),
                "mae": baseline_validation_metrics["MAE"],
                "rmse": baseline_validation_metrics["RMSE"],
                "r2": baseline_validation_metrics["R2"],
                "bias": baseline_validation_metrics["Bias"],
                "max_abs_error": baseline_validation_metrics[
                    "Maximum absolute error"
                ],
            },
            {
                "model": "persistence_baseline",
                "dataset": "test",
                "samples": len(y_test),
                "mae": baseline_test_metrics["MAE"],
                "rmse": baseline_test_metrics["RMSE"],
                "r2": baseline_test_metrics["R2"],
                "bias": baseline_test_metrics["Bias"],
                "max_abs_error": baseline_test_metrics[
                    "Maximum absolute error"
                ],
            },
        ]
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            "timestamp": test_df[
                "timestamp"
            ],
            "current_european_aqi": test_df[
                "european_aqi"
            ].values,
            "actual_aqi": y_test.values,
            "predicted_aqi": test_predictions,
            "error": (
                test_predictions
                - y_test.values
            ),
            "absolute_error": np.abs(
                test_predictions
                - y_test.values
            ),
        }
    )

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance_df.to_csv(
        FEATURE_IMPORTANCE_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print(
        f"Results saved to: "
        f"{RESULTS_PATH}"
    )

    print(
        f"Model saved to: "
        f"{MODEL_PATH}"
    )

    print(
        f"Predictions saved to: "
        f"{PREDICTIONS_PATH}"
    )

    print(
        f"Feature importance saved to: "
        f"{FEATURE_IMPORTANCE_PATH}"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_header(
        "XGBOOST SUMMARY"
    )

    print(
        f"Features:              "
        f"{len(feature_columns)}"
    )

    print(
        f"Training samples:      "
        f"{len(y_train):,}"
    )

    print(
        f"Validation samples:    "
        f"{len(y_validation):,}"
    )

    print(
        f"Test samples:          "
        f"{len(y_test):,}"
    )

    print()

    print(
        f"Test MAE:              "
        f"{test_metrics['MAE']:.4f}"
    )

    print(
        f"Test RMSE:             "
        f"{test_metrics['RMSE']:.4f}"
    )

    print(
        f"Test R²:               "
        f"{test_metrics['R2']:.4f}"
    )

    print(
        f"Test Bias:             "
        f"{test_metrics['Bias']:.4f}"
    )

    print()

    print(
        f"Persistence Test MAE:  "
        f"{baseline_test_metrics['MAE']:.4f}"
    )

    print(
        f"MAE improvement:       "
        f"{test_improvement:.2f}%"
    )

    print()

    print(
        "Linear Regression Test MAE: "
        "0.5847"
    )

    print(
        "Compare XGBoost against this "
        "to select the final model."
    )

    print_header(
        "XGBOOST COMPLETED"
    )


if __name__ == "__main__":
    main()