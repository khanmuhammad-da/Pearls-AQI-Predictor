"""
XGBoost Hyperparameter Tuning
=============================

AQI Forecasting Project

Purpose:
    Tune XGBoost for 1-hour-ahead European AQI forecasting.

Important:
    - Training set is used for fitting.
    - Validation set is used for hyperparameter selection.
    - Test set is NOT used during tuning.
    - Final test evaluation is performed only after the best parameters
      have been selected.

Target:
    target_aqi_next_1h

Primary AQI representation:
    european_aqi
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed/model_ready")
MODEL_DIR = Path("data/processed/models")

TRAIN_FILE = DATA_DIR / "train_ready.csv"
VALIDATION_FILE = DATA_DIR / "validation_ready.csv"
TEST_FILE = DATA_DIR / "test_ready.csv"

RESULTS_FILE = MODEL_DIR / "xgboost_tuning_results.csv"
MODEL_FILE = MODEL_DIR / "xgboost_tuned.joblib"
PREDICTIONS_FILE = MODEL_DIR / "xgboost_tuned_predictions.csv"

TARGET = "target_aqi_next_1h"

# Columns that must never be used as model features
EXCLUDED_COLUMNS = {
    TARGET,
    "timestamp",
    "city",
    "country",
    "latitude",
    "longitude",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_subsection(title):
    print()
    print(title)
    print("-" * 70)


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    bias = np.mean(y_pred - y_true)

    max_error = np.max(
        np.abs(y_pred - y_true)
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "MaxAbsError": max_error,
    }


def print_metrics(name, metrics):
    print()
    print(f"{name}")
    print("-" * 70)

    print(f"MAE:                  {metrics['MAE']:.4f}")
    print(f"RMSE:                 {metrics['RMSE']:.4f}")
    print(f"R²:                   {metrics['R2']:.4f}")
    print(f"Bias:                 {metrics['Bias']:.4f}")
    print(
        f"Maximum absolute error: "
        f"{metrics['MaxAbsError']:.4f}"
    )


def validate_dataset(df, name):
    print_subsection(f"{name.upper()} VALIDATION")

    print(f"Rows:       {len(df):,}")
    print(f"Columns:    {len(df.columns)}")

    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(df["timestamp"])

        print(f"Start:      {timestamps.min()}")
        print(f"End:        {timestamps.max()}")

        duplicate_timestamps = timestamps.duplicated().sum()

        print(
            f"Duplicate timestamps: "
            f"{duplicate_timestamps}"
        )

    target_missing = df[TARGET].isna().sum()

    print(f"Target NaNs: {target_missing}")

    if target_missing > 0:
        raise ValueError(
            f"{name} contains missing target values."
        )


def prepare_features(df):
    """
    Select only model features.

    The European AQI remains the primary current AQI feature.
    """

    feature_columns = [
        col
        for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    return X, y, feature_columns


def check_features(X_train, X_val, X_test):
    print_section("FEATURE VALIDATION")

    train_features = list(X_train.columns)
    validation_features = list(X_val.columns)
    test_features = list(X_test.columns)

    print(
        f"Training features:   {len(train_features)}"
    )
    print(
        f"Validation features: {len(validation_features)}"
    )
    print(
        f"Test features:       {len(test_features)}"
    )

    if train_features != validation_features:
        raise ValueError(
            "Training and validation features do not match."
        )

    if train_features != test_features:
        raise ValueError(
            "Training and test features do not match."
        )

    print("Feature consistency: PASS")

    non_numeric = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    if non_numeric:
        raise TypeError(
            f"Non-numeric model features found: "
            f"{non_numeric}"
        )

    print("All model features numeric: PASS")

    leakage_columns = [
        col
        for col in train_features
        if col in EXCLUDED_COLUMNS
    ]

    if leakage_columns:
        raise ValueError(
            f"Excluded/leakage columns found: "
            f"{leakage_columns}"
        )

    print("Excluded-column leakage check: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print_section("XGBOOST HYPERPARAMETER TUNING")

    print(
        """
Purpose:
    Optimize XGBoost for 1-hour-ahead AQI forecasting.

Primary AQI:
    european_aqi

Target:
    target_aqi_next_1h

Tuning strategy:
    Train → Validation → Final Test

Test set:
    NOT used for hyperparameter selection.
"""
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # LOAD DATA
    # ========================================================

    print_section("LOADING MODEL-READY DATASETS")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    test = pd.read_csv(TEST_FILE)

    validate_dataset(train, "Train")
    validate_dataset(validation, "Validation")
    validate_dataset(test, "Test")

    # ========================================================
    # PREPARE FEATURES
    # ========================================================

    print_section("FEATURE PREPARATION")

    X_train, y_train, feature_columns = prepare_features(
        train
    )

    X_validation, y_validation, _ = prepare_features(
        validation
    )

    X_test, y_test, _ = prepare_features(
        test
    )

    print(
        f"Training samples:   {len(X_train):,}"
    )
    print(
        f"Validation samples: {len(X_validation):,}"
    )
    print(
        f"Test samples:       {len(X_test):,}"
    )
    print(
        f"Number of features: {len(feature_columns)}"
    )

    check_features(
        X_train,
        X_validation,
        X_test
    )

    # ========================================================
    # EUROPEAN AQI CHECK
    # ========================================================

    print_section("EUROPEAN AQI CHECK")

    if "european_aqi" not in feature_columns:
        raise ValueError(
            "european_aqi is missing from model features."
        )

    print(
        "Primary current-AQI feature: european_aqi"
    )

    print(
        "Forecast relationship:"
    )

    print(
        "european_aqi(t) → "
        "target_aqi_next_1h"
    )

    # ========================================================
    # MISSING VALUES
    # ========================================================

    print_section("MISSING VALUE CHECK")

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

    # ========================================================
    # PIPELINE
    # ========================================================

    print_section("MODEL PIPELINE")

    print("1. Median imputation")
    print("2. XGBRegressor")
    print("3. No feature scaling required")

    pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                    tree_method="hist",
                    eval_metric="mae",
                )
            ),
        ]
    )

    # ========================================================
    # PARAMETER SEARCH SPACE
    # ========================================================

    print_section("HYPERPARAMETER SEARCH SPACE")

    param_distributions = {

        "model__n_estimators": [
            200,
            300,
            500,
            700,
            1000,
        ],

        "model__max_depth": [
            2,
            3,
            4,
            5,
            6,
            8,
        ],

        "model__learning_rate": [
            0.01,
            0.02,
            0.03,
            0.05,
            0.08,
            0.10,
        ],

        "model__subsample": [
            0.70,
            0.80,
            0.90,
            1.00,
        ],

        "model__colsample_bytree": [
            0.70,
            0.80,
            0.90,
            1.00,
        ],

        "model__min_child_weight": [
            1,
            3,
            5,
            10,
        ],

        "model__gamma": [
            0,
            0.05,
            0.10,
            0.20,
            0.50,
        ],

        "model__reg_alpha": [
            0,
            0.01,
            0.10,
            0.50,
        ],

        "model__reg_lambda": [
            1,
            2,
            5,
            10,
        ],
    }

    for parameter, values in param_distributions.items():
        print(
            f"{parameter}: {values}"
        )

    # ========================================================
    # RANDOMIZED SEARCH
    # ========================================================

    print_section("HYPERPARAMETER TUNING")

    print(
        "Tuning metric: MAE"
    )

    print(
        "Validation strategy: "
        "chronological holdout"
    )

    print(
        "Number of parameter combinations: 30"
    )

    print(
        "This may take several minutes..."
    )

    # --------------------------------------------------------
    # Manual randomized parameter sampling
    #
    # We deliberately avoid RandomizedSearchCV because ordinary
    # CV would introduce future information into this time-series
    # problem.
    # --------------------------------------------------------

    from sklearn.model_selection import ParameterSampler

    parameter_list = list(
        ParameterSampler(
            param_distributions,
            n_iter=30,
            random_state=42,
        )
    )

    tuning_results = []

    best_mae = float("inf")
    best_params = None
    best_model = None

    for iteration, params in enumerate(
        parameter_list,
        start=1
    ):

        print()
        print(
            f"Trial {iteration}/30"
        )

        print(
            "-" * 70
        )

        print(
            f"n_estimators:       "
            f"{params['model__n_estimators']}"
        )

        print(
            f"max_depth:          "
            f"{params['model__max_depth']}"
        )

        print(
            f"learning_rate:      "
            f"{params['model__learning_rate']}"
        )

        print(
            f"subsample:           "
            f"{params['model__subsample']}"
        )

        print(
            f"colsample_bytree:    "
            f"{params['model__colsample_bytree']}"
        )

        print(
            f"min_child_weight:    "
            f"{params['model__min_child_weight']}"
        )

        print(
            f"gamma:               "
            f"{params['model__gamma']}"
        )

        print(
            f"reg_alpha:           "
            f"{params['model__reg_alpha']}"
        )

        print(
            f"reg_lambda:          "
            f"{params['model__reg_lambda']}"
        )

        model = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                ),
                (
                    "model",
                    XGBRegressor(
                        objective="reg:squarederror",
                        random_state=42,
                        n_jobs=-1,
                        tree_method="hist",
                        eval_metric="mae",
                        n_estimators=params[
                            "model__n_estimators"
                        ],
                        max_depth=params[
                            "model__max_depth"
                        ],
                        learning_rate=params[
                            "model__learning_rate"
                        ],
                        subsample=params[
                            "model__subsample"
                        ],
                        colsample_bytree=params[
                            "model__colsample_bytree"
                        ],
                        min_child_weight=params[
                            "model__min_child_weight"
                        ],
                        gamma=params[
                            "model__gamma"
                        ],
                        reg_alpha=params[
                            "model__reg_alpha"
                        ],
                        reg_lambda=params[
                            "model__reg_lambda"
                        ],
                    )
                ),
            ]
        )

        model.fit(
            X_train,
            y_train
        )

        validation_predictions = model.predict(
            X_validation
        )

        metrics = calculate_metrics(
            y_validation,
            validation_predictions
        )

        print(
            f"Validation MAE:  "
            f"{metrics['MAE']:.4f}"
        )

        print(
            f"Validation RMSE: "
            f"{metrics['RMSE']:.4f}"
        )

        print(
            f"Validation R²:   "
            f"{metrics['R2']:.4f}"
        )

        result = {
            "trial": iteration,
            **params,
            "validation_mae": metrics["MAE"],
            "validation_rmse": metrics["RMSE"],
            "validation_r2": metrics["R2"],
            "validation_bias": metrics["Bias"],
            "validation_max_abs_error": (
                metrics["MaxAbsError"]
            ),
        }

        tuning_results.append(result)

        if metrics["MAE"] < best_mae:

            best_mae = metrics["MAE"]
            best_params = params
            best_model = model

            print()
            print(
                ">>> NEW BEST MODEL <<<"
            )

    # ========================================================
    # TUNING RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        tuning_results
    )

    results_df = results_df.sort_values(
        "validation_mae"
    ).reset_index(drop=True)

    results_df.to_csv(
        RESULTS_FILE,
        index=False
    )

    print_section("BEST HYPERPARAMETERS")

    print(
        f"Best validation MAE: "
        f"{best_mae:.4f}"
    )

    for parameter, value in best_params.items():
        print(
            f"{parameter}: {value}"
        )

    # ========================================================
    # TOP RESULTS
    # ========================================================

    print_section("TOP 10 TUNING RESULTS")

    display_columns = [
        "trial",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
        "validation_bias",
    ]

    print(
        results_df[
            display_columns
        ].head(10).to_string(
            index=False
        )
    )

    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    print_section(
        "BEST MODEL — VALIDATION PERFORMANCE"
    )

    best_validation_predictions = (
        best_model.predict(
            X_validation
        )
    )

    validation_metrics = calculate_metrics(
        y_validation,
        best_validation_predictions
    )

    print_metrics(
        "VALIDATION — TUNED XGBOOST",
        validation_metrics
    )

    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    print_section(
        "FINAL TEST EVALUATION"
    )

    print(
        "IMPORTANT:"
    )

    print(
        "The test set was NOT used during hyperparameter tuning."
    )

    print(
        "Evaluating the selected model on the untouched test set..."
    )

    test_predictions = best_model.predict(
        X_test
    )

    test_metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    print_metrics(
        "TEST — TUNED XGBOOST",
        test_metrics
    )

    # ========================================================
    # BASELINE COMPARISON
    # ========================================================

    print_section(
        "COMPARISON WITH CURRENT MODELS"
    )

    # Current persistence baseline
    persistence_predictions = X_test[
        "european_aqi"
    ].values

    persistence_metrics = calculate_metrics(
        y_test,
        persistence_predictions
    )

    # Current XGBoost
    current_xgb_predictions = None

    current_xgb_file = (
        MODEL_DIR /
        "xgboost_predictions.csv"
    )

    if current_xgb_file.exists():

        current_predictions_df = pd.read_csv(
            current_xgb_file
        )

        if "prediction" in current_predictions_df.columns:

            current_xgb_predictions = (
                current_predictions_df[
                    "prediction"
                ].values
            )

    print_subsection(
        "PERSISTENCE BASELINE"
    )

    print(
        f"Test MAE:  "
        f"{persistence_metrics['MAE']:.4f}"
    )

    print(
        f"Test RMSE: "
        f"{persistence_metrics['RMSE']:.4f}"
    )

    print(
        f"Test R²:   "
        f"{persistence_metrics['R2']:.4f}"
    )

    print_subsection(
        "TUNED XGBOOST"
    )

    print(
        f"Test MAE:  "
        f"{test_metrics['MAE']:.4f}"
    )

    print(
        f"Test RMSE: "
        f"{test_metrics['RMSE']:.4f}"
    )

    print(
        f"Test R²:   "
        f"{test_metrics['R2']:.4f}"
    )

    mae_improvement = (
        (
            persistence_metrics["MAE"]
            - test_metrics["MAE"]
        )
        / persistence_metrics["MAE"]
        * 100
    )

    print()
    print(
        f"Tuned XGBoost MAE improvement "
        f"vs persistence: "
        f"{mae_improvement:.2f}%"
    )

    if current_xgb_predictions is not None:

        current_xgb_predictions = (
            current_xgb_predictions[:len(y_test)]
        )

        current_xgb_mae = mean_absolute_error(
            y_test,
            current_xgb_predictions
        )

        print()
        print(
            f"Current XGBoost Test MAE: "
            f"{current_xgb_mae:.4f}"
        )

        tuned_improvement = (
            (
                current_xgb_mae
                - test_metrics["MAE"]
            )
            / current_xgb_mae
            * 100
        )

        print(
            f"Tuned XGBoost improvement "
            f"vs current XGBoost: "
            f"{tuned_improvement:.2f}%"
        )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    print_section(
        "TUNED XGBOOST FEATURE IMPORTANCE"
    )

    xgb_model = best_model.named_steps[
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

    importance_df[
        "importance_percentage"
    ] = (
        importance_df["importance"]
        * 100
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    importance_file = (
        MODEL_DIR /
        "xgboost_tuned_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_file,
        index=False
    )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    print_section("SAVING FINAL TUNED MODEL")

    joblib.dump(
        best_model,
        MODEL_FILE
    )

    print(
        f"Model saved to: "
        f"{MODEL_FILE}"
    )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    prediction_output = pd.DataFrame(
        {
            "timestamp": test[
                "timestamp"
            ].values,

            "european_aqi": X_test[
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

    prediction_output.to_csv(
        PREDICTIONS_FILE,
        index=False
    )

    print(
        f"Predictions saved to: "
        f"{PREDICTIONS_FILE}"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print_section(
        "TUNED XGBOOST SUMMARY"
    )

    print(
        f"Features:              "
        f"{len(feature_columns)}"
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
        f"Best Validation MAE:   "
        f"{validation_metrics['MAE']:.4f}"
    )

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
        f"{persistence_metrics['MAE']:.4f}"
    )

    print(
        f"MAE improvement:       "
        f"{mae_improvement:.2f}%"
    )

    print()

    print(
        f"Tuning results saved to:"
        f"\n{RESULTS_FILE}"
    )

    print(
        f"\nFinal model saved to:"
        f"\n{MODEL_FILE}"
    )

    print(
        f"\nFeature importance saved to:"
        f"\n{importance_file}"
    )

    print(
        f"\nPredictions saved to:"
        f"\n{PREDICTIONS_FILE}"
    )

    print()
    print("=" * 70)
    print("XGBOOST HYPERPARAMETER TUNING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()