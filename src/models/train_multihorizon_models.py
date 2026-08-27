"""
TRAIN MULTI-HORIZON XGBOOST MODELS
==================================

Trains four independent direct XGBoost regressors for:

    1h
    6h
    24h
    72h

Input:
    data/processed/multihorizon_model_ready/

        train_<horizon>.csv
        validation_<horizon>.csv
        test_<horizon>.csv

CURRENT MODEL-READY SCHEMA
--------------------------

Each file contains:

    timestamp
    74 model features
    target_aqi_<horizon>
    target_timestamp_<horizon>

Total:

    77 columns

IMPORTANT
---------

The current split pipeline intentionally excludes:

    european_aqi
    city
    country

from the model-ready files.

Therefore this training script:

    - does NOT require european_aqi
    - does NOT use european_aqi as a feature
    - does NOT reconstruct european_aqi
    - does NOT modify the split datasets

The 74 validated model features are used exactly as provided.

Training policy:

    - Train = model fitting
    - Validation = development assessment
    - Test = final evaluation only
    - Median imputation fitted on TRAIN only
    - No feature scaling
    - No random shuffling
    - Future target columns are never features

Models:

    Four independent XGBRegressor models.
"""

from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

try:
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError(
        "Required packages are missing.\n"
        "Install with:\n"
        "pip install numpy pandas scikit-learn xgboost joblib"
    ) from exc


warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multihorizon_model_ready"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


TIME_COLUMN = "timestamp"

HORIZONS = {
    "1h": {
        "hours": 1,
        "target": "target_aqi_1h",
        "target_timestamp": "target_timestamp_1h",
    },
    "6h": {
        "hours": 6,
        "target": "target_aqi_6h",
        "target_timestamp": "target_timestamp_6h",
    },
    "24h": {
        "hours": 24,
        "target": "target_aqi_24h",
        "target_timestamp": "target_timestamp_24h",
    },
    "72h": {
        "hours": 72,
        "target": "target_aqi_72h",
        "target_timestamp": "target_timestamp_72h",
    },
}


METADATA_COLUMNS = {
    "city",
    "country",
}


ALL_TARGET_COLUMNS = {
    "target_aqi_1h",
    "target_aqi_6h",
    "target_aqi_24h",
    "target_aqi_72h",
}


ALL_TARGET_TIMESTAMP_COLUMNS = {
    "target_timestamp_1h",
    "target_timestamp_6h",
    "target_timestamp_24h",
    "target_timestamp_72h",
}


EXPECTED_FEATURE_COUNT = 74

RANDOM_STATE = 42


# ============================================================================
# XGBOOST PARAMETERS
# ============================================================================

XGB_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 3,
    "gamma": 0.5,
    "reg_alpha": 0.01,
    "reg_lambda": 2.0,
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ============================================================================
# PRINT HELPERS
# ============================================================================

def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message: str) -> None:
    raise ValueError(message)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_split(
    horizon: str,
    split: str,
) -> pd.DataFrame:

    path = DATA_DIR / f"{split}_{horizon}.csv"

    if not path.exists():
        fail(
            f"Required dataset not found:\n{path}\n\n"
            "Run split_multihorizon_data.py first."
        )

    df = pd.read_csv(path)

    if TIME_COLUMN not in df.columns:
        fail(
            f"{path.name}: missing required column "
            f"'{TIME_COLUMN}'."
        )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="raise",
    )

    if df[TIME_COLUMN].duplicated().any():
        fail(
            f"{path.name}: duplicate origin timestamps detected."
        )

    if not df[TIME_COLUMN].is_monotonic_increasing:
        fail(
            f"{path.name}: timestamps are not chronological."
        )

    return df


# ============================================================================
# DATASET VALIDATION
# ============================================================================

def validate_dataset(
    df: pd.DataFrame,
    horizon: str,
    split: str,
) -> None:

    target = HORIZONS[horizon]["target"]
    target_timestamp = HORIZONS[horizon]["target_timestamp"]

    # --------------------------------------------------------------
    # Target
    # --------------------------------------------------------------

    if target not in df.columns:
        fail(
            f"{horizon} / {split}: missing target column "
            f"'{target}'."
        )

    if df[target].isna().any():
        fail(
            f"{horizon} / {split}: target contains "
            f"{int(df[target].isna().sum())} NaN values."
        )

    target_values = df[target].to_numpy(
        dtype=float
    )

    if not np.isfinite(target_values).all():
        fail(
            f"{horizon} / {split}: target contains "
            "infinite values."
        )

    # --------------------------------------------------------------
    # Target timestamp
    # --------------------------------------------------------------

    if target_timestamp not in df.columns:
        fail(
            f"{horizon} / {split}: missing target timestamp "
            f"'{target_timestamp}'."
        )

    df[target_timestamp] = pd.to_datetime(
        df[target_timestamp],
        errors="raise",
    )

    # --------------------------------------------------------------
    # Basic schema
    # --------------------------------------------------------------

    print(
        f"{split.capitalize():12s} | "
        f"rows={len(df):5d} | "
        f"columns={len(df.columns):3d} | "
        f"target_missing={int(df[target].isna().sum()):2d} | "
        f"timestamp_duplicates="
        f"{int(df[TIME_COLUMN].duplicated().sum()):2d}"
    )


# ============================================================================
# FEATURE IDENTIFICATION
# ============================================================================

def identify_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    horizon: str,
) -> list[str]:

    forbidden = {
        TIME_COLUMN,
        *METADATA_COLUMNS,
        *ALL_TARGET_COLUMNS,
        *ALL_TARGET_TIMESTAMP_COLUMNS,
    }

    train_features = [
        column
        for column in train.columns
        if column not in forbidden
    ]

    validation_features = [
        column
        for column in validation.columns
        if column not in forbidden
    ]

    test_features = [
        column
        for column in test.columns
        if column not in forbidden
    ]

    # --------------------------------------------------------------
    # Schema consistency
    # --------------------------------------------------------------

    if train_features != validation_features:

        missing = sorted(
            set(train_features)
            ^ set(validation_features)
        )

        fail(
            f"{horizon}: train/validation feature schema mismatch:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )

    if train_features != test_features:

        missing = sorted(
            set(train_features)
            ^ set(test_features)
        )

        fail(
            f"{horizon}: train/test feature schema mismatch:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )

    # --------------------------------------------------------------
    # Feature count
    # --------------------------------------------------------------

    if len(train_features) != EXPECTED_FEATURE_COUNT:

        fail(
            f"{horizon}: expected "
            f"{EXPECTED_FEATURE_COUNT} model features, "
            f"found {len(train_features)}.\n\n"
            f"Features:\n{train_features}"
        )

    # --------------------------------------------------------------
    # Numeric check
    # --------------------------------------------------------------

    for frame_name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):

        non_numeric = [
            column
            for column in train_features
            if not pd.api.types.is_numeric_dtype(
                frame[column]
            )
        ]

        if non_numeric:

            fail(
                f"{horizon} / {frame_name}: "
                "non-numeric model features:\n"
                + "\n".join(
                    f"  - {column}"
                    for column in non_numeric
                )
            )

    # --------------------------------------------------------------
    # Future leakage check
    # --------------------------------------------------------------

    leaked = []

    for column in train_features:

        lower = column.lower()

        if column in ALL_TARGET_COLUMNS:
            leaked.append(column)
            continue

        if column in ALL_TARGET_TIMESTAMP_COLUMNS:
            leaked.append(column)
            continue

        if "target_" in lower:
            leaked.append(column)
            continue

        if "future" in lower:
            leaked.append(column)
            continue

        if "next_" in lower:
            leaked.append(column)
            continue

    if leaked:

        fail(
            f"{horizon}: possible future-target leakage "
            "in model features:\n"
            + "\n".join(
                f"  - {column}"
                for column in leaked
            )
        )

    return train_features


# ============================================================================
# FEATURE VALIDATION
# ============================================================================

def validate_features(
    df: pd.DataFrame,
    features: list[str],
    horizon: str,
    split: str,
) -> None:

    feature_frame = df[features]

    nan_count = int(
        feature_frame.isna().sum().sum()
    )

    inf_count = int(
        np.isinf(
            feature_frame.to_numpy(
                dtype=float
            )
        ).sum()
    )

    print(
        f"{split.capitalize():12s} | "
        f"NaN={nan_count:4d} | "
        f"Inf={inf_count:2d}"
    )

    if nan_count > 0:

        fail(
            f"{horizon} / {split}: model features contain "
            f"{nan_count} NaN values.\n"
            "The split datasets must be regenerated using "
            "split_multihorizon_data.py."
        )

    if inf_count > 0:

        fail(
            f"{horizon} / {split}: model features contain "
            f"{inf_count} infinite values."
        )


# ============================================================================
# METRICS
# ============================================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "mae": float(
            mean_absolute_error(
                actual,
                predicted,
            )
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            )
        ),
        "r2": float(
            r2_score(
                actual,
                predicted,
            )
        ),
        "bias": float(
            np.mean(errors)
        ),
        "max_abs_error": float(
            np.max(absolute_errors)
        ),
        "median_abs_error": float(
            np.median(absolute_errors)
        ),
    }


def print_metrics(
    name: str,
    metrics: dict,
) -> None:

    print(
        f"{name:12s} | "
        f"MAE={metrics['mae']:.4f} | "
        f"RMSE={metrics['rmse']:.4f} | "
        f"R2={metrics['r2']:.4f} | "
        f"Bias={metrics['bias']:.4f}"
    )


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_one_horizon(
    horizon: str,
) -> dict:

    config = HORIZONS[horizon]

    hours = config["hours"]
    target = config["target"]
    target_timestamp = config["target_timestamp"]

    section(
        f"TRAINING DIRECT XGBOOST — "
        f"{hours}-HOUR FORECAST"
    )

    print(
        f"Forecast horizon:  {hours} hour(s)"
    )

    print(
        f"Target:            {target}"
    )

    # ------------------------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------------------------

    section(
        "LOADING MODEL-READY DATASETS"
    )

    train = load_split(
        horizon,
        "train",
    )

    validation = load_split(
        horizon,
        "validation",
    )

    test = load_split(
        horizon,
        "test",
    )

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

    # ------------------------------------------------------------------------
    # VALIDATE DATASETS
    # ------------------------------------------------------------------------

    section(
        "DATASET VALIDATION"
    )

    validate_dataset(
        train,
        horizon,
        "train",
    )

    validate_dataset(
        validation,
        horizon,
        "validation",
    )

    validate_dataset(
        test,
        horizon,
        "test",
    )

    print(
        "Dataset validation: PASS"
    )

    # ------------------------------------------------------------------------
    # FEATURE SCHEMA
    # ------------------------------------------------------------------------

    section(
        "FEATURE SCHEMA"
    )

    features = identify_features(
        train,
        validation,
        test,
        horizon,
    )

    print(
        f"Model features: {len(features)}"
    )

    print(
        "Current european_aqi feature: NOT USED"
    )

    print(
        "Feature schema: PASS"
    )

    # ------------------------------------------------------------------------
    # FEATURE VALUES
    # ------------------------------------------------------------------------

    section(
        "FEATURE VALUE VALIDATION"
    )

    validate_features(
        train,
        features,
        horizon,
        "train",
    )

    validate_features(
        validation,
        features,
        horizon,
        "validation",
    )

    validate_features(
        test,
        features,
        horizon,
        "test",
    )

    print(
        "Feature values: PASS"
    )

    # ------------------------------------------------------------------------
    # MATRICES
    # ------------------------------------------------------------------------

    X_train = train[features].copy()

    X_validation = validation[features].copy()

    X_test = test[features].copy()

    y_train = train[target].to_numpy(
        dtype=float
    )

    y_validation = validation[target].to_numpy(
        dtype=float
    )

    y_test = test[target].to_numpy(
        dtype=float
    )

    # ------------------------------------------------------------------------
    # IMPUTATION
    # ------------------------------------------------------------------------

    section(
        "PREPROCESSING"
    )

    print(
        "Median imputation"
    )

    print(
        "Imputer fitted on TRAIN ONLY."
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imp = imputer.fit_transform(
        X_train
    )

    X_validation_imp = imputer.transform(
        X_validation
    )

    X_test_imp = imputer.transform(
        X_test
    )

    if not np.isfinite(
        X_train_imp
    ).all():

        fail(
            f"{horizon}: non-finite values remain "
            "in imputed train features."
        )

    if not np.isfinite(
        X_validation_imp
    ).all():

        fail(
            f"{horizon}: non-finite values remain "
            "in imputed validation features."
        )

    if not np.isfinite(
        X_test_imp
    ).all():

        fail(
            f"{horizon}: non-finite values remain "
            "in imputed test features."
        )

    print(
        "Imputation: PASS"
    )

    # ------------------------------------------------------------------------
    # MODEL
    # ------------------------------------------------------------------------

    section(
        "XGBOOST MODEL"
    )

    for key, value in XGB_PARAMS.items():

        print(
            f"{key:22s}: {value}"
        )

    model = XGBRegressor(
        **XGB_PARAMS
    )

    print()

    print(
        f"Training XGBoost for "
        f"{hours}-hour forecasting..."
    )

    model.fit(
        X_train_imp,
        y_train,
        verbose=False,
    )

    print(
        "Training: PASS"
    )

    # ------------------------------------------------------------------------
    # PREDICTIONS
    # ------------------------------------------------------------------------

    section(
        "GENERATING PREDICTIONS"
    )

    train_pred = model.predict(
        X_train_imp
    )

    validation_pred = model.predict(
        X_validation_imp
    )

    test_pred = model.predict(
        X_test_imp
    )

    print(
        "Train predictions:       PASS"
    )

    print(
        "Validation predictions:  PASS"
    )

    print(
        "Test predictions:        PASS"
    )

    # ------------------------------------------------------------------------
    # METRICS
    # ------------------------------------------------------------------------

    section(
        f"{hours}-HOUR XGBOOST EVALUATION"
    )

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

    print_metrics(
        "TRAIN",
        train_metrics,
    )

    print_metrics(
        "VALIDATION",
        validation_metrics,
    )

    print_metrics(
        "TEST",
        test_metrics,
    )

    # ------------------------------------------------------------------------
    # FEATURE IMPORTANCE
    # ------------------------------------------------------------------------

    section(
        f"{hours}-HOUR FEATURE IMPORTANCE"
    )

    importance = np.asarray(
        model.feature_importances_,
        dtype=float,
    )

    importance_df = pd.DataFrame(
        {
            "feature": features,
            "importance": importance,
        }
    ).sort_values(
        "importance",
        ascending=False,
    ).reset_index(
        drop=True
    )

    total_importance = (
        importance_df["importance"].sum()
    )

    if total_importance > 0:

        importance_df[
            "importance_percentage"
        ] = (
            importance_df["importance"]
            / total_importance
            * 100.0
        )

    else:

        importance_df[
            "importance_percentage"
        ] = 0.0

    print(
        importance_df.head(20).to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------------
    # SAVE
    # ------------------------------------------------------------------------

    section(
        "SAVING MODEL ARTIFACTS"
    )

    model_path = (
        MODEL_DIR
        / f"xgboost_{horizon}.joblib"
    )

    imputer_path = (
        MODEL_DIR
        / f"xgboost_{horizon}_imputer.joblib"
    )

    predictions_path = (
        MODEL_DIR
        / f"xgboost_{horizon}_predictions.csv"
    )

    importance_path = (
        MODEL_DIR
        / f"xgboost_{horizon}_feature_importance.csv"
    )

    metrics_path = (
        MODEL_DIR
        / f"xgboost_{horizon}_metrics.json"
    )

    metadata_path = (
        MODEL_DIR
        / f"xgboost_{horizon}_metadata.json"
    )

    # Model
    joblib.dump(
        model,
        model_path,
    )

    # Imputer
    joblib.dump(
        imputer,
        imputer_path,
    )

    # Predictions
    prediction_df = pd.DataFrame(
        {
            "timestamp": train_or_test_timestamp(
                test,
                TIME_COLUMN,
            ),
            "target_timestamp": test[
                target_timestamp
            ].to_numpy(),

            "actual_aqi": y_test,

            "predicted_aqi": test_pred,
        }
    )

    prediction_df[
        "error"
    ] = (
        prediction_df["predicted_aqi"]
        - prediction_df["actual_aqi"]
    )

    prediction_df[
        "absolute_error"
    ] = np.abs(
        prediction_df["error"]
    )

    prediction_df.to_csv(
        predictions_path,
        index=False,
    )

    # Feature importance
    importance_df.to_csv(
        importance_path,
        index=False,
    )

    # Metrics
    metrics_payload = {
        "horizon": horizon,
        "horizon_hours": hours,
        "target": target,
        "target_timestamp": target_timestamp,

        "feature_count": len(features),

        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),

        "xgboost": {
            "train": train_metrics,
            "validation": validation_metrics,
            "test": test_metrics,
        },

        "xgboost_parameters": XGB_PARAMS,

        "data_policy": {
            "primary_aqi_used_as_feature": False,
            "primary_aqi_available_in_split": False,
            "test_used_for_training": False,
            "test_used_for_model_selection": False,
        },
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics_payload,
            file,
            indent=2,
        )

    # Metadata
    metadata = {
        "horizon": horizon,
        "horizon_hours": hours,

        "target": target,

        "time_column": TIME_COLUMN,

        "feature_count": len(features),

        "features": features,

        "preprocessing": {
            "imputer": (
                "SimpleImputer(strategy='median')"
            ),
            "imputer_fit_on": "train_only",
            "scaling": False,
        },

        "model": "XGBRegressor",

        "random_state": RANDOM_STATE,

        "test_used_for_training": False,

        "test_used_for_model_selection": False,

        "primary_aqi_used": False,
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        f"Model saved to:           {model_path}"
    )

    print(
        f"Imputer saved to:         {imputer_path}"
    )

    print(
        f"Predictions saved to:     {predictions_path}"
    )

    print(
        f"Feature importance:       {importance_path}"
    )

    print(
        f"Metrics saved to:         {metrics_path}"
    )

    print(
        f"Metadata saved to:        {metadata_path}"
    )

    # ------------------------------------------------------------------------
    # RELOAD VERIFICATION
    # ------------------------------------------------------------------------

    section(
        "MODEL RELOAD VERIFICATION"
    )

    reloaded_model = joblib.load(
        model_path
    )

    reloaded_imputer = joblib.load(
        imputer_path
    )

    reload_pred = reloaded_model.predict(
        reloaded_imputer.transform(
            X_test
        )
    )

    if not np.allclose(
        test_pred,
        reload_pred,
        rtol=1e-10,
        atol=1e-10,
    ):

        fail(
            f"{horizon}: reloaded model predictions "
            "do not match original predictions."
        )

    print(
        "Model reload:       PASS"
    )

    print(
        "Imputer reload:     PASS"
    )

    print(
        "Prediction reload:  PASS"
    )

    return {
        "horizon": horizon,
        "horizon_hours": hours,

        "features": len(features),

        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),

        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
        "test_bias": test_metrics["bias"],
    }


# ============================================================================
# HELPER
# ============================================================================

def train_or_test_timestamp(
    df: pd.DataFrame,
    column: str,
) -> np.ndarray:

    return df[column].to_numpy()


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    section(
        "MULTI-HORIZON EUROPEAN AQI XGBOOST FORECASTING"
    )

    print(
        """
Primary target:
    European AQI

Forecast horizons:
    1 hour
    6 hours
    24 hours
    72 hours

Strategy:
    Direct multi-horizon forecasting

Models:
    Four independent XGBoost regressors

Model features:
    Exact 74-feature schema from
    split_multihorizon_data.py

Current AQI:
    Not present in model-ready files
    and therefore not used by this trainer

Preprocessing:
    Median imputation fitted on TRAIN only

Evaluation:
    Train + Validation during development
    Test ONLY for final evaluation

Expected model features:
    74
"""
    )

    if not DATA_DIR.exists():

        fail(
            f"Model-ready data directory not found:\n"
            f"{DATA_DIR}\n\n"
            "Run split_multihorizon_data.py first."
        )

    results = []

    for horizon in HORIZONS:

        result = train_one_horizon(
            horizon
        )

        results.append(
            result
        )

    # ------------------------------------------------------------------------
    # FINAL COMPARISON
    # ------------------------------------------------------------------------

    section(
        "FINAL MULTI-HORIZON MODEL COMPARISON"
    )

    summary = pd.DataFrame(
        results
    )

    display_columns = [
        "horizon",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_bias",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    summary_path = (
        MODEL_DIR
        / "multihorizon_xgboost_results.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()

    print(
        f"Summary saved to: "
        f"{summary_path}"
    )

    # ------------------------------------------------------------------------
    # BEST TEST MAE
    # ------------------------------------------------------------------------

    section(
        "BEST TEST MAE — DESCRIPTIVE ONLY"
    )

    print(
        "NOTE:"
    )

    print(
        "Test results are reported after the fixed "
        "models were trained."
    )

    print(
        "Test results must NOT be used for "
        "hyperparameter tuning."
    )

    best = summary.loc[
        summary["test_mae"].idxmin()
    ]

    print()

    print(
        f"Horizon:      "
        f"{best['horizon_hours']:.0f} hours"
    )

    print(
        f"Test MAE:     "
        f"{best['test_mae']:.4f}"
    )

    print(
        f"Test RMSE:    "
        f"{best['test_rmse']:.4f}"
    )

    print(
        f"Test R2:      "
        f"{best['test_r2']:.4f}"
    )

    print(
        f"Test Bias:    "
        f"{best['test_bias']:.4f}"
    )

    # ------------------------------------------------------------------------
    # COMPLETION
    # ------------------------------------------------------------------------

    section(
        "MULTI-HORIZON XGBOOST TRAINING COMPLETED"
    )

    print(
        """
Four independent direct XGBoost models trained:

    XGBoost → 1-hour European AQI
    XGBoost → 6-hour European AQI
    XGBoost → 24-hour European AQI
    XGBoost → 72-hour European AQI

All models use:

    74 validated model features

No:

    european_aqi
    city
    country
    future target
    target timestamp

was used as a model feature.

Models and evaluation files are saved under:
"""
    )

    print(
        MODEL_DIR
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as exc:

        print()

        print(
            "=" * 70
        )

        print(
            "TRAINING FAILED"
        )

        print(
            "=" * 70
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        sys.exit(1)