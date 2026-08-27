"""
Train direct XGBoost models for 1h, 6h, 24h and 72h AQI forecasting.

Each horizon gets its own model:
    X(t) -> AQI(t+h)

The feature matrix explicitly excludes:
- all future target columns
- raw target european_aqi
- timestamp / target_timestamp
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SPLIT_DIR = Path("data/processed/multihorizon_splits")
MODEL_DIR = Path("data/processed/models")

HORIZONS = {
    "1h": "target_aqi_1h",
    "6h": "target_aqi_6h",
    "24h": "target_aqi_24h",
    "72h": "target_aqi_72h",
}

FORBIDDEN = {
    "timestamp",
    "target_timestamp",
    "horizon_hours",
    "european_aqi",
}


def load(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])
    return df


def feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    forbidden = FORBIDDEN | set(HORIZONS.values())

    cols = [
        c for c in df.columns
        if c not in forbidden
        and c != target
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not cols:
        raise ValueError("No numeric features available.")

    return cols


def metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(rmse),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
        "MaxAbsError": float(np.max(np.abs(y_pred - y_true))),
    }


def train_one(horizon, target):
    train = load(SPLIT_DIR / f"train_{horizon}.csv")
    valid = load(SPLIT_DIR / f"validation_{horizon}.csv")
    test = load(SPLIT_DIR / f"test_{horizon}.csv")

    cols = feature_columns(train, target)

    X_train = train[cols]
    y_train = train[target]

    X_valid = valid[cols]
    y_valid = valid[target]

    X_test = test[cols]
    y_test = test[target]

    model = XGBRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )

    print(f"\nTraining {horizon} model...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    pred = model.predict(X_test)

    result = metrics(y_test, pred)
    result["horizon"] = horizon
    result["target"] = target
    result["n_train"] = len(train)
    result["n_validation"] = len(valid)
    result["n_test"] = len(test)
    result["n_features"] = len(cols)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"xgboost_{horizon}.joblib"
    pred_path = MODEL_DIR / f"xgboost_{horizon}_predictions.csv"
    importance_path = MODEL_DIR / f"xgboost_{horizon}_feature_importance.csv"

    joblib.dump(
        {
            "model": model,
            "features": cols,
            "horizon": horizon,
            "target": target,
        },
        model_path,
    )

    predictions = pd.DataFrame({
        "timestamp": test["timestamp"],
        "target_timestamp": test["target_timestamp"],
        "actual_aqi": y_test.to_numpy(),
        "predicted_aqi": pred,
        "error": pred - y_test.to_numpy(),
        "absolute_error": np.abs(pred - y_test.to_numpy()),
        "horizon": horizon,
    })
    predictions.to_csv(pred_path, index=False)

    importance = pd.DataFrame({
        "feature": cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(importance_path, index=False)

    with open(MODEL_DIR / f"xgboost_{horizon}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "horizon": horizon,
                "target": target,
                "features": cols,
                "metrics": result,
            },
            f,
            indent=2,
        )

    print(f"{horizon} metrics:")
    for k in ["MAE", "RMSE", "R2", "Bias", "MaxAbsError"]:
        print(f"  {k:12}: {result[k]:.4f}")

    print(f"  model:      {model_path}")
    print(f"  predictions:{pred_path}")

    return result


def main():
    print("=" * 70)
    print("DIRECT MULTI-HORIZON XGBOOST")
    print("=" * 70)

    results = []

    for horizon, target in HORIZONS.items():
        results.append(train_one(horizon, target))

    results_df = pd.DataFrame(results)
    out = MODEL_DIR / "multihorizon_xgboost_results.csv"
    results_df.to_csv(out, index=False)

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(
        results_df[
            ["horizon", "MAE", "RMSE", "R2", "Bias", "MaxAbsError"]
        ].to_string(index=False)
    )
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
