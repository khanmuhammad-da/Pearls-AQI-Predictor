from pathlib import Path

import pandas as pd


TARGET = "european_aqi"


def load_features(
    input_path: str | Path,
) -> pd.DataFrame:
    """
    Load engineered features.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    df = (
        df.sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df


def create_forecasting_target(
    df: pd.DataFrame,
    horizon: int = 1,
) -> pd.DataFrame:
    """
    Create a future AQI forecasting target.

    horizon=1 means:

        Features at time t
                ↓
        AQI at time t+1

    """

    df = df.copy()

    target_column = (
        f"target_aqi_next_{horizon}h"
    )

    df[target_column] = (
        df[TARGET].shift(-horizon)
    )

    return df


def validate_target(
    df: pd.DataFrame,
    target_column: str,
) -> None:
    """
    Validate the forecasting target.
    """

    print("\nTarget validation")
    print("-" * 70)

    print(
        f"Target column: {target_column}"
    )

    print(
        f"Total rows: {len(df)}"
    )

    print(
        f"Target missing values: "
        f"{df[target_column].isna().sum()}"
    )

    print(
        f"Target available values: "
        f"{df[target_column].notna().sum()}"
    )

    print("\nLast 5 observations:")

    print(
        df[
            [
                "timestamp",
                TARGET,
                target_column,
            ]
        ].tail()
    )


def save_target_dataset(
    df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Save target dataset.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nTarget dataset saved to: "
        f"{output_path}"
    )


def main():

    input_path = (
        "data/processed/features.csv"
    )

    output_path = (
        "data/processed/model_dataset.csv"
    )

    horizon = 1

    print("=" * 70)
    print("AQI FORECASTING TARGET CREATION")
    print("=" * 70)

    print("\nLoading feature dataset...")

    df = load_features(input_path)

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print(
        "\nCreating "
        f"{horizon}-hour-ahead target..."
    )

    df = create_forecasting_target(
        df,
        horizon=horizon,
    )

    target_column = (
        f"target_aqi_next_{horizon}h"
    )

    validate_target(
        df,
        target_column,
    )

    save_target_dataset(
        df,
        output_path,
    )

    print("\n" + "=" * 70)
    print("TARGET CREATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()