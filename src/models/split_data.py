from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path("data/processed/model_dataset.csv")

OUTPUT_DIR = Path("data/processed/splits")

TARGET_COLUMN = "target_aqi_next_1h"
TIMESTAMP_COLUMN = "timestamp"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(path: Path) -> pd.DataFrame:
    """Load the model dataset."""

    print("Loading model dataset...")
    print(f"Path: {path}")

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN]
    )

    df = df.sort_values(
        TIMESTAMP_COLUMN
    ).reset_index(drop=True)

    return df


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_dataset(df: pd.DataFrame) -> None:
    """Validate the dataset before splitting."""

    print()
    print("=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)

    print(f"Rows:    {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print(
        f"Start:   {df[TIMESTAMP_COLUMN].min()}"
    )

    print(
        f"End:     {df[TIMESTAMP_COLUMN].max()}"
    )

    if not df[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError(
            "Timestamp is not sorted chronologically."
        )

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    print(
        f"Target missing values: "
        f"{df[TARGET_COLUMN].isna().sum()}"
    )


# ============================================================
# REMOVE INVALID TARGET ROWS
# ============================================================

def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where the forecasting target is unavailable.

    For a 1-hour-ahead target, the final observation has no
    future AQI value, therefore its target is NaN.
    """

    initial_rows = len(df)

    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).copy()

    df = df.reset_index(drop=True)

    removed_rows = initial_rows - len(df)

    print()
    print("=" * 70)
    print("TARGET PREPARATION")
    print("=" * 70)

    print(f"Original rows:       {initial_rows}")
    print(f"Rows removed:        {removed_rows}")
    print(f"Usable model rows:   {len(df)}")

    return df


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset chronologically into:

        70% Train
        15% Validation
        15% Test

    No shuffling is performed.
    """

    total_rows = len(df)

    train_end = int(
        total_rows * TRAIN_RATIO
    )

    validation_end = train_end + int(
        total_rows * VALIDATION_RATIO
    )

    train_df = df.iloc[
        :train_end
    ].copy()

    validation_df = df.iloc[
        train_end:validation_end
    ].copy()

    test_df = df.iloc[
        validation_end:
    ].copy()

    return (
        train_df,
        validation_df,
        test_df,
    )


# ============================================================
# SPLIT REPORT
# ============================================================

def print_split_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Print detailed information about each split."""

    print()
    print("=" * 70)
    print("CHRONOLOGICAL DATA SPLIT")
    print("=" * 70)

    print()
    print("TRAIN")
    print("-" * 70)

    print(f"Rows:       {len(train_df)}")
    print(
        f"Start:      "
        f"{train_df[TIMESTAMP_COLUMN].min()}"
    )
    print(
        f"End:        "
        f"{train_df[TIMESTAMP_COLUMN].max()}"
    )

    print()
    print("VALIDATION")
    print("-" * 70)

    print(f"Rows:       {len(validation_df)}")
    print(
        f"Start:      "
        f"{validation_df[TIMESTAMP_COLUMN].min()}"
    )
    print(
        f"End:        "
        f"{validation_df[TIMESTAMP_COLUMN].max()}"
    )

    print()
    print("TEST")
    print("-" * 70)

    print(f"Rows:       {len(test_df)}")
    print(
        f"Start:      "
        f"{test_df[TIMESTAMP_COLUMN].min()}"
    )
    print(
        f"End:        "
        f"{test_df[TIMESTAMP_COLUMN].max()}"
    )

    print()
    print("=" * 70)
    print("SPLIT PERCENTAGES")
    print("=" * 70)

    total = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    print(
        f"Train:       "
        f"{len(train_df) / total * 100:.2f}%"
    )

    print(
        f"Validation:  "
        f"{len(validation_df) / total * 100:.2f}%"
    )

    print(
        f"Test:        "
        f"{len(test_df) / total * 100:.2f}%"
    )


# ============================================================
# SAVE SPLITS
# ============================================================

def save_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Save train, validation and test datasets."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = (
        OUTPUT_DIR / "train.csv"
    )

    validation_path = (
        OUTPUT_DIR / "validation.csv"
    )

    test_path = (
        OUTPUT_DIR / "test.csv"
    )

    train_df.to_csv(
        train_path,
        index=False,
    )

    validation_df.to_csv(
        validation_path,
        index=False,
    )

    test_df.to_csv(
        test_path,
        index=False,
    )

    print()
    print("=" * 70)
    print("SPLITS SAVED")
    print("=" * 70)

    print(
        f"Train:       {train_path}"
    )

    print(
        f"Validation:  {validation_path}"
    )

    print(
        f"Test:        {test_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("AQI MODEL DATA SPLITTING")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_dataset(
        INPUT_PATH
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_dataset(
        df
    )

    # --------------------------------------------------------
    # Prepare target
    # --------------------------------------------------------

    df = prepare_dataset(
        df
    )

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    (
        train_df,
        validation_df,
        test_df,
    ) = split_dataset(
        df
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print_split_report(
        train_df,
        validation_df,
        test_df,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_splits(
        train_df,
        validation_df,
        test_df,
    )

    print()
    print("=" * 70)
    print("DATA SPLITTING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()