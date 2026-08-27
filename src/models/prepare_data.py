from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SPLIT_DIR = Path("data/processed/splits")
OUTPUT_DIR = Path("data/processed/model_ready")

TARGET_COLUMN = "target_aqi_next_1h"

METADATA_COLUMNS = [
    "timestamp",
    "city",
    "country",
    "latitude",
    "longitude",
]

EXCLUDED_COLUMNS = [
    TARGET_COLUMN,
]


# ============================================================
# LOAD DATA
# ============================================================

def load_split(filename: str) -> pd.DataFrame:
    """Load one dataset split."""

    path = SPLIT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {path}"
        )

    df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    return df


# ============================================================
# VALIDATION
# ============================================================

def validate_split(
    df: pd.DataFrame,
    name: str,
) -> None:

    print(f"\n{name.upper()} VALIDATION")
    print("-" * 70)

    print(f"Rows:       {len(df)}")
    print(f"Columns:    {len(df.columns)}")

    print(
        f"Start:      {df['timestamp'].min()}"
    )

    print(
        f"End:        {df['timestamp'].max()}"
    )

    # Target
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    target_missing = (
        df[TARGET_COLUMN]
        .isna()
        .sum()
    )

    print(
        f"Target NaNs: {target_missing}"
    )

    if target_missing > 0:
        raise ValueError(
            f"{name} contains missing target values."
        )

    # Timestamp
    duplicate_timestamps = (
        df["timestamp"]
        .duplicated()
        .sum()
    )

    print(
        f"Duplicate timestamps: "
        f"{duplicate_timestamps}"
    )

    if duplicate_timestamps > 0:
        raise ValueError(
            f"{name} contains duplicate timestamps."
        )


# ============================================================
# FEATURE SELECTION
# ============================================================

def get_feature_columns(
    df: pd.DataFrame,
) -> list[str]:

    excluded = set(
        METADATA_COLUMNS
        + EXCLUDED_COLUMNS
    )

    features = [
        column
        for column in df.columns
        if column not in excluded
    ]

    return features


# ============================================================
# LEAKAGE CHECK
# ============================================================

def check_target_leakage(
    feature_columns: list[str],
) -> None:

    print("\nTARGET LEAKAGE CHECK")
    print("-" * 70)

    leakage_candidates = []

    for feature in feature_columns:

        feature_lower = feature.lower()

        if (
            "target" in feature_lower
            or "next" in feature_lower
            or "future" in feature_lower
        ):
            leakage_candidates.append(
                feature
            )

    if leakage_candidates:

        print(
            "Potential leakage columns:"
        )

        for column in leakage_candidates:
            print(
                f"  - {column}"
            )

        raise ValueError(
            "Potential target leakage detected."
        )

    print(
        "Target leakage check: PASS"
    )


# ============================================================
# PREPARE X AND Y
# ============================================================

def prepare_xy(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:

    feature_columns = get_feature_columns(
        df
    )

    X = df[
        feature_columns
    ].copy()

    y = df[
        TARGET_COLUMN
    ].copy()

    return X, y


# ============================================================
# REMOVE FEATURE NaNs
# ============================================================

def remove_missing_features(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    dataset_name: str,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:

    missing_before = (
        X.isna()
        .sum()
        .sum()
    )

    rows_before = len(X)

    mask = ~X.isna().any(axis=1)

    X_clean = X.loc[mask].copy()
    y_clean = y.loc[mask].copy()
    timestamps_clean = (
        timestamps.loc[mask]
        .copy()
    )

    rows_removed = (
        rows_before
        - len(X_clean)
    )

    print(
        f"\n{dataset_name.upper()} FEATURE CLEANING"
    )

    print("-" * 70)

    print(
        f"Rows before:              "
        f"{rows_before}"
    )

    print(
        f"Missing feature values:   "
        f"{missing_before}"
    )

    print(
        f"Rows removed:             "
        f"{rows_removed}"
    )

    print(
        f"Rows after:               "
        f"{len(X_clean)}"
    )

    if X_clean.isna().sum().sum() > 0:

        raise ValueError(
            f"{dataset_name} still contains "
            "missing feature values."
        )

    return (
        X_clean,
        y_clean,
        timestamps_clean,
    )


# ============================================================
# CHRONOLOGICAL CHECK
# ============================================================

def check_chronology(
    train_timestamps: pd.Series,
    validation_timestamps: pd.Series,
    test_timestamps: pd.Series,
) -> None:

    print("\nCHRONOLOGICAL ORDER CHECK")
    print("-" * 70)

    train_end = (
        train_timestamps.max()
    )

    validation_start = (
        validation_timestamps.min()
    )

    validation_end = (
        validation_timestamps.max()
    )

    test_start = (
        test_timestamps.min()
    )

    print(
        f"Train end:              {train_end}"
    )

    print(
        f"Validation start:       "
        f"{validation_start}"
    )

    print(
        f"Validation end:         "
        f"{validation_end}"
    )

    print(
        f"Test start:             "
        f"{test_start}"
    )

    if train_end >= validation_start:
        raise ValueError(
            "Train and validation overlap."
        )

    if validation_end >= test_start:
        raise ValueError(
            "Validation and test overlap."
        )

    print(
        "Chronological separation: PASS"
    )


# ============================================================
# TARGET SUMMARY
# ============================================================

def print_target_statistics(
    y_train: pd.Series,
    y_validation: pd.Series,
    y_test: pd.Series,
) -> None:

    print("\nTARGET STATISTICS")
    print("-" * 70)

    summary = pd.DataFrame(
        {
            "Train": y_train.describe(),
            "Validation": y_validation.describe(),
            "Test": y_test.describe(),
        }
    )

    print(
        summary.round(3)
    )


# ============================================================
# SAVE DATA
# ============================================================

def save_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    path: Path,
) -> None:

    output = X.copy()

    output.insert(
        0,
        "timestamp",
        timestamps.values,
    )

    output[TARGET_COLUMN] = (
        y.values
    )

    output.to_csv(
        path,
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("AQI MODEL DATA PREPARATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train = load_split(
        "train.csv"
    )

    validation = load_split(
        "validation.csv"
    )

    test = load_split(
        "test.csv"
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_split(
        train,
        "train",
    )

    validate_split(
        validation,
        "validation",
    )

    validate_split(
        test,
        "test",
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    feature_columns = (
        get_feature_columns(train)
    )

    print("\nFEATURE SELECTION")
    print("-" * 70)

    print(
        f"Total columns:  "
        f"{len(train.columns)}"
    )

    print(
        f"Model features:  "
        f"{len(feature_columns)}"
    )

    print("\nExcluded columns:")

    for column in sorted(
        set(train.columns)
        - set(feature_columns)
    ):
        print(
            f"  - {column}"
        )

    # --------------------------------------------------------
    # Leakage
    # --------------------------------------------------------

    check_target_leakage(
        feature_columns
    )

    # --------------------------------------------------------
    # X / y
    # --------------------------------------------------------

    X_train, y_train = (
        prepare_xy(train)
    )

    X_validation, y_validation = (
        prepare_xy(validation)
    )

    X_test, y_test = (
        prepare_xy(test)
    )

    # --------------------------------------------------------
    # Clean missing features
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        train_timestamps,
    ) = remove_missing_features(
        X_train,
        y_train,
        train["timestamp"],
        "train",
    )

    (
        X_validation,
        y_validation,
        validation_timestamps,
    ) = remove_missing_features(
        X_validation,
        y_validation,
        validation["timestamp"],
        "validation",
    )

    (
        X_test,
        y_test,
        test_timestamps,
    ) = remove_missing_features(
        X_test,
        y_test,
        test["timestamp"],
        "test",
    )

    # --------------------------------------------------------
    # Chronology
    # --------------------------------------------------------

    check_chronology(
        train_timestamps,
        validation_timestamps,
        test_timestamps,
    )

    # --------------------------------------------------------
    # Target statistics
    # --------------------------------------------------------

    print_target_statistics(
        y_train,
        y_validation,
        y_test,
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\nFINAL MODEL DATA CHECK")
    print("-" * 70)

    print(
        f"Train features:       "
        f"{X_train.shape}"
    )

    print(
        f"Validation features:  "
        f"{X_validation.shape}"
    )

    print(
        f"Test features:        "
        f"{X_test.shape}"
    )

    print(
        f"Train missing:        "
        f"{X_train.isna().sum().sum()}"
    )

    print(
        f"Validation missing:   "
        f"{X_validation.isna().sum().sum()}"
    )

    print(
        f"Test missing:         "
        f"{X_test.isna().sum().sum()}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print("\nSAVING MODEL-READY DATA")
    print("-" * 70)

    train_path = (
        OUTPUT_DIR / "train_ready.csv"
    )

    validation_path = (
        OUTPUT_DIR
        / "validation_ready.csv"
    )

    test_path = (
        OUTPUT_DIR / "test_ready.csv"
    )

    save_dataset(
        X_train,
        y_train,
        train_timestamps,
        train_path,
    )

    save_dataset(
        X_validation,
        y_validation,
        validation_timestamps,
        validation_path,
    )

    save_dataset(
        X_test,
        y_test,
        test_timestamps,
        test_path,
    )

    print(
        f"Train:       {train_path}"
    )

    print(
        f"Validation:  {validation_path}"
    )

    print(
        f"Test:        {test_path}"
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(
        "MODEL DATA PREPARATION COMPLETED"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()