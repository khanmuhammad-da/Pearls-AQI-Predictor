from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multihorizon_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multihorizon_model_ready"
)


TIME_COLUMN = "timestamp"

TARGETS = {
    "1h": {
        "target": "target_aqi_1h",
        "target_timestamp": "target_timestamp_1h",
        "hours": 1,
    },
    "6h": {
        "target": "target_aqi_6h",
        "target_timestamp": "target_timestamp_6h",
        "hours": 6,
    },
    "24h": {
        "target": "target_aqi_24h",
        "target_timestamp": "target_timestamp_24h",
        "hours": 24,
    },
    "72h": {
        "target": "target_aqi_72h",
        "target_timestamp": "target_timestamp_72h",
        "hours": 72,
    },
}


# Metadata columns.
# These are retained in the source dataset but NOT used as
# model features.
METADATA_COLUMNS = {
    "city",
    "country",
}


# Columns which must never become model features.
NON_FEATURE_COLUMNS = {
    TIME_COLUMN,
    "target_timestamp_1h",
    "target_timestamp_6h",
    "target_timestamp_24h",
    "target_timestamp_72h",
    "target_aqi_1h",
    "target_aqi_6h",
    "target_aqi_24h",
    "target_aqi_72h",
    "city",
    "country",
}


# ============================================================
# PRINT HELPERS
# ============================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset() -> pd.DataFrame:

    print(f"Loading: {INPUT_FILE}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found:\n{INPUT_FILE}"
        )

    # IMPORTANT:
    # Do NOT use dtype_backend="pyarrow" here.
    #
    # The previous error:
    #
    # ArrowNotImplementedError:
    # Function 'greater' has no kernel matching
    # input types (large_string, timestamp[us])
    #
    # happened because target_timestamp columns were Arrow strings.
    df = pd.read_csv(INPUT_FILE)

    print()
    print(f"Rows loaded:    {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    return df


# ============================================================
# DATETIME NORMALIZATION
# ============================================================

def normalize_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    print_header("DATETIME NORMALIZATION")

    # Main forecast-origin timestamp.
    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="coerce",
    )

    if df[TIME_COLUMN].isna().any():

        bad_count = int(df[TIME_COLUMN].isna().sum())

        raise ValueError(
            f"{TIME_COLUMN} contains {bad_count} invalid timestamps."
        )

    # CRITICAL FIX:
    # Explicitly convert EVERY target timestamp column to datetime.
    for config in TARGETS.values():

        column = config["target_timestamp"]

        df[column] = pd.to_datetime(
            df[column],
            errors="coerce",
        )

        if df[column].isna().any():

            bad_count = int(df[column].isna().sum())

            raise ValueError(
                f"{column} contains {bad_count} invalid timestamps."
            )

    df = (
        df
        .sort_values(TIME_COLUMN)
        .reset_index(drop=True)
    )

    print(
        f"Origin timestamp dtype: "
        f"{df[TIME_COLUMN].dtype}"
    )

    for name, config in TARGETS.items():

        column = config["target_timestamp"]

        print(
            f"{name} target timestamp dtype: "
            f"{df[column].dtype}"
        )

    print()
    print("DATETIME NORMALIZATION PASSED")

    return df


# ============================================================
# REQUIRED COLUMN AUDIT
# ============================================================

def audit_required_columns(df: pd.DataFrame) -> None:

    print_header("REQUIRED COLUMN AUDIT")

    required = {
        TIME_COLUMN,
    }

    for config in TARGETS.values():

        required.add(config["target"])
        required.add(config["target_timestamp"])

    missing = sorted(
        required - set(df.columns)
    )

    print(f"Required columns: {len(required)}")
    print(f"Missing columns:  {len(missing)}")

    if missing:

        for column in missing:
            print(f"  - {column}")

        raise KeyError(
            "Required columns are missing."
        )

    print()
    print("REQUIRED COLUMN AUDIT PASSED")


# ============================================================
# TIME GRID AUDIT
# ============================================================

def audit_time_grid(df: pd.DataFrame) -> None:

    print_header("TIME-GRID AUDIT")

    timestamps = df[TIME_COLUMN]

    print(f"Rows:       {len(df):,}")
    print(f"Start:      {timestamps.min()}")
    print(f"End:        {timestamps.max()}")

    gaps = timestamps.diff().dropna()

    print()
    print("Most common timestamp gaps:")

    for gap, count in gaps.value_counts().head(5).items():

        print(
            f"  {gap}: {count:,}"
        )

    expected_gap = pd.Timedelta(hours=1)

    invalid_gaps = gaps[gaps != expected_gap]

    print()
    print(
        f"Non-1-hour gaps: {len(invalid_gaps):,}"
    )

    if len(invalid_gaps) > 0:

        print()
        print("Examples:")

        print(
            invalid_gaps.head(10).to_string()
        )

        raise AssertionError(
            "Dataset does not have a strict 1-hour time grid."
        )

    print()
    print("TIME GRID PASSED")


# ============================================================
# TARGET VALUE AUDIT
# ============================================================

def audit_target_columns(df: pd.DataFrame) -> None:

    print_header("TARGET COLUMN AUDIT")

    for name, config in TARGETS.items():

        target = config["target"]
        target_timestamp = config["target_timestamp"]

        print()
        print(name.upper())

        missing_target = int(
            df[target].isna().sum()
        )

        missing_timestamp = int(
            df[target_timestamp].isna().sum()
        )

        print(
            f"Target missing values:   "
            f"{missing_target}"
        )

        print(
            f"Target timestamp missing: "
            f"{missing_timestamp}"
        )

        if missing_target > 0:

            raise ValueError(
                f"{name}: target contains missing values."
            )

        if missing_timestamp > 0:

            raise ValueError(
                f"{name}: target timestamp contains missing values."
            )

        print(
            f"{name}: target columns valid."
        )

    print()
    print("ALL TARGET COLUMNS PASSED")


# ============================================================
# TARGET TIMESTAMP MAPPING
# ============================================================

def audit_target_timestamp_mapping(
    df: pd.DataFrame,
) -> None:

    print_header("TARGET TIMESTAMP MAPPING AUDIT")

    origin = df[TIME_COLUMN]

    for name, config in TARGETS.items():

        target_timestamp = config["target_timestamp"]
        hours = config["hours"]

        print()
        print(name.upper())

        expected = (
            origin
            + pd.to_timedelta(hours, unit="h")
        )

        actual = df[target_timestamp]

        mismatch = actual != expected

        mismatch_count = int(mismatch.sum())

        print(
            f"Expected offset: t + {hours}h"
        )

        print(
            f"Timestamp mapping mismatches: "
            f"{mismatch_count}"
        )

        if mismatch_count > 0:

            print()
            print(
                df.loc[
                    mismatch,
                    [
                        TIME_COLUMN,
                        target_timestamp,
                    ],
                ]
                .head(10)
                .to_string(index=False)
            )

            raise AssertionError(
                f"{name}: target timestamp mapping "
                f"does not equal t + {hours}h."
            )

        print(
            f"{name}: target timestamp mapping verified."
        )

    print()
    print("ALL TARGET TIMESTAMP MAPPINGS PASSED")


# ============================================================
# OBSERVED DATA BOUNDARY
# ============================================================

def infer_observed_data_end(
    df: pd.DataFrame,
) -> pd.Timestamp:

    latest_origin = df[TIME_COLUMN].max()

    maximum_horizon = max(
        config["hours"]
        for config in TARGETS.values()
    )

    observed_end = (
        latest_origin
        + pd.Timedelta(hours=maximum_horizon)
    )

    print_header("OBSERVED-DATA BOUNDARY")

    print(
        f"Latest forecast origin: "
        f"{latest_origin}"
    )

    print(
        f"Maximum horizon:        "
        f"{maximum_horizon}h"
    )

    print(
        f"Inferred observed end:   "
        f"{observed_end}"
    )

    return observed_end


# ============================================================
# TARGET BOUNDARY AUDIT
# ============================================================

def audit_target_boundaries(
    df: pd.DataFrame,
    observed_end: pd.Timestamp,
) -> None:

    print_header("TARGET BOUNDARY AUDIT")

    latest_origin = df[TIME_COLUMN].max()

    for name, config in TARGETS.items():

        target_timestamp = config["target_timestamp"]
        hours = config["hours"]

        latest_target = df[target_timestamp].max()

        expected_latest = (
            latest_origin
            + pd.Timedelta(hours=hours)
        )

        beyond_end = (
            df[target_timestamp]
            > observed_end
        )

        beyond_count = int(
            beyond_end.sum()
        )

        print()
        print(name.upper())

        print(
            f"Latest origin:        {latest_origin}"
        )

        print(
            f"Latest target:        {latest_target}"
        )

        print(
            f"Expected latest:      {expected_latest}"
        )

        print(
            f"Observed-data end:    {observed_end}"
        )

        print(
            f"Targets beyond observed end: "
            f"{beyond_count}"
        )

        if latest_target != expected_latest:

            raise AssertionError(
                f"{name}: latest target timestamp "
                f"does not equal latest origin + {hours}h."
            )

        if beyond_count > 0:

            print()
            print(
                df.loc[
                    beyond_end,
                    [
                        TIME_COLUMN,
                        target_timestamp,
                    ],
                ]
                .head(10)
                .to_string(index=False)
            )

            raise AssertionError(
                f"{name}: target timestamps exist "
                f"beyond observed-data end."
            )

        print(
            f"{name}: latest target boundary verified."
        )

    print()
    print("ALL TARGET BOUNDARY CHECKS PASSED")


# ============================================================
# CROSS HORIZON SUMMARY
# ============================================================

def print_cross_horizon_summary(
    df: pd.DataFrame,
) -> None:

    print_header("CROSS-HORIZON TARGET SUMMARY")

    latest_origin = df[TIME_COLUMN].max()

    for name, config in TARGETS.items():

        target_timestamp = config["target_timestamp"]

        print(
            f"{name:<5} | "
            f"origins={len(df):,} | "
            f"latest_origin={latest_origin} | "
            f"latest_target={df[target_timestamp].max()}"
        )

    print()
    print("CROSS-HORIZON AUDIT PASSED")


# ============================================================
# FEATURE COLUMN SELECTION
# ============================================================

def get_feature_columns(
    df: pd.DataFrame,
) -> list[str]:

    feature_columns = [
        column
        for column in df.columns
        if column not in NON_FEATURE_COLUMNS
    ]

    return feature_columns


# ============================================================
# FEATURE LEAKAGE AUDIT
# ============================================================

def audit_feature_leakage(
    feature_columns: list[str],
) -> None:

    print_header("FEATURE LEAKAGE AUDIT")

    forbidden_patterns = (
        "target_aqi_",
        "target_timestamp_",
    )

    forbidden = [
        column
        for column in feature_columns
        if any(
            column.startswith(pattern)
            for pattern in forbidden_patterns
        )
    ]

    print(
        f"Feature columns: {len(feature_columns)}"
    )

    print(
        f"Forbidden columns detected: "
        f"{len(forbidden)}"
    )

    if forbidden:

        for column in forbidden:
            print(f"  - {column}")

        raise AssertionError(
            "Future target columns detected in model features."
        )

    print()
    print("FEATURE LEAKAGE AUDIT PASSED")


# ============================================================
# METADATA AUDIT
# ============================================================

def audit_metadata(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:

    print_header("METADATA HANDLING")

    excluded = [
        column
        for column in METADATA_COLUMNS
        if column in df.columns
    ]

    print(
        "Excluded from model features:"
    )

    for column in excluded:
        print(f"  - {column}")

    print()
    print(
        "Reason:"
    )

    print(
        "  These columns describe dataset metadata "
        "and are not numeric predictive features."
    )

    for column in excluded:

        if column in feature_columns:

            raise AssertionError(
                f"Metadata column '{column}' "
                f"was incorrectly included as a feature."
            )

    print()
    print("METADATA HANDLING PASSED")


# ============================================================
# FEATURE TYPE AUDIT
# ============================================================

def audit_feature_types(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:

    print_header("FEATURE TYPE AUDIT")

    non_numeric = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(
            df[column]
        )
    ]

    if non_numeric:

        print(
            "Non-numeric feature columns:"
        )

        for column in non_numeric:
            print(f"  - {column}")

        raise TypeError(
            "All model features must be numeric."
        )

    print(
        f"Numeric feature columns: "
        f"{len(feature_columns)}"
    )

    print()
    print("FEATURE TYPE AUDIT PASSED")


# ============================================================
# NaN AUDIT
# ============================================================

def get_feature_nan_counts(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:

    nan_counts = (
        df[feature_columns]
        .isna()
        .sum()
    )

    return nan_counts[
        nan_counts > 0
    ].sort_values(
        ascending=False
    )


def audit_feature_nan_values(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:

    print_header("FEATURE VALUE AUDIT")

    nan_counts = get_feature_nan_counts(
        df,
        feature_columns,
    )

    if len(nan_counts) == 0:

        print(
            "Features containing NaN values: 0"
        )

        print()
        print(
            "No missing feature values detected."
        )

        return

    print(
        "Features containing NaN values:"
    )

    for column, count in nan_counts.items():

        print(
            f"  - {column}: {count}"
        )

    print()
    print(
        "These NaNs are expected at the beginning "
        "of the time series because lag and rolling "
        "features require historical observations."
    )


# ============================================================
# CREATE HORIZON DATASET
# ============================================================

def prepare_one_horizon(
    df: pd.DataFrame,
    horizon_name: str,
    config: dict,
    feature_columns: list[str],
) -> pd.DataFrame:

    target_column = config["target"]
    target_timestamp_column = config["target_timestamp"]

    columns = (
        [TIME_COLUMN]
        + feature_columns
        + [
            target_column,
            target_timestamp_column,
        ]
    )

    result = df[columns].copy()

    # --------------------------------------------------------
    # IMPORTANT:
    # Do NOT simply fill lag NaNs with zero.
    #
    # A zero AQI lag would be artificial information.
    # Instead, remove rows that do not yet have enough
    # historical observations.
    # --------------------------------------------------------

    before = len(result)

    result = result.dropna(
        subset=feature_columns
        + [target_column]
    ).reset_index(drop=True)

    removed = before - len(result)

    print()
    print(
        f"{horizon_name}: removing {removed:,} "
        f"rows with insufficient historical features."
    )

    if len(result) == 0:

        raise ValueError(
            f"{horizon_name}: no rows remain after "
            f"removing NaN feature rows."
        )

    # --------------------------------------------------------
    # FINAL TYPE NORMALIZATION
    # --------------------------------------------------------

    result[TIME_COLUMN] = pd.to_datetime(
        result[TIME_COLUMN],
        errors="raise",
    )

    result[target_timestamp_column] = pd.to_datetime(
        result[target_timestamp_column],
        errors="raise",
    )

    result[target_column] = pd.to_numeric(
        result[target_column],
        errors="raise",
    )

    # Ensure every feature is numeric.
    for column in feature_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    # --------------------------------------------------------
    # FINAL HORIZON VALIDATION
    # --------------------------------------------------------

    expected_target = (
        result[TIME_COLUMN]
        + pd.to_timedelta(
            config["hours"],
            unit="h",
        )
    )

    timestamp_mismatch = (
        result[target_timestamp_column]
        != expected_target
    )

    mismatch_count = int(
        timestamp_mismatch.sum()
    )

    if mismatch_count > 0:

        raise AssertionError(
            f"{horizon_name}: target timestamp "
            f"mapping failed after preparation."
        )

    # Target must not be missing.
    if result[target_column].isna().any():

        raise ValueError(
            f"{horizon_name}: missing target values "
            f"remain after preparation."
        )

    # Feature NaNs must be zero.
    remaining_nan = (
        result[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    if remaining_nan > 0:

        raise ValueError(
            f"{horizon_name}: feature NaNs remain "
            f"after preparation: {remaining_nan}"
        )

    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    result = (
        result
        .sort_values(TIME_COLUMN)
        .reset_index(drop=True)
    )

    return result


# ============================================================
# FINAL HORIZON AUDIT
# ============================================================

def audit_prepared_horizon(
    df: pd.DataFrame,
    horizon_name: str,
    config: dict,
    feature_columns: list[str],
) -> None:

    target_column = config["target"]
    target_timestamp_column = config["target_timestamp"]
    hours = config["hours"]

    expected_target_timestamp = (
        df[TIME_COLUMN]
        + pd.to_timedelta(
            hours,
            unit="h",
        )
    )

    timestamp_errors = (
        df[target_timestamp_column]
        != expected_target_timestamp
    )

    if timestamp_errors.any():

        raise AssertionError(
            f"{horizon_name}: final target timestamp "
            f"mapping failed."
        )

    if df[target_column].isna().any():

        raise ValueError(
            f"{horizon_name}: final target contains NaNs."
        )

    if df[feature_columns].isna().any().any():

        raise ValueError(
            f"{horizon_name}: final features contain NaNs."
        )

    if not all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in feature_columns
    ):

        raise TypeError(
            f"{horizon_name}: non-numeric feature detected."
        )

    latest_origin = df[TIME_COLUMN].max()

    latest_target = df[target_timestamp_column].max()

    expected_latest = (
        latest_origin
        + pd.Timedelta(hours=hours)
    )

    if latest_target != expected_latest:

        raise AssertionError(
            f"{horizon_name}: latest target boundary failed."
        )


# ============================================================
# SAVE
# ============================================================

def save_horizon_dataset(
    df: pd.DataFrame,
    horizon_name: str,
) -> Path:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        OUTPUT_DIR
        / f"all_{horizon_name}.csv"
    )

    df.to_csv(
        output_file,
        index=False,
    )

    return output_file


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("PREPARE MULTI-HORIZON DATA")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # NORMALIZE DATETIME IMMEDIATELY
    # --------------------------------------------------------

    df = normalize_datetime_columns(df)

    # --------------------------------------------------------
    # REQUIRED COLUMNS
    # --------------------------------------------------------

    audit_required_columns(df)

    # --------------------------------------------------------
    # TIME GRID
    # --------------------------------------------------------

    audit_time_grid(df)

    # --------------------------------------------------------
    # TARGET COLUMNS
    # --------------------------------------------------------

    audit_target_columns(df)

    # --------------------------------------------------------
    # TARGET TIMESTAMP MAPPING
    # --------------------------------------------------------

    audit_target_timestamp_mapping(df)

    # --------------------------------------------------------
    # OBSERVED DATA END
    #
    # IMPORTANT:
    # multihorizon_dataset.csv contains valid forecast
    # origins only.
    #
    # Therefore its final origin is 72h before the actual
    # observed data end.
    # --------------------------------------------------------

    observed_end = infer_observed_data_end(df)

    # --------------------------------------------------------
    # TARGET BOUNDARIES
    # --------------------------------------------------------

    audit_target_boundaries(
        df,
        observed_end,
    )

    # --------------------------------------------------------
    # CROSS HORIZON SUMMARY
    # --------------------------------------------------------

    print_cross_horizon_summary(df)

    # --------------------------------------------------------
    # FEATURE COLUMNS
    # --------------------------------------------------------

    feature_columns = get_feature_columns(df)

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    audit_metadata(
        df,
        feature_columns,
    )

    # --------------------------------------------------------
    # LEAKAGE
    # --------------------------------------------------------

    audit_feature_leakage(
        feature_columns,
    )

    # --------------------------------------------------------
    # FEATURE TYPES
    # --------------------------------------------------------

    audit_feature_types(
        df,
        feature_columns,
    )

    # --------------------------------------------------------
    # FEATURE NAN AUDIT
    # --------------------------------------------------------

    audit_feature_nan_values(
        df,
        feature_columns,
    )

    # --------------------------------------------------------
    # PREPARE EACH HORIZON
    # --------------------------------------------------------

    print_header("CREATING HORIZON-SPECIFIC DATASETS")

    prepared_datasets = {}

    for horizon_name, config in TARGETS.items():

        print()
        print("-" * 70)
        print(
            f"PREPARING {horizon_name.upper()}"
        )
        print("-" * 70)

        prepared = prepare_one_horizon(
            df=df,
            horizon_name=horizon_name,
            config=config,
            feature_columns=feature_columns,
        )

        audit_prepared_horizon(
            df=prepared,
            horizon_name=horizon_name,
            config=config,
            feature_columns=feature_columns,
        )

        prepared_datasets[horizon_name] = prepared

        output_file = save_horizon_dataset(
            prepared,
            horizon_name,
        )

        print()
        print(
            f"{horizon_name}: FINAL AUDIT PASSED"
        )

        print(
            f"Rows:              {len(prepared):,}"
        )

        print(
            f"Features:          {len(feature_columns):,}"
        )

        print(
            f"Origin start:      "
            f"{prepared[TIME_COLUMN].min()}"
        )

        print(
            f"Origin end:        "
            f"{prepared[TIME_COLUMN].max()}"
        )

        print(
            f"Target start:      "
            f"{prepared[config['target_timestamp']].min()}"
        )

        print(
            f"Target end:        "
            f"{prepared[config['target_timestamp']].max()}"
        )

        print(
            f"Saved:             {output_file}"
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_header(
        "MULTI-HORIZON DATA PREPARATION COMPLETED"
    )

    print(
        f"Output directory:\n{OUTPUT_DIR}"
    )

    print()

    for horizon_name, prepared in prepared_datasets.items():

        print(
            f"{horizon_name:<5} | "
            f"rows={len(prepared):,} | "
            f"features={len(feature_columns):,}"
        )

    print()
    print("=" * 70)
    print("ALL HORIZON DATASETS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()