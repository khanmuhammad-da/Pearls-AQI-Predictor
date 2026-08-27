from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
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

HORIZONS = {
    "1h": 1,
    "6h": 6,
    "24h": 24,
    "72h": 72,
}

TIME_COLUMN = "timestamp"
PRIMARY_AQI = "european_aqi"

TARGET_COLUMNS = {
    "1h": "target_aqi_1h",
    "6h": "target_aqi_6h",
    "24h": "target_aqi_24h",
    "72h": "target_aqi_72h",
}

TARGET_TIMESTAMP_COLUMNS = {
    "1h": "target_timestamp_1h",
    "6h": "target_timestamp_6h",
    "24h": "target_timestamp_24h",
    "72h": "target_timestamp_72h",
}

METADATA_COLUMNS = {
    "city",
    "country",
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

MAX_HORIZON = max(HORIZONS.values())


# ============================================================================
# PRINT HELPERS
# ============================================================================

def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================================
# LOAD + DATETIME NORMALIZATION
# ============================================================================

def load_dataset() -> pd.DataFrame:
    section("STRICT HORIZON-AWARE MULTI-HORIZON TEMPORAL SPLIT")

    print(
        """
Forecast horizons:
    1 hour
    6 hours
    24 hours
    72 hours

Split policy:
    Train      = 70%
    Validation = 15%
    Test       = 15%

Temporal policy:
    Strict chronological split.

Boundary policy:
    A target timestamp must remain inside the
    same partition as its forecast origin.

IMPORTANT FIX:
    Model-feature warm-up rows are removed BEFORE
    split boundaries are calculated.

This prevents expected lag/rolling NaNs from entering
train, validation, or test datasets.
"""
    )

    print(f"Loading: {INPUT_PATH}")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found:\n{INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required = [
        TIME_COLUMN,
        *TARGET_COLUMNS.values(),
        *TARGET_TIMESTAMP_COLUMNS.values(),
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "Required columns are missing:\n"
            + "\n".join(f"  - {c}" for c in missing)
        )

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="raise",
    )

    for column in TARGET_TIMESTAMP_COLUMNS.values():
        df[column] = pd.to_datetime(
            df[column],
            errors="raise",
        )

    df = (
        df.sort_values(TIME_COLUMN)
        .reset_index(drop=True)
    )

    if df[TIME_COLUMN].duplicated().any():
        duplicates = df.loc[
            df[TIME_COLUMN].duplicated(),
            TIME_COLUMN,
        ]

        raise AssertionError(
            "Duplicate origin timestamps detected.\n"
            f"{duplicates.head(10).to_string(index=False)}"
        )

    print()
    print(f"Rows loaded:    {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")
    print(f"Start:          {df[TIME_COLUMN].min()}")
    print(f"End:            {df[TIME_COLUMN].max()}")

    return df


# ============================================================================
# TIME GRID
# ============================================================================

def audit_time_grid(df: pd.DataFrame, allow_warmup_gap: bool = False) -> None:
    section("TIME-GRID AUDIT")

    timestamps = df[TIME_COLUMN]
    gaps = timestamps.diff().dropna()

    print(f"Rows:       {len(df):,}")
    print(f"Start:      {timestamps.min()}")
    print(f"End:        {timestamps.max()}")

    print()
    print("Most common timestamp gaps:")

    for gap, count in gaps.value_counts().head(10).items():
        print(f"  {gap}: {count:,}")

    invalid = gaps[gaps != pd.Timedelta(hours=1)]

    print()
    print(f"Non-1-hour gaps: {len(invalid):,}")

    if not invalid.empty:
        print()
        print(invalid.head(10))

        if not allow_warmup_gap:
            raise AssertionError(
                "Timestamp grid is not strictly hourly."
            )

    print()
    print("TIME GRID PASSED")


# ============================================================================
# OBSERVED DATA END
# ============================================================================

def infer_observed_data_end(df: pd.DataFrame) -> pd.Timestamp:
    origin_end = df[TIME_COLUMN].max()

    observed_end = (
        origin_end
        + pd.Timedelta(hours=MAX_HORIZON)
    )

    section("OBSERVED-DATA BOUNDARY")

    print(f"Latest forecast origin: {origin_end}")
    print(f"Maximum horizon:        {MAX_HORIZON}h")
    print(f"Inferred observed end:   {observed_end}")

    return observed_end


# ============================================================================
# TARGET AUDIT
# ============================================================================

def validate_horizon_mapping(
    df: pd.DataFrame,
    horizon_name: str,
    horizon_hours: int,
    observed_end: pd.Timestamp,
) -> None:

    target_column = TARGET_COLUMNS[horizon_name]
    target_timestamp_column = TARGET_TIMESTAMP_COLUMNS[horizon_name]

    print()
    print(horizon_name.upper())

    expected_timestamps = (
        df[TIME_COLUMN]
        + pd.Timedelta(hours=horizon_hours)
    )

    actual_timestamps = df[target_timestamp_column]

    # Exact timestamp mapping.
    mapping_ok = actual_timestamps.eq(expected_timestamps)

    if not mapping_ok.all():
        bad = df.loc[
            ~mapping_ok,
            [TIME_COLUMN, target_timestamp_column],
        ].copy()

        bad["expected"] = expected_timestamps.loc[
            ~mapping_ok
        ].to_numpy()

        print(bad.head(10).to_string(index=False))

        raise AssertionError(
            f"{horizon_name}: target timestamp does not "
            f"equal t+{horizon_hours}h."
        )

    # Target must be inside the reconstructed observed data.
    beyond = actual_timestamps > observed_end

    print(
        f"{horizon_name}: rows with target beyond "
        f"observed end = {beyond.sum():,}"
    )

    if beyond.any():
        raise AssertionError(
            f"{horizon_name}: target exceeds observed-data end."
        )

    # Target must be after origin.
    if (actual_timestamps <= df[TIME_COLUMN]).any():
        raise AssertionError(
            f"{horizon_name}: target timestamp is not "
            "strictly after origin."
        )

    # Target values must exist.
    missing_target = df[target_column].isna()

    print(
        f"{horizon_name}: missing target values = "
        f"{missing_target.sum():,}"
    )

    if missing_target.any():
        raise AssertionError(
            f"{horizon_name}: missing target AQI values."
        )

    # Verify target AQI against source AQI where the target timestamp
    # is represented in this dataframe.
    if PRIMARY_AQI in df.columns:

        source_lookup = (
            df[[TIME_COLUMN, PRIMARY_AQI]]
            .drop_duplicates(TIME_COLUMN)
            .set_index(TIME_COLUMN)[PRIMARY_AQI]
        )

        expected_values = actual_timestamps.map(source_lookup)

        comparable = (
            expected_values.notna()
            & df[target_column].notna()
        )

        if comparable.any():

            actual_values = df.loc[
                comparable,
                target_column,
            ].to_numpy()

            expected = expected_values.loc[
                comparable
            ].to_numpy()

            if not np.array_equal(actual_values, expected):
                mismatch = (
                    comparable
                    & df[target_column].ne(expected_values)
                )

                print(
                    df.loc[
                        mismatch,
                        [
                            TIME_COLUMN,
                            target_column,
                            target_timestamp_column,
                        ],
                    ]
                    .head(10)
                    .to_string(index=False)
                )

                raise AssertionError(
                    f"{horizon_name}: target AQI does not "
                    f"match AQI at t+{horizon_hours}h."
                )

        print(
            f"{horizon_name}: target AQI mapping verified."
        )

    print(
        f"{horizon_name}: t + {horizon_hours}h "
        "boundary verified."
    )


def audit_all_horizons(
    df: pd.DataFrame,
    observed_end: pd.Timestamp,
) -> None:

    section("HORIZON TARGET AUDIT")

    for horizon_name, horizon_hours in HORIZONS.items():
        validate_horizon_mapping(
            df=df,
            horizon_name=horizon_name,
            horizon_hours=horizon_hours,
            observed_end=observed_end,
        )

    print()
    print("ALL HORIZON TARGET CHECKS PASSED")


# ============================================================================
# FEATURE SCHEMA
# ============================================================================

def get_feature_columns(df: pd.DataFrame) -> list[str]:

    excluded = {
        TIME_COLUMN,
        PRIMARY_AQI,
        *TARGET_COLUMNS.values(),
        *TARGET_TIMESTAMP_COLUMNS.values(),
        *METADATA_COLUMNS,
    }

    features = [
        column
        for column in df.columns
        if column not in excluded
    ]

    if not features:
        raise ValueError("No model feature columns found.")

    non_numeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric:
        raise TypeError(
            "Non-numeric model features detected:\n"
            + "\n".join(f"  - {c}" for c in non_numeric)
        )

    return features


def audit_feature_schema(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:

    section("FEATURE SCHEMA AUDIT")

    print(f"Model features: {len(feature_columns)}")

    print()
    print("Excluded metadata:")

    for column in sorted(METADATA_COLUMNS):
        if column in df.columns:
            print(f"  - {column}")

    if PRIMARY_AQI in df.columns:
        print()
        print(
            f"Excluded current target source: "
            f"{PRIMARY_AQI}"
        )

    forbidden = (
        set(TARGET_COLUMNS.values())
        | set(TARGET_TIMESTAMP_COLUMNS.values())
    )

    leakage = sorted(
        set(feature_columns) & forbidden
    )

    if leakage:
        raise AssertionError(
            "Target leakage detected:\n"
            + "\n".join(f"  - {c}" for c in leakage)
        )

    print()
    print(f"Numeric model features: {len(feature_columns)}")
    print("FEATURE SCHEMA PASSED")


# ============================================================================
# FEATURE WARM-UP / INVALID VALUE CLEANUP
# ============================================================================

def remove_feature_warmup_rows(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:

    section("FEATURE WARM-UP / NaN HANDLING")

    feature_frame = df[feature_columns]

    # Correct implementation:
    # DataFrame.map() applies a function to individual scalar values.
    # Therefore the old code's `lambda s: s.isin(...)` was invalid because
    # `s` was a float, not a Series.
    #
    # Use pandas/numpy vectorized operations instead.
    nan_mask = feature_frame.isna().any(axis=1)

    numeric_values = feature_frame.to_numpy(dtype=float)

    inf_mask = np.isinf(numeric_values).any(axis=1)

    invalid_mask = nan_mask | inf_mask

    invalid_count = int(invalid_mask.sum())

    print(f"Rows before cleanup: {len(df):,}")
    print(f"Rows with invalid features: {invalid_count:,}")

    if invalid_count:

        valid_indices = df.index[~invalid_mask]

        if len(valid_indices) == 0:
            raise ValueError(
                "No rows remain after feature warm-up cleanup."
            )

        first_valid_index = valid_indices[0]

        print(
            f"First valid origin: "
            f"{df.loc[first_valid_index, TIME_COLUMN]}"
        )

        print(
            "These rows are removed because lag/rolling "
            "features do not have enough historical data."
        )

    clean = (
        df.loc[~invalid_mask]
        .copy()
        .reset_index(drop=True)
    )

    if clean.empty:
        raise ValueError(
            "No rows remain after feature warm-up cleanup."
        )

    clean_values = clean[feature_columns].to_numpy(dtype=float)

    if not np.isfinite(clean_values).all():
        raise AssertionError(
            "NaN or infinite values remain in model features."
        )

    print(f"Rows after cleanup:  {len(clean):,}")
    print(
        f"Removed warm-up rows: "
        f"{len(df) - len(clean):,}"
    )

    print("FEATURE WARM-UP CLEANUP PASSED")

    return clean


# ============================================================================
# SPLIT BOUNDARIES
# ============================================================================

def calculate_split_boundaries(
    df: pd.DataFrame,
) -> tuple[pd.Timestamp, pd.Timestamp]:

    n = len(df)

    if n < 10:
        raise ValueError(
            "Dataset is too small to create temporal splits."
        )

    if not np.isclose(
        TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO,
        1.0,
    ):
        raise ValueError(
            "Train/validation/test ratios must sum to 1."
        )

    train_end_index = int(n * TRAIN_RATIO)

    validation_end_index = int(
        n * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        0 < train_end_index < validation_end_index < n
    ):
        raise ValueError(
            "Invalid temporal split boundaries."
        )

    train_boundary = df[TIME_COLUMN].iloc[
        train_end_index
    ]

    validation_boundary = df[TIME_COLUMN].iloc[
        validation_end_index
    ]

    return train_boundary, validation_boundary


# ============================================================================
# HORIZON-AWARE MASKS
# ============================================================================

def create_partition_masks(
    df: pd.DataFrame,
    horizon_hours: int,
    train_boundary: pd.Timestamp,
    validation_boundary: pd.Timestamp,
) -> dict[str, pd.Series]:

    origin = df[TIME_COLUMN]

    target = (
        origin
        + pd.Timedelta(hours=horizon_hours)
    )

    # Train:
    # Both origin and target must be before the train boundary.
    train_mask = (
        (origin < train_boundary)
        & (target < train_boundary)
    )

    # Validation:
    # Origin must be in validation interval AND target must
    # remain inside validation interval.
    validation_mask = (
        (origin >= train_boundary)
        & (origin < validation_boundary)
        & (target < validation_boundary)
    )

    # Test:
    # Test starts at the validation boundary. Targets may extend
    # beyond the origin boundary because the observed-data end
    # was reconstructed using the maximum forecast horizon.
    test_mask = (
        origin >= validation_boundary
    )

    return {
        "train": train_mask,
        "validation": validation_mask,
        "test": test_mask,
    }


# ============================================================================
# PARTITION AUDIT
# ============================================================================

def audit_partition(
    partition_df: pd.DataFrame,
    partition_name: str,
    horizon_name: str,
    horizon_hours: int,
    partition_start: pd.Timestamp | None,
    partition_end: pd.Timestamp | None,
    feature_columns: list[str],
) -> None:

    target_timestamp_column = TARGET_TIMESTAMP_COLUMNS[
        horizon_name
    ]

    target_column = TARGET_COLUMNS[horizon_name]

    if partition_df.empty:
        raise AssertionError(
            f"{horizon_name} {partition_name}: "
            "partition is empty."
        )

    origins = partition_df[TIME_COLUMN]
    targets = partition_df[target_timestamp_column]

    # Origin boundaries.
    if partition_start is not None:
        if origins.min() < partition_start:
            raise AssertionError(
                f"{horizon_name} {partition_name}: "
                "origin before partition start."
            )

    if partition_end is not None:
        if (origins >= partition_end).any():
            raise AssertionError(
                f"{horizon_name} {partition_name}: "
                "origin outside partition end."
            )

    # Target boundaries.
    if partition_start is not None:
        if targets.min() < partition_start:
            raise AssertionError(
                f"{horizon_name} {partition_name}: "
                "target before partition start."
            )

    if partition_end is not None:
        if (targets >= partition_end).any():
            raise AssertionError(
                f"{horizon_name} {partition_name}: "
                "target crosses partition boundary."
            )

    # Exact t+h mapping.
    expected_targets = (
        origins
        + pd.Timedelta(hours=horizon_hours)
    )

    if not (
        expected_targets.reset_index(drop=True)
        == targets.reset_index(drop=True)
    ).all():
        raise AssertionError(
            f"{horizon_name} {partition_name}: "
            "target mapping is incorrect."
        )

    # Target validity.
    if partition_df[target_column].isna().any():
        raise AssertionError(
            f"{horizon_name} {partition_name}: "
            "missing target values."
        )

    # Feature validity.
    feature_values = partition_df[
        feature_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(feature_values).all():
        raise AssertionError(
            f"{horizon_name} {partition_name}: "
            "model features contain NaN or infinite values."
        )

    print(
        f"  {partition_name:<10} "
        f"rows={len(partition_df):>5,} | "
        f"origin={origins.min()} → {origins.max()} | "
        f"target={targets.min()} → {targets.max()}"
    )


# ============================================================================
# SAVE ONE HORIZON
# ============================================================================

def process_horizon(
    df: pd.DataFrame,
    horizon_name: str,
    horizon_hours: int,
    train_boundary: pd.Timestamp,
    validation_boundary: pd.Timestamp,
    feature_columns: list[str],
) -> None:

    section(f"PROCESSING {horizon_name.upper()}")

    masks = create_partition_masks(
        df=df,
        horizon_hours=horizon_hours,
        train_boundary=train_boundary,
        validation_boundary=validation_boundary,
    )

    train_df = (
        df.loc[masks["train"]]
        .copy()
        .reset_index(drop=True)
    )

    validation_df = (
        df.loc[masks["validation"]]
        .copy()
        .reset_index(drop=True)
    )

    test_df = (
        df.loc[masks["test"]]
        .copy()
        .reset_index(drop=True)
    )

    print(f"Train rows:       {len(train_df):,}")
    print(f"Validation rows:  {len(validation_df):,}")
    print(f"Test rows:        {len(test_df):,}")

    # Every cleaned origin must belong to exactly one partition.
    total_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    expected_rows = len(df)

    # Horizon-aware train/validation exclusion near boundaries is expected.
    # Therefore only test/train/validation rows are checked for overlap;
    # rows excluded because their targets cross a boundary are intentionally
    # not assigned to a partition.
    if total_rows > expected_rows:
        raise AssertionError(
            f"{horizon_name}: partition rows exceed source rows."
        )

    # No origin overlap.
    train_origins = set(train_df[TIME_COLUMN])
    validation_origins = set(validation_df[TIME_COLUMN])
    test_origins = set(test_df[TIME_COLUMN])

    if train_origins & validation_origins:
        raise AssertionError(
            f"{horizon_name}: train/validation overlap."
        )

    if train_origins & test_origins:
        raise AssertionError(
            f"{horizon_name}: train/test overlap."
        )

    if validation_origins & test_origins:
        raise AssertionError(
            f"{horizon_name}: validation/test overlap."
        )

    # Final output schema.
    output_columns = [
        TIME_COLUMN,
        *feature_columns,
        TARGET_COLUMNS[horizon_name],
        TARGET_TIMESTAMP_COLUMNS[horizon_name],
    ]

    output_columns = list(
        dict.fromkeys(output_columns)
    )

    train_output = train_df[output_columns].copy()
    validation_output = validation_df[output_columns].copy()
    test_output = test_df[output_columns].copy()

    # Partition audits.
    observed_start = df[TIME_COLUMN].min()

    audit_partition(
        train_output,
        "Train",
        horizon_name,
        horizon_hours,
        observed_start,
        train_boundary,
        feature_columns,
    )

    audit_partition(
        validation_output,
        "Validation",
        horizon_name,
        horizon_hours,
        train_boundary,
        validation_boundary,
        feature_columns,
    )

    audit_partition(
        test_output,
        "Test",
        horizon_name,
        horizon_hours,
        validation_boundary,
        None,
        feature_columns,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = OUTPUT_DIR / f"train_{horizon_name}.csv"

    validation_path = (
        OUTPUT_DIR / f"validation_{horizon_name}.csv"
    )

    test_path = OUTPUT_DIR / f"test_{horizon_name}.csv"

    train_output.to_csv(
        train_path,
        index=False,
    )

    validation_output.to_csv(
        validation_path,
        index=False,
    )

    test_output.to_csv(
        test_path,
        index=False,
    )

    print()
    print(f"Saved train:      {train_path}")
    print(f"Saved validation: {validation_path}")
    print(f"Saved test:       {test_path}")

    print()
    print(
        f"{horizon_name}: FINAL PARTITION AUDIT PASSED"
    )


# ============================================================================
# CROSS-HORIZON SUMMARY
# ============================================================================

def print_cross_horizon_summary(
    df: pd.DataFrame,
) -> None:

    section("CROSS-HORIZON TARGET SUMMARY")

    for horizon_name, horizon_hours in HORIZONS.items():

        target_timestamp_column = (
            TARGET_TIMESTAMP_COLUMNS[horizon_name]
        )

        latest_origin = df[TIME_COLUMN].max()

        latest_target = (
            df[target_timestamp_column].max()
        )

        expected_target = (
            latest_origin
            + pd.Timedelta(hours=horizon_hours)
        )

        if latest_target != expected_target:
            raise AssertionError(
                f"{horizon_name}: latest target does not "
                "equal latest origin + horizon."
            )

        print(
            f"{horizon_name:<5} | "
            f"origins={len(df):,} | "
            f"latest_origin={latest_origin} | "
            f"latest_target={latest_target}"
        )

    print()
    print("CROSS-HORIZON AUDIT PASSED")


# ============================================================================
# FINAL SAVED-FILE AUDIT
# ============================================================================

def audit_saved_files(
    feature_columns: list[str],
) -> None:

    section("FINAL SAVED-FILE AUDIT")

    expected_feature_count = len(feature_columns)

    for horizon_name in HORIZONS:

        for split_name in (
            "train",
            "validation",
            "test",
        ):

            path = OUTPUT_DIR / (
                f"{split_name}_{horizon_name}.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing output file: {path}"
                )

            check = pd.read_csv(path)

            check[TIME_COLUMN] = pd.to_datetime(
                check[TIME_COLUMN],
                errors="raise",
            )

            check[
                TARGET_TIMESTAMP_COLUMNS[horizon_name]
            ] = pd.to_datetime(
                check[
                    TARGET_TIMESTAMP_COLUMNS[horizon_name]
                ],
                errors="raise",
            )

            expected_columns = [
                TIME_COLUMN,
                *feature_columns,
                TARGET_COLUMNS[horizon_name],
                TARGET_TIMESTAMP_COLUMNS[horizon_name],
            ]

            if list(check.columns) != expected_columns:
                raise AssertionError(
                    f"{horizon_name} {split_name}: "
                    "schema mismatch."
                )

            feature_values = check[
                feature_columns
            ].to_numpy(dtype=float)

            if not np.isfinite(feature_values).all():
                raise AssertionError(
                    f"{horizon_name} {split_name}: "
                    "saved features contain NaN or infinite values."
                )

            if check[
                TARGET_COLUMNS[horizon_name]
            ].isna().any():

                raise AssertionError(
                    f"{horizon_name} {split_name}: "
                    "saved target contains NaN."
                )

            # Exact target timestamp mapping in saved files.
            expected_targets = (
                check[TIME_COLUMN]
                + pd.Timedelta(hours=HORIZONS[horizon_name])
            )

            actual_targets = check[
                TARGET_TIMESTAMP_COLUMNS[horizon_name]
            ]

            if not expected_targets.eq(actual_targets).all():
                raise AssertionError(
                    f"{horizon_name} {split_name}: "
                    "saved target timestamps do not match t+h."
                )

            print(
                f"{horizon_name:<5} {split_name:<12} "
                f"rows={len(check):>5,} | "
                f"features={expected_feature_count:>3} | "
                f"columns={len(check.columns):>3}"
            )

    print()
    print("FINAL SAVED-FILE AUDIT PASSED")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    df = load_dataset()

    # ------------------------------------------------------------------------
    # Source-level target/time audits.
    # ------------------------------------------------------------------------

    audit_time_grid(df)

    observed_end = infer_observed_data_end(df)

    audit_all_horizons(
        df=df,
        observed_end=observed_end,
    )

    # ------------------------------------------------------------------------
    # Determine exact model schema BEFORE cleaning.
    # ------------------------------------------------------------------------

    feature_columns = get_feature_columns(df)

    audit_feature_schema(
        df,
        feature_columns,
    )

    # ------------------------------------------------------------------------
    # CRITICAL:
    # Remove warm-up rows BEFORE calculating split boundaries.
    # ------------------------------------------------------------------------

    df = remove_feature_warmup_rows(
        df,
        feature_columns,
    )

    # The cleaned dataframe should remain strictly hourly because only
    # the initial warm-up rows are removed.
    audit_time_grid(df)

    # Re-check target mappings after cleanup.
    audit_all_horizons(
        df=df,
        observed_end=observed_end,
    )

    # ------------------------------------------------------------------------
    # Calculate 70/15/15 boundaries on VALID MODEL ORIGINS.
    # ------------------------------------------------------------------------

    train_boundary, validation_boundary = (
        calculate_split_boundaries(df)
    )

    section("MODEL-ORIGIN SPLIT BOUNDARIES")

    print(f"Train boundary:      {train_boundary}")
    print(f"Validation boundary: {validation_boundary}")

    print()
    print("Horizon-aware rule:")
    print(
        "  Train target must be before "
        "the train/validation boundary."
    )
    print(
        "  Validation target must be before "
        "the validation/test boundary."
    )
    print(
        "  Test targets may extend through "
        "the observed-data end."
    )

    # ------------------------------------------------------------------------
    # Process each horizon independently.
    # ------------------------------------------------------------------------

    for horizon_name, horizon_hours in HORIZONS.items():

        process_horizon(
            df=df,
            horizon_name=horizon_name,
            horizon_hours=horizon_hours,
            train_boundary=train_boundary,
            validation_boundary=validation_boundary,
            feature_columns=feature_columns,
        )

    # ------------------------------------------------------------------------
    # Final cross-horizon checks.
    # ------------------------------------------------------------------------

    print_cross_horizon_summary(df)

    audit_saved_files(feature_columns)

    # ------------------------------------------------------------------------
    # Completion.
    # ------------------------------------------------------------------------

    section("MULTI-HORIZON SPLIT COMPLETED")

    print(f"Output directory:\n{OUTPUT_DIR}")

    print()
    print("Generated files:")

    for horizon_name in HORIZONS:
        print(f"  train_{horizon_name}.csv")
        print(f"  validation_{horizon_name}.csv")
        print(f"  test_{horizon_name}.csv")

    print()
    print("=" * 70)
    print("ALL HORIZON-AWARE MODEL-READY SPLITS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
