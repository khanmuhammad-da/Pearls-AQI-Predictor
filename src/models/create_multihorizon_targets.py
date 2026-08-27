from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path("data/processed/features.csv")
OUTPUT_PATH = Path("data/processed/multihorizon_dataset.csv")

TIME = "timestamp"
TARGET = "european_aqi"

HORIZONS = {
    "1h": 1,
    "6h": 6,
    "24h": 24,
    "72h": 72,
}


# ============================================================
# LOAD DATA
# ============================================================

def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    if TIME not in df.columns:
        raise ValueError(f"Required column '{TIME}' not found.")

    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' not found.")

    df[TIME] = pd.to_datetime(df[TIME])

    df = (
        df.sort_values(TIME)
        .drop_duplicates(subset=[TIME])
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    return df


# ============================================================
# TIME GRID AUDIT
# ============================================================

def audit_time_grid(df: pd.DataFrame) -> None:
    print()
    print("TIME-GRID AUDIT")
    print("-" * 70)

    print(f"Rows:       {len(df):,}")
    print(f"Start:      {df[TIME].min()}")
    print(f"End:        {df[TIME].max()}")

    gaps = df[TIME].diff().dropna()

    print("Most common timestamp gaps:")

    if len(gaps) > 0:
        for gap, count in gaps.value_counts().head(10).items():
            print(f"  {gap}: {count:,}")

        invalid = gaps[gaps != pd.Timedelta(hours=1)]

        print(f"Non-1-hour gaps: {len(invalid):,}")

        if len(invalid) > 0:
            print()
            print("WARNING: Dataset is not a continuous hourly grid.")
            print(invalid.head(20).to_string())

            raise AssertionError(
                "Timestamp grid contains non-1-hour gaps."
            )


# ============================================================
# CREATE FUTURE TARGETS
# ============================================================

def create_future_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    print()
    print("Creating future targets...")

    # Exact timestamp -> AQI lookup.
    # This avoids positional assumptions and explicitly implements:
    # target(t, h) = AQI at timestamp(t) + h hours.
    indexed_aqi = df.set_index(TIME)[TARGET]

    for name, horizon in HORIZONS.items():

        target_timestamp_column = f"target_timestamp_{name}"
        target_column = f"target_aqi_{name}"

        df[target_timestamp_column] = (
            df[TIME] + pd.Timedelta(hours=horizon)
        )

        df[target_column] = (
            df[target_timestamp_column].map(indexed_aqi)
        )

    return df


# ============================================================
# TARGET BOUNDARY AUDIT
# ============================================================

def verify_targets(df: pd.DataFrame) -> None:
    print()
    print("=" * 70)
    print("TARGET BOUNDARY AUDIT")
    print("=" * 70)

    dataset_start = df[TIME].min()
    dataset_end = df[TIME].max()

    indexed_aqi = df.set_index(TIME)[TARGET]

    for name, horizon in HORIZONS.items():

        target_timestamp_column = f"target_timestamp_{name}"
        target_column = f"target_aqi_{name}"

        print()
        print(name.upper())

        # --------------------------------------------------------
        # Required columns
        # --------------------------------------------------------

        required = [
            target_timestamp_column,
            target_column,
        ]

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise AssertionError(
                f"{name}: missing columns: {missing}"
            )

        # --------------------------------------------------------
        # Exact timestamp arithmetic
        # --------------------------------------------------------

        expected_timestamp = (
            df[TIME] + pd.Timedelta(hours=horizon)
        )

        timestamp_ok = (
            df[target_timestamp_column] == expected_timestamp
        )

        if not timestamp_ok.all():
            bad = df.loc[
                ~timestamp_ok,
                [
                    TIME,
                    target_timestamp_column,
                ],
            ].head(10)

            print(bad.to_string(index=False))

            raise AssertionError(
                f"{name}: target timestamp does not equal "
                f"origin timestamp + {horizon}h."
            )

        # --------------------------------------------------------
        # Identify targets beyond the ORIGINAL dataset boundary
        # --------------------------------------------------------

        target_inside_dataset = (
            df[target_timestamp_column] <= dataset_end
        )

        outside_count = int((~target_inside_dataset).sum())

        print(
            f"Rows with target beyond dataset end: "
            f"{outside_count:,}"
        )

        # On a complete hourly grid, exactly `horizon` final
        # origins cannot have an observed target.
        if outside_count != horizon:
            raise AssertionError(
                f"{name}: expected {horizon} boundary rows outside "
                f"dataset, found {outside_count}."
            )

        # --------------------------------------------------------
        # Verify actual target mapping for valid targets only
        # --------------------------------------------------------

        valid = target_inside_dataset

        expected_target = (
            df.loc[valid, target_timestamp_column]
            .map(indexed_aqi)
        )

        actual_target = df.loc[valid, target_column]

        comparison = np.isclose(
            actual_target.to_numpy(dtype=float),
            expected_target.to_numpy(dtype=float),
            equal_nan=True,
        )

        if not comparison.all():
            bad_indices = (
                df.loc[valid]
                .index[~comparison]
            )

            bad = df.loc[
                bad_indices[:10],
                [
                    TIME,
                    TARGET,
                    target_timestamp_column,
                    target_column,
                ],
            ]

            print()
            print("First target mismatches:")
            print(bad.to_string(index=False))

            raise AssertionError(
                f"{name}: target value does not equal "
                f"AQI at target timestamp."
            )

        # --------------------------------------------------------
        # Valid target must not be missing
        # --------------------------------------------------------

        missing_targets = int(
            df.loc[valid, target_column].isna().sum()
        )

        print(
            f"Missing targets inside dataset: "
            f"{missing_targets:,}"
        )

        if missing_targets > 0:
            raise AssertionError(
                f"{name}: target timestamp exists but "
                f"target AQI is missing."
            )

        print(f"{name}: target mapping verified.")
        print(
            f"{name}: t + {horizon}h boundary verified."
        )

    print()
    print("ALL TARGET BOUNDARY CHECKS PASSED")


# ============================================================
# REMOVE INVALID END-OF-DATA FORECAST ORIGINS
# ============================================================

def remove_boundary_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:

    print()
    print("REMOVING INVALID FORECAST ORIGINS")
    print("-" * 70)

    dataset_end = df[TIME].max()

    max_horizon = max(HORIZONS.values())

    valid_end = (
        dataset_end
        - pd.Timedelta(hours=max_horizon)
    )

    print(f"Dataset end:        {dataset_end}")
    print(f"Maximum horizon:    {max_horizon}h")
    print(f"Latest valid origin: {valid_end}")

    mask = df[TIME] <= valid_end

    removed = int((~mask).sum())

    result = (
        df.loc[mask]
        .copy()
        .reset_index(drop=True)
    )

    print(f"Rows removed:       {removed:,}")
    print(f"Rows remaining:     {len(result):,}")

    # For a complete hourly dataset and a maximum horizon of 72h,
    # exactly 72 rows should be removed.
    expected_removed = max_horizon

    if removed != expected_removed:
        raise AssertionError(
            f"Expected {expected_removed} rows to be removed "
            f"for the maximum horizon, but removed {removed}."
        )

    return result


# ============================================================
# FINAL DATASET AUDIT
# ============================================================

def verify_final_dataset(
    df: pd.DataFrame,
    original_dataset_end: pd.Timestamp,
) -> None:

    print()
    print("=" * 70)
    print("FINAL MULTI-HORIZON DATASET AUDIT")
    print("=" * 70)

    final_origin_end = df[TIME].max()

    print(f"Final origin start: {df[TIME].min()}")
    print(f"Final origin end:   {final_origin_end}")
    print(f"Observed data end:  {original_dataset_end}")

    for name, horizon in HORIZONS.items():

        target_timestamp_column = f"target_timestamp_{name}"
        target_column = f"target_aqi_{name}"

        # --------------------------------------------------------
        # Required columns
        # --------------------------------------------------------

        required = [
            target_timestamp_column,
            target_column,
        ]

        missing_columns = [
            c for c in required
            if c not in df.columns
        ]

        if missing_columns:
            raise AssertionError(
                f"{name}: missing columns: {missing_columns}"
            )

        # --------------------------------------------------------
        # No missing targets
        # --------------------------------------------------------

        missing = int(
            df[target_column].isna().sum()
        )

        if missing > 0:
            raise AssertionError(
                f"{name}: {missing} missing target values "
                f"remain after boundary filtering."
            )

        # --------------------------------------------------------
        # Exact target timestamp
        # --------------------------------------------------------

        expected = (
            df[TIME]
            + pd.Timedelta(hours=horizon)
        )

        timestamp_ok = (
            df[target_timestamp_column] == expected
        )

        if not timestamp_ok.all():
            raise AssertionError(
                f"{name}: target timestamp is not exactly "
                f"origin timestamp + {horizon}h."
            )

        # --------------------------------------------------------
        # CRITICAL FIX:
        # Compare against the ORIGINAL observed-data end.
        #
        # Do NOT use df[TIME].max() here. After removing the final
        # 72 origins, df[TIME].max() is 72 hours earlier than the
        # actual observed dataset end.
        # --------------------------------------------------------

        beyond_original_end = (
            df[target_timestamp_column]
            > original_dataset_end
        )

        beyond_count = int(beyond_original_end.sum())

        if beyond_count > 0:
            bad = df.loc[
                beyond_original_end,
                [
                    TIME,
                    target_timestamp_column,
                    target_column,
                ],
            ].head(10)

            print()
            print(
                f"{name}: target timestamps beyond "
                f"original observed data end:"
            )
            print(bad.to_string(index=False))

            raise AssertionError(
                f"{name}: {beyond_count} target timestamp(s) "
                f"still exceed original dataset end."
            )

        # --------------------------------------------------------
        # Target must be exactly h hours after origin
        # --------------------------------------------------------

        actual_delta = (
            df[target_timestamp_column] - df[TIME]
        )

        if not (
            actual_delta == pd.Timedelta(hours=horizon)
        ).all():
            raise AssertionError(
                f"{name}: temporal boundary violation."
            )

        # --------------------------------------------------------
        # Last target timestamp should be exactly within the
        # original observed dataset boundary.
        # --------------------------------------------------------

        expected_latest_target = (
            final_origin_end
            + pd.Timedelta(hours=horizon)
        )

        if expected_latest_target > original_dataset_end:
            raise AssertionError(
                f"{name}: latest target exceeds original "
                f"dataset end."
            )

        print(
            f"{name}: PASS | "
            f"rows={len(df):,} | "
            f"target=t+{horizon}h | "
            f"latest_target={expected_latest_target}"
        )

    print()
    print("FINAL DATASET AUDIT PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATE MULTI-HORIZON TARGETS")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print()
    print("Loading feature dataset...")

    df = load_data(INPUT_PATH)

    print(f"Loaded rows: {len(df):,}")
    print(f"Loaded columns: {len(df.columns):,}")

    # Preserve the true observed-data boundary BEFORE filtering.
    original_dataset_end = df[TIME].max()
    original_dataset_start = df[TIME].min()

    # --------------------------------------------------------
    # Time audit
    # --------------------------------------------------------

    audit_time_grid(df)

    # --------------------------------------------------------
    # Create targets
    # --------------------------------------------------------

    df = create_future_targets(df)

    # --------------------------------------------------------
    # Verify targets before removing invalid origins
    # --------------------------------------------------------

    verify_targets(df)

    # --------------------------------------------------------
    # Remove end-of-data origins
    # --------------------------------------------------------

    df = remove_boundary_rows(df)

    # --------------------------------------------------------
    # Final audit
    #
    # IMPORTANT:
    # Pass the ORIGINAL dataset end. Do not recompute it from
    # the filtered forecast-origin dataframe.
    # --------------------------------------------------------

    verify_final_dataset(
        df,
        original_dataset_end=original_dataset_end,
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print(f"Saved to: {OUTPUT_PATH}")

    print()
    print("=" * 70)
    print("MULTI-HORIZON TARGET CREATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
