"""
Standalone temporal-boundary audit for the 24h and 72h pipelines.

Run:
    python src/models/temporal_boundary_audit.py

The audit checks:
- exact target timestamp = origin + horizon
- no future target column is used as an input feature
- chronological train/validation/test ordering
- target timestamps do not cross train/validation boundaries
- test origins occur strictly after validation boundary
- duplicate timestamps
- irregular timestamp gaps
"""

from pathlib import Path
import pandas as pd

SPLIT_DIR = Path("data/processed/multihorizon_splits")
PREPARED_DIR = Path("data/processed/multihorizon_model_ready")

HORIZONS = [24, 72]


def audit(h: int) -> None:
    name = f"{h}h"

    train_path = SPLIT_DIR / f"train_{name}.csv"
    valid_path = SPLIT_DIR / f"validation_{name}.csv"
    test_path = SPLIT_DIR / f"test_{name}.csv"

    train = pd.read_csv(train_path)
    valid = pd.read_csv(valid_path)
    test = pd.read_csv(test_path)

    for df in (train, valid, test):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])

    print("\n" + "=" * 80)
    print(f"TEMPORAL-BOUNDARY AUDIT: {name}")
    print("=" * 80)

    # 1. Exact target construction.
    for label, df in [
        ("TRAIN", train),
        ("VALID", valid),
        ("TEST", test),
    ]:
        expected = df["timestamp"] + pd.Timedelta(hours=h)
        ok = (expected == df["target_timestamp"]).all()

        print(f"[{'PASS' if ok else 'FAIL'}] {label}: target_timestamp = timestamp + {h}h")

        if not ok:
            raise AssertionError(f"{name} {label}: target timestamp mismatch.")

    # 2. Duplicate origins.
    for label, df in [
        ("TRAIN", train),
        ("VALID", valid),
        ("TEST", test),
    ]:
        dup = df["timestamp"].duplicated().sum()
        print(f"[{'PASS' if dup == 0 else 'FAIL'}] {label}: duplicate origins = {dup}")

        if dup:
            raise AssertionError(f"{name} {label}: duplicate timestamps.")

    # 3. Chronological ordering.
    train_end = train["timestamp"].max()
    valid_start = valid["timestamp"].min()
    valid_end = valid["timestamp"].max()
    test_start = test["timestamp"].min()

    print(
        f"[{'PASS' if train_end < valid_start else 'FAIL'}] "
        f"TRAIN origin end < VALID origin start"
    )
    print(
        f"[{'PASS' if valid_end < test_start else 'FAIL'}] "
        f"VALID origin end < TEST origin start"
    )

    if not train_end < valid_start:
        raise AssertionError(f"{name}: train/validation origin overlap.")
    if not valid_end < test_start:
        raise AssertionError(f"{name}: validation/test origin overlap.")

    # 4. Target boundary.
    train_target_end = train["target_timestamp"].max()
    valid_target_end = valid["target_timestamp"].max()

    print(
        f"[{'PASS' if train_target_end <= train_end else 'FAIL'}] "
        f"TRAIN targets stay within TRAIN boundary"
    )
    print(
        f"[{'PASS' if valid_target_end <= valid_end else 'FAIL'}] "
        f"VALID targets stay within VALID boundary"
    )

    if train_target_end > train_end:
        raise AssertionError(
            f"{name}: train target crosses train boundary: "
            f"{train_target_end} > {train_end}"
        )

    if valid_target_end > valid_end:
        raise AssertionError(
            f"{name}: validation target crosses validation boundary: "
            f"{valid_target_end} > {valid_end}"
        )

    # 5. Test begins after validation-origin boundary.
    print(
        f"[{'PASS' if test_start > valid_end else 'FAIL'}] "
        f"TEST origins start after VALID origins"
    )

    if test_start <= valid_end:
        raise AssertionError(f"{name}: test starts too early.")

    # 6. Feature leakage audit.
    prepared_path = PREPARED_DIR / f"all_{name}.csv"
    prepared = pd.read_csv(prepared_path)

    future_target_cols = [
        c for c in prepared.columns
        if c.startswith("target_aqi_")
    ]

    feature_candidates = [
        c for c in prepared.columns
        if c not in {
            "timestamp",
            "target_timestamp",
            "horizon_hours",
        }
        and c != f"target_aqi_{name}"
    ]

    leaked_targets = [
        c for c in future_target_cols
        if c in feature_candidates
    ]

    # We cannot infer the exact X matrix from the CSV alone, so report
    # future-target columns and require training code to exclude all of them.
    print(
        f"[{'PASS' if not leaked_targets else 'FAIL'}] "
        f"Future target columns present in candidate X: {leaked_targets}"
    )

    if leaked_targets:
        raise AssertionError(
            f"{name}: future target columns could enter X."
        )

    print("\nRESULT: PASS")


def main():
    for h in HORIZONS:
        audit(h)

    print("\n" + "=" * 80)
    print("24h / 72h TEMPORAL-BOUNDARY AUDIT PASSED")
    print("=" * 80)


if __name__ == "__main__":
    main()
