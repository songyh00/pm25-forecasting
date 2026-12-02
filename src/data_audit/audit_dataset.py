import numpy as np
import pandas as pd

from src.paths import DATA_AUDIT_RESULTS_DIR, PROCESSED_DATA_DIR


def main():
    DATA_AUDIT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    POLLUTANTS = ["SO2", "CO", "O3", "NO2", "PM10", "PM25"]
    THRESHOLDS = [12, 18, 24]

    frames = []

    # 1. Load hourly data

    for year in range(2015, 2027):

        path = PROCESSED_DATA_DIR / f"air_quality_{year}_hourly.csv"

        df = pd.read_csv(
            path,
            dtype={
                "측정일시": str,
                "측정소코드": str
            }
        )

        frames.append(df)

        print(f"Loaded {year}: {len(df):,} rows")

    hourly = pd.concat(frames, ignore_index=True)

    hourly = hourly.sort_values(
        "측정일시"
    ).reset_index(drop=True)

    hourly["date"] = pd.to_datetime(
        hourly["측정일시"].str[:8],
        format="%Y%m%d"
    )

    hourly["hour"] = (
        hourly["측정일시"].str[8:10].astype(int)
    )

    hourly["year"] = hourly["date"].dt.year

    if len(hourly) != 100776:
        raise ValueError("Unexpected hourly row count")

    if hourly["측정일시"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    if not hourly["hour"].between(1, 24).all():
        raise ValueError("Invalid hour values")

    # 2. Station metadata

    print("\n=== Station Metadata ===")

    metadata_columns = [
        "측정소코드",
        "측정소명",
        "지역",
        "망",
        "주소"
    ]

    metadata = (
        hourly.groupby(
            metadata_columns,
            dropna=False
        )
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            rows=("date", "size")
        )
        .reset_index()
    )

    print(metadata.to_string(index=False))

    metadata.to_csv(
        DATA_AUDIT_RESULTS_DIR / "station_metadata.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 3. Numeric conversion and invalid values

    print("\n=== Invalid Hourly Values ===")

    invalid_records = []

    for col in POLLUTANTS:

        original = hourly[col].copy()

        values = pd.to_numeric(
            original,
            errors="coerce"
        )

        non_numeric = original.notna() & values.isna()
        negative = values.lt(0)
        infinite = np.isinf(values)

        invalid_records.append({
            "pollutant": col,
            "original_missing": original.isna().sum(),
            "non_numeric": non_numeric.sum(),
            "negative": negative.sum(),
            "infinite": infinite.sum()
        })

        hourly[col] = values.mask(
            negative | infinite
        )

    invalid_summary = pd.DataFrame(invalid_records)

    print(invalid_summary.to_string(index=False))

    invalid_summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "invalid_hourly_values.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 4. Recalculate daily means and coverage

    grouped = hourly.groupby("date")[POLLUTANTS]

    daily_mean = grouped.mean()
    daily_count = grouped.count()

    expected_dates = pd.date_range(
        "2015-01-01",
        "2026-06-30",
        freq="D"
    )

    if not daily_mean.index.equals(expected_dates):
        raise ValueError("Unexpected daily dates")

    # 5. Compare 12, 18 and 24-hour criteria

    summary_rows = []

    for threshold in THRESHOLDS:

        valid = daily_count.ge(threshold)

        summary_rows.append({
            "min_hours": threshold,
            "total_days": len(valid),
            **{
                f"{col}_valid": int(valid[col].sum())
                for col in POLLUTANTS
            },
            "complete_days": int(valid.all(axis=1).sum()),
            "PM25_missing": int((~valid["PM25"]).sum()),
            "PM25_valid_rate": (
                valid["PM25"].mean() * 100
            )
        })

    threshold_summary = pd.DataFrame(summary_rows)

    print("\n=== Overall Coverage Comparison ===")
    print(
        threshold_summary.round(3)
        .to_string(index=False)
    )

    threshold_summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "threshold_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 6. Yearly coverage comparison

    yearly_rows = []

    for year in range(2015, 2027):

        counts = daily_count.loc[
            daily_count.index.year == year
        ]

        for threshold in THRESHOLDS:

            valid = counts.ge(threshold)

            yearly_rows.append({
                "year": year,
                "min_hours": threshold,
                "total_days": len(valid),
                "PM25_valid": int(valid["PM25"].sum()),
                "complete_days": int(valid.all(axis=1).sum()),
                "PM25_valid_rate": (
                    valid["PM25"].mean() * 100
                )
            })

    yearly_summary = pd.DataFrame(yearly_rows)

    print("\n=== Yearly PM2.5 Coverage ===")

    pivot = yearly_summary.pivot(
        index="year",
        columns="min_hours",
        values="PM25_valid"
    )

    print(pivot.to_string())

    yearly_summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "yearly_threshold_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 7. Training period comparison

    train_counts = daily_count.loc[
        "2015-01-01":"2022-12-31"
    ]

    print("\n=== Training Period Coverage ===")

    for threshold in THRESHOLDS:

        valid = train_counts.ge(threshold)

        print(
            f"{threshold} hours: "
            f"PM25={valid['PM25'].sum():,}, "
            f"Complete={valid.all(axis=1).sum():,}"
        )

    # 8. Missing values by hour

    train_hourly = hourly.loc[
        hourly["year"].between(2015, 2022)
    ]

    hourly_missing = (
        train_hourly.groupby("hour")[POLLUTANTS]
        .agg(lambda x: x.isna().mean() * 100)
    )

    print("\n=== Training Missing Rates by Hour (%) ===")
    print(hourly_missing.round(3).to_string())

    hourly_missing.to_csv(
        DATA_AUDIT_RESULTS_DIR / "hourly_missing_rates_train.csv",
        encoding="utf-8-sig"
    )

    # 9. Validate existing daily dataset

    saved = pd.read_csv(
        PROCESSED_DATA_DIR / "air_quality_daily.csv",
        parse_dates=["date"]
    ).set_index("date")

    recalculated = daily_mean.where(
        daily_count.ge(18)
    )

    pd.testing.assert_index_equal(
        recalculated.index,
        saved.index,
        check_names=False
    )

    np.testing.assert_allclose(
        saved[POLLUTANTS].to_numpy(),
        recalculated[POLLUTANTS].to_numpy(),
        rtol=1e-8,
        atol=1e-10,
        equal_nan=True
    )

    print("\n=== Existing Dataset Validation ===")
    print("18-hour daily means: PASSED")

    # 10. Verify coverage file

    saved_coverage = pd.read_csv(
        PROCESSED_DATA_DIR / "air_quality_coverage.csv",
        parse_dates=["date"]
    ).set_index("date")

    pd.testing.assert_index_equal(
        saved_coverage.index,
        daily_count.index,
        check_names=False
    )

    np.testing.assert_array_equal(
        saved_coverage[POLLUTANTS].to_numpy(),
        daily_count[POLLUTANTS].to_numpy()
    )

    print("Daily coverage counts: PASSED")

    # 11. Save results

    print("\n=== Saved Audit Files ===")

    for path in sorted(DATA_AUDIT_RESULTS_DIR.glob("*.csv")):
        print(path.name)

    print("\nDataset audit completed successfully.")


if __name__ == "__main__":
    main()
