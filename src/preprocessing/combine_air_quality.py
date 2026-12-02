import pandas as pd

from src.paths import PROCESSED_DATA_DIR


def main():
    POLLUTANTS = ["SO2", "CO", "O3", "NO2", "PM10", "PM25"]

    daily_frames = []
    coverage_frames = []
    summary_rows = []

    for year in range(2015, 2027):

        hourly = pd.read_csv(
            PROCESSED_DATA_DIR / f"air_quality_{year}_hourly.csv",
            dtype={"측정일시": str, "측정소코드": str}
        )

        daily = pd.read_csv(
            PROCESSED_DATA_DIR / f"air_quality_{year}_daily.csv",
            parse_dates=["date"]
        )

        coverage = pd.read_csv(
            PROCESSED_DATA_DIR / f"air_quality_{year}_coverage.csv",
            parse_dates=["date"]
        )

        end_date = (
            "2026-06-30"
            if year == 2026
            else f"{year}-12-31"
        )

        expected_dates = pd.date_range(
            f"{year}-01-01",
            end_date,
            freq="D"
        )

        expected_timestamps = {
            f"{date:%Y%m%d}{hour:02d}"
            for date in expected_dates
            for hour in range(1, 25)
        }

        actual_timestamps = set(hourly["측정일시"])

        if hourly["측정일시"].duplicated().any():
            raise ValueError(f"{year}: duplicate timestamps")

        if actual_timestamps != expected_timestamps:
            raise ValueError(f"{year}: unexpected timestamps")

        if not hourly["측정소코드"].isin(
            ["111121", "111121.0"]
        ).all():
            raise ValueError(f"{year}: unexpected station")

        if not pd.DatetimeIndex(daily["date"]).equals(
            expected_dates
        ):
            raise ValueError(f"{year}: invalid daily dates")

        if not pd.DatetimeIndex(coverage["date"]).equals(
            expected_dates
        ):
            raise ValueError(f"{year}: invalid coverage dates")

        if not coverage[POLLUTANTS].isin(range(25)).all().all():
            raise ValueError(f"{year}: invalid coverage counts")

        if not daily[POLLUTANTS].notna().equals(
            coverage[POLLUTANTS] >= 18
        ):
            raise ValueError(f"{year}: coverage mismatch")

        summary_rows.append({
            "year": year,
            "hourly_rows": len(hourly),
            "days": len(daily),
            "complete_days": daily[POLLUTANTS].dropna().shape[0],
            **{
                f"{p}_missing": daily[p].isna().sum()
                for p in POLLUTANTS
            }
        })

        daily_frames.append(daily)
        coverage_frames.append(coverage)

        print(f"{year}: validation passed")

    air = pd.concat(
        daily_frames,
        ignore_index=True
    ).sort_values("date").reset_index(drop=True)

    coverage = pd.concat(
        coverage_frames,
        ignore_index=True
    ).sort_values("date").reset_index(drop=True)

    summary = pd.DataFrame(summary_rows)

    expected_dates = pd.date_range(
        "2015-01-01",
        "2026-06-30",
        freq="D"
    )

    if not pd.DatetimeIndex(air["date"]).equals(expected_dates):
        raise ValueError("Combined dataset has invalid dates")

    print("\n=== Yearly Quality Summary ===")
    print(summary.to_string(index=False))

    print("\n=== Combined Dataset ===")
    print("Shape:", air.shape)
    print("Start:", air["date"].min())
    print("End:", air["date"].max())
    print("Duplicate dates:", air["date"].duplicated().sum())
    print("Total hourly rows:", summary["hourly_rows"].sum())

    print("\n=== Missing Values ===")

    missing_summary = pd.DataFrame({
        "missing": air[POLLUTANTS].isna().sum(),
        "missing_rate (%)": (
            air[POLLUTANTS].isna().mean() * 100
        ).round(2)
    })

    print(missing_summary.to_string())

    print("\n=== PM2.5 Missing Periods ===")

    missing = air["PM25"].isna()
    groups = missing.ne(missing.shift()).cumsum()

    missing_periods = (
        air.loc[missing]
        .groupby(groups[missing])
        .agg(
            start=("date", "min"),
            end=("date", "max"),
            days=("date", "size")
        )
        .sort_values("days", ascending=False)
    )

    print(missing_periods.head(20).to_string(index=False))

    air.to_csv(
        PROCESSED_DATA_DIR / "air_quality_daily.csv",
        index=False,
        encoding="utf-8-sig"
    )

    coverage.to_csv(
        PROCESSED_DATA_DIR / "air_quality_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        PROCESSED_DATA_DIR / "air_quality_quality_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    missing_periods.to_csv(
        PROCESSED_DATA_DIR / "air_quality_missing_periods.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAll files saved successfully.")


if __name__ == "__main__":
    main()
