import pandas as pd
import argparse

from src.paths import PROCESSED_DATA_DIR


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--min-hours", type=int, default=18)
    parser.add_argument("--end-date", type=str, default=None)

    args = parser.parse_args()

    YEAR = args.year
    MIN_VALID_HOURS = args.min_hours

    if not 1 <= MIN_VALID_HOURS <= 24:
        parser.error("--min-hours must be between 1 and 24")

    INPUT_PATH = (
        PROCESSED_DATA_DIR / f"air_quality_{YEAR}_hourly.csv"
    )

    OUTPUT_PATH = (
        PROCESSED_DATA_DIR / f"air_quality_{YEAR}_daily.csv"
    )

    COVERAGE_PATH = (
        PROCESSED_DATA_DIR / f"air_quality_{YEAR}_coverage.csv"
    )

    POLLUTANTS = ["SO2", "CO", "O3", "NO2", "PM10", "PM25"]

    df = pd.read_csv(
        INPUT_PATH,
        dtype={"측정일시": str}
    )

    if df["측정일시"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    df["date"] = pd.to_datetime(
        df["측정일시"].str[:8],
        format="%Y%m%d"
    )

    df[POLLUTANTS] = df[POLLUTANTS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df[POLLUTANTS] = df[POLLUTANTS].mask(
        df[POLLUTANTS] < 0
    )

    all_dates = pd.date_range(
        start=f"{YEAR}-01-01",
        end=args.end_date or f"{YEAR}-12-31",
        freq="D",
        name="date"
    )

    grouped = df.groupby("date")[POLLUTANTS]

    daily_means = grouped.mean().reindex(all_dates)

    daily_counts = grouped.count().reindex(
        all_dates,
        fill_value=0
    )

    daily_means = daily_means.where(
        daily_counts >= MIN_VALID_HOURS
    )

    daily_means.to_csv(
        OUTPUT_PATH,
        encoding="utf-8-sig"
    )

    daily_counts.to_csv(
        COVERAGE_PATH,
        encoding="utf-8-sig"
    )

    print("=== Daily Dataset ===")
    print("Shape:", daily_means.shape)
    print("Start:", daily_means.index.min())
    print("End:", daily_means.index.max())

    print("\n=== First 5 Days ===")
    print(daily_means.head())

    print("\n=== Valid Days ===")
    print(daily_means.notna().sum())

    print("\n=== Missing Days ===")
    print(daily_means.isna().sum())

    print("\n=== Missing Rates (%) ===")
    print((daily_means.isna().mean() * 100).round(2))

    print("\n=== Complete Days ===")
    print(daily_means.dropna().shape[0])

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", COVERAGE_PATH)


if __name__ == "__main__":
    main()
