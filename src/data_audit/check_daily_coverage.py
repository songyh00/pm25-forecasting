import pandas as pd

from src.paths import PROCESSED_DATA_DIR


def main():
    path = PROCESSED_DATA_DIR / "air_quality_2015_hourly.csv"

    df = pd.read_csv(path, dtype={"측정일시": str})

    pollutants = ["SO2", "CO", "O3", "NO2", "PM10", "PM25"]

    df["date"] = pd.to_datetime(
        df["측정일시"].str[:8],
        format="%Y%m%d"
    )

    daily_counts = df.groupby("date")[pollutants].count()

    summary = pd.DataFrame({
        "total_days": len(daily_counts),
        "zero_hours": (daily_counts == 0).sum(),
        "below_12_hours": (daily_counts < 12).sum(),
        "below_18_hours": (daily_counts < 18).sum(),
        "below_24_hours": (daily_counts < 24).sum(),
        "complete_days": (daily_counts == 24).sum(),
        "minimum_hours": daily_counts.min()
    })

    print("=== Daily Coverage Summary ===")
    print(summary.to_string())

    print("\n=== PM2.5 Days Below 18 Valid Hours ===")
    print(daily_counts.loc[daily_counts["PM25"] < 18, "PM25"])

    print("\n=== Days With No Valid Observations ===")
    print(daily_counts.loc[(daily_counts == 0).any(axis=1)])

    print("\n=== Retained Days by Threshold ===")

    for threshold in [12, 18, 24]:
        valid_days = (daily_counts >= threshold).sum()

        print(f"\nMinimum {threshold} hours")
        print(valid_days)

        all_valid = (daily_counts >= threshold).all(axis=1).sum()

        print("All pollutants valid:", all_valid)


if __name__ == "__main__":
    main()
