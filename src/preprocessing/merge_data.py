import pandas as pd

from src.paths import PROCESSED_DATA_DIR


def main():
    AIR_PATH = PROCESSED_DATA_DIR / "air_quality_daily.csv"
    WEATHER_PATH = PROCESSED_DATA_DIR / "weather_daily.csv"

    OUTPUT_PATH = PROCESSED_DATA_DIR / "merged_daily.csv"
    SUMMARY_PATH = PROCESSED_DATA_DIR / "merged_quality_summary.csv"

    air = pd.read_csv(
        AIR_PATH,
        parse_dates=["date"]
    )

    weather = pd.read_csv(
        WEATHER_PATH,
        parse_dates=["date"]
    )

    expected_dates = pd.date_range(
        "2015-01-01",
        "2026-06-30",
        freq="D"
    )

    for name, df in [
        ("Air quality", air),
        ("Weather", weather)
    ]:
        if df["date"].duplicated().any():
            raise ValueError(f"{name}: duplicate dates")

        if not pd.DatetimeIndex(
            df["date"]
        ).equals(expected_dates):
            raise ValueError(f"{name}: invalid dates")

    print("Air quality shape:", air.shape)
    print("Weather shape:", weather.shape)

    merged = pd.merge(
        air,
        weather,
        on="date",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    print("\n=== Merge Validation ===")
    print(merged["_merge"].value_counts())

    if not merged["_merge"].eq("both").all():
        raise ValueError("Unmatched dates detected")

    merged = merged.drop(columns="_merge")

    merged = merged.sort_values(
        "date"
    ).reset_index(drop=True)

    if not pd.DatetimeIndex(
        merged["date"]
    ).equals(expected_dates):
        raise ValueError("Merged dataset has invalid dates")

    if merged.shape != (4199, 20):
        raise ValueError(
            f"Unexpected dataset shape: {merged.shape}"
        )

    summary = pd.DataFrame({
        "dtype": merged.dtypes.astype(str),
        "valid": merged.notna().sum(),
        "missing": merged.isna().sum(),
        "missing_rate (%)": (
            merged.isna().mean() * 100
        ).round(2)
    })

    print("\n=== Merged Dataset ===")
    print("Shape:", merged.shape)
    print("Start:", merged["date"].min())
    print("End:", merged["date"].max())
    print("Duplicate dates:", merged["date"].duplicated().sum())

    print("\n=== First 5 Days ===")
    print(merged.head().to_string(index=False))

    print("\n=== Columns ===")
    print(merged.columns.tolist())

    print("\n=== Data Quality Summary ===")
    print(summary.to_string())

    print("\n=== Target Availability ===")
    print("Valid PM2.5:", merged["PM25"].notna().sum())
    print("Missing PM2.5:", merged["PM25"].isna().sum())

    merged.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        SUMMARY_PATH,
        encoding="utf-8-sig"
    )

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
