import pandas as pd

from src.paths import PROCESSED_DATA_DIR, WEATHER_RAW_DIR


def main():
    df = pd.read_csv(
        PROCESSED_DATA_DIR / "merged_daily.csv",
        parse_dates=["date"]
    )

    raw = pd.concat(
        [
            pd.read_csv(
                WEATHER_RAW_DIR / filename,
                encoding="cp949"
            )
            for filename in [
                "weather_2015_2024.csv",
                "weather_2025_2026.csv"
            ]
        ],
        ignore_index=True
    )

    raw["date"] = pd.to_datetime(raw["일시"])

    raw = raw.set_index("date").sort_index()

    if not pd.DatetimeIndex(df["date"]).equals(raw.index):
        raise ValueError("Weather date mismatch")

    related_columns = [
        "강수 계속시간(hr)",
        "10분 최다 강수량(mm)",
        "1시간 최다강수량(mm)"
    ]

    numeric_evidence = (
        raw[related_columns].gt(0).any(axis=1)
    )

    article_evidence = raw["기사"].fillna("").str.contains(
        r"\{[^{}]*(?:비|눈|우박|얼음싸라기)[^{}]*\}",
        regex=True
    )

    rain_evidence = (
        numeric_evidence | article_evidence
    ).to_numpy()

    missing = df["precipitation"].isna()

    fill_mask = missing & ~rain_evidence
    keep_mask = missing & rain_evidence

    df.loc[fill_mask, "precipitation"] = 0.0

    audit = pd.DataFrame({
        "date": df["date"],
        "numeric_evidence": numeric_evidence.to_numpy(),
        "article_evidence": article_evidence.to_numpy(),
        "article": raw["기사"].to_numpy(),
        "filled_zero": fill_mask,
        "retained_missing": keep_mask
    })

    audit = audit.loc[missing]

    print("=== Precipitation Processing ===")
    print("Original missing:", missing.sum())
    print("Filled with zero:", fill_mask.sum())
    print("Retained missing:", keep_mask.sum())

    print("\n=== Retained Missing Records ===")
    print(audit.loc[audit["retained_missing"]].to_string(index=False))

    print("\n=== Dataset Summary ===")
    print("Shape:", df.shape)
    print("Start:", df["date"].min())
    print("End:", df["date"].max())
    print("Duplicate dates:", df["date"].duplicated().sum())
    print("Valid PM2.5:", df["PM25"].notna().sum())

    summary = pd.DataFrame({
        "valid": df.notna().sum(),
        "missing": df.isna().sum(),
        "missing_rate (%)": (
            df.isna().mean() * 100
        ).round(2)
    })

    print("\n=== Missing Values ===")
    print(summary.to_string())

    df.to_csv(
        PROCESSED_DATA_DIR / "prepared_daily.csv",
        index=False,
        encoding="utf-8-sig"
    )

    audit.to_csv(
        PROCESSED_DATA_DIR / "precipitation_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        PROCESSED_DATA_DIR / "prepared_quality_summary.csv",
        encoding="utf-8-sig"
    )

    print("\nAll files saved successfully.")


if __name__ == "__main__":
    main()
