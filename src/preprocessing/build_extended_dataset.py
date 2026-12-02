import numpy as np
import pandas as pd

from src.paths import DATA_AUDIT_RESULTS_DIR, PROCESSED_DATA_DIR


def main():
    DATA_AUDIT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    frames = []

    for year in range(2015, 2027):
        df = pd.read_csv(
            PROCESSED_DATA_DIR / f"air_quality_{year}_hourly.csv",
            dtype={"측정일시": str}
        )

        frames.append(df[["측정일시", "PM25"]])

    hourly = pd.concat(frames, ignore_index=True)

    hourly["date"] = pd.to_datetime(
        hourly["측정일시"].str[:8],
        format="%Y%m%d"
    )

    hourly["hour"] = (
        hourly["측정일시"].str[8:10].astype(int)
    )

    if hourly["측정일시"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    if not hourly["hour"].between(1, 24).all():
        raise ValueError("Invalid hour")

    values = pd.to_numeric(
        hourly["PM25"],
        errors="coerce"
    )

    hourly["PM25"] = values.where(
        values.ge(0) & np.isfinite(values)
    )

    # Daily PM2.5 statistics

    features = hourly.groupby("date")["PM25"].agg(
        pm25_count="count",
        pm25_min="min",
        pm25_max="max",
        pm25_std=lambda x: x.std(ddof=0)
    )

    features["pm25_range"] = (
        features["pm25_max"] - features["pm25_min"]
    )

    daily_columns = [
        "pm25_min",
        "pm25_max",
        "pm25_std",
        "pm25_range"
    ]

    features.loc[
        features["pm25_count"] < 18,
        daily_columns
    ] = np.nan


    # Time-block averages

    def block_mean(start_hour, end_hour):

        block = hourly.loc[
            hourly["hour"].between(
                start_hour,
                end_hour
            )
        ]

        grouped = block.groupby("date")["PM25"]

        means = grouped.mean()
        counts = grouped.count()

        return means.where(counts.ge(5))


    features["pm25_morning"] = block_mean(7, 12)
    features["pm25_evening"] = block_mean(19, 24)

    features.loc[
        features["pm25_count"] < 18,
        ["pm25_morning", "pm25_evening"]
    ] = np.nan

    features["pm25_diurnal_change"] = (
        features["pm25_evening"]
        - features["pm25_morning"]
    )

    features = features.drop(columns="pm25_count")
    features = features.reset_index()

    # Load base dataset

    base = pd.read_csv(
        PROCESSED_DATA_DIR / "prepared_daily.csv",
        parse_dates=["date"]
    )

    expected_dates = pd.date_range(
        "2015-01-01",
        "2026-06-30",
        freq="D"
    )

    if not pd.DatetimeIndex(base["date"]).equals(
        expected_dates
    ):
        raise ValueError("Invalid base dates")

    if not pd.DatetimeIndex(features["date"]).equals(
        expected_dates
    ):
        raise ValueError("Invalid feature dates")

    extended = base.merge(
        features,
        on="date",
        how="left",
        validate="one_to_one"
    )

    if extended.shape != (4199, 27):
        raise ValueError(
            f"Unexpected shape: {extended.shape}"
        )

    pd.testing.assert_frame_equal(
        base,
        extended[base.columns]
    )

    new_columns = [
        col for col in features.columns
        if col != "date"
    ]

    # Feature quality summary

    summary = pd.DataFrame({
        "valid": extended[new_columns].notna().sum(),
        "missing": extended[new_columns].isna().sum(),
        "missing_rate (%)": (
            extended[new_columns].isna().mean() * 100
        ).round(3)
    })

    print("=== Extended Dataset ===")
    print("Base shape:", base.shape)
    print("Extended shape:", extended.shape)
    print("Duplicate dates:", extended["date"].duplicated().sum())

    print("\n=== New Feature Quality ===")
    print(summary.to_string())

    # Training-only next-day correlations

    train = extended.loc[
        extended["date"].between(
            "2015-01-01",
            "2022-12-31"
        )
    ].copy()

    train["target_pm25"] = train["PM25"].shift(-1)

    records = []

    for col in ["PM25"] + new_columns:

        pair = train[[col, "target_pm25"]].dropna()

        records.append({
            "feature": col,
            "valid_pairs": len(pair),
            "pearson": pair[col].corr(
                pair["target_pm25"],
                method="pearson"
            ),
            "spearman": pair[col].corr(
                pair["target_pm25"],
                method="spearman"
            )
        })

    correlations = pd.DataFrame(records)

    print("\n=== Next-day PM2.5 Correlations (Train) ===")
    print(correlations.round(4).to_string(index=False))

    # Save results

    extended.to_csv(
        PROCESSED_DATA_DIR / "extended_daily.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "extended_feature_quality.csv",
        encoding="utf-8-sig"
    )

    correlations.to_csv(
        DATA_AUDIT_RESULTS_DIR / "extended_feature_correlations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAll files saved successfully.")


if __name__ == "__main__":
    main()
