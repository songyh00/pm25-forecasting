"""Descriptive EDA for the 2015–2022 PM2.5 training period."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.paths import PROCESSED_DATA_DIR, RESULTS_DIR


INPUT_PATH = PROCESSED_DATA_DIR / "extended_daily.csv"
OUTPUT_DIR = RESULTS_DIR / "eda" / "descriptive"
TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
TRAIN_LABEL = "Train 2015–2022"
PM_UNIT = "µg/m³"

FEATURE_GROUPS = {
    "air_quality": {
        "SO2": ("Sulfur dioxide", "ppm"),
        "CO": ("Carbon monoxide", "ppm"),
        "O3": ("Ozone", "ppm"),
        "NO2": ("Nitrogen dioxide", "ppm"),
        "PM10": ("Daily mean PM10", PM_UNIT),
        "PM25": ("Daily mean PM2.5", PM_UNIT),
    },
    "weather": {
        "temp_mean": ("Mean air temperature", "°C"),
        "temp_min": ("Minimum air temperature", "°C"),
        "temp_max": ("Maximum air temperature", "°C"),
        "wind_speed_mean": ("Mean wind speed", "m/s"),
        "wind_speed_max": ("Maximum wind speed", "m/s"),
        "wind_direction": ("Most frequent wind direction", "16-point code"),
        "humidity_mean": ("Mean relative humidity", "%"),
        "dew_point_mean": ("Mean dew point", "°C"),
        "pressure_mean": ("Mean sea-level pressure", "hPa"),
        "precipitation": ("Daily precipitation", "mm"),
        "sunshine_duration": ("Total sunshine duration", "h"),
        "solar_radiation": ("Total solar radiation", "MJ/m²"),
        "cloud_cover": ("Mean total cloud cover", "tenths"),
    },
    "intraday_pm25": {
        "pm25_min": ("Daily minimum PM2.5", PM_UNIT),
        "pm25_max": ("Daily maximum PM2.5", PM_UNIT),
        "pm25_std": ("Within-day PM2.5 standard deviation", PM_UNIT),
        "pm25_range": ("Within-day PM2.5 range", PM_UNIT),
        "pm25_morning": ("Morning mean PM2.5", PM_UNIT),
        "pm25_evening": ("Evening mean PM2.5", PM_UNIT),
        "pm25_diurnal_change": ("Evening minus morning PM2.5", PM_UNIT),
    },
}
GROUP_TITLES = {
    "air_quality": "Air quality",
    "weather": "Weather",
    "intraday_pm25": "Intraday PM2.5 features",
}
WIND_DIRECTIONS = {
    360: "N", 20: "NNE", 50: "NE", 70: "ENE", 90: "E", 110: "ESE",
    140: "SE", 160: "SSE", 180: "S", 200: "SSW", 230: "SW", 250: "WSW",
    270: "W", 290: "WNW", 320: "NW", 340: "NNW", 0: "Calm",
}
SEASONS = {
    "Spring": (3, 4, 5),
    "Summer": (6, 7, 8),
    "Autumn": (9, 10, 11),
    "Winter": (12, 1, 2),
}
MONTH_LABELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def load_training_data():
    full = pd.read_csv(INPUT_PATH, encoding="utf-8-sig", parse_dates=["date"])
    features = [feature for group in FEATURE_GROUPS.values() for feature in group]
    if full.shape != (4199, 27):
        raise ValueError(f"Expected input shape (4199, 27), got {full.shape}")
    if full.columns.tolist() != ["date", *features]:
        raise ValueError(f"Unexpected input columns or order: {full.columns.tolist()}")
    dates = full["date"]
    if not pd.api.types.is_datetime64_any_dtype(dates) or dates.isna().any():
        raise ValueError("The date column contains missing or unparseable dates")
    train = full.loc[dates.between(TRAIN_START, TRAIN_END)].set_index("date")

    # Check the full file's integrity before analyzing the training subset.
    if dates.duplicated().any():
        raise ValueError(f"Input contains {dates.duplicated().sum()} duplicate dates")
    if not dates.is_monotonic_increasing:
        raise ValueError("Input dates must be sorted in ascending order")
    if not pd.DatetimeIndex(dates).equals(pd.date_range("2015-01-01", "2026-06-30")):
        raise ValueError("Input dates must cover every day from 2015-01-01 through 2026-06-30")
    dtypes = full[features].dtypes
    nonnumeric = dtypes.loc[~dtypes.map(pd.api.types.is_any_real_numeric_dtype)]
    if not nonnumeric.empty:
        raise ValueError(f"Expected real numeric features, got {nonnumeric.to_dict()}")
    infinite = np.isinf(full[features]).sum()
    if infinite.any():
        raise ValueError(f"Infinite values in input: {infinite[infinite.ne(0)].to_dict()}")
    if len(train) != 2922 or not train.index.equals(pd.date_range(TRAIN_START, TRAIN_END)):
        raise ValueError(f"Unexpected training date range or day count: {len(train)} rows")
    pm25_count = train["PM25"].count()
    if pm25_count != 2875:
        raise ValueError(f"Expected 2875 valid training PM2.5 values, got {pm25_count}")

    print(f"Input: {full.shape[0]:,} rows × {full.shape[1]} columns")
    print(f"Dates: {dates.iloc[0].date()} to {dates.iloc[-1].date()}, sorted and continuous")
    print("Duplicate dates: 0 | Infinite numeric values: 0")
    print(f"Column dtypes: {', '.join(f'{name}={dtype}' for name, dtype in full.dtypes.items())}")
    print(f"Train: {TRAIN_START} to {TRAIN_END} | {len(train):,} days | {pm25_count:,} valid PM2.5 values")
    return train


def feature_statistics(train):
    stats = pd.DataFrame({
        "group": {feature: group for group, details in FEATURE_GROUPS.items() for feature in details},
        "unit": {feature: unit for details in FEATURE_GROUPS.values() for feature, (_, unit) in details.items()},
    })
    stats.index.name = "feature"
    stats["total_days"] = len(train)
    stats["valid_count"] = train.count()
    stats["missing_count"] = train.isna().sum()
    stats["missing_rate_pct"] = 100 * stats["missing_count"] / stats["total_days"]
    stats["mean"] = train.mean()
    stats["std"] = train.std(ddof=1)
    stats["min"] = train.min()
    for name, probability in {"q1": 0.25, "median": 0.5, "q3": 0.75, "p95": 0.95, "p99": 0.99}.items():
        stats[name] = train.quantile(probability)
    stats["max"] = train.max()
    stats["skewness"] = train.skew()
    stats["excess_kurtosis"] = train.kurt()
    # Quantiles and extrema on this row describe the stored codes.
    stats.loc["wind_direction", ["mean", "std", "skewness", "excess_kurtosis"]] = np.nan
    columns = [
        "group", "unit", "total_days", "valid_count", "missing_count", "missing_rate_pct",
        "mean", "std", "min", "q1", "median", "q3", "max", "p95", "p99",
        "skewness", "excess_kurtosis",
    ]
    return stats.loc[train.columns, columns].rename_axis("feature")


def wind_frequency(wind):
    counts = wind.value_counts()
    unknown = counts.index.difference(WIND_DIRECTIONS.keys())
    if len(unknown):
        raise ValueError(f"Unexpected wind direction codes: {unknown.tolist()}")
    frequency = pd.DataFrame({
        "direction_code": list(WIND_DIRECTIONS),
        "direction": list(WIND_DIRECTIONS.values()),
        "count": counts.reindex(list(WIND_DIRECTIONS), fill_value=0).to_numpy(),
    })
    frequency["valid_rate_pct"] = 100 * frequency["count"] / wind.count()
    return frequency


def iqr_summary(train, statistics):
    summary = statistics.drop(index="wind_direction")[["unit", "valid_count", "q1", "q3"]].copy()
    summary["iqr"] = summary["q3"] - summary["q1"]
    summary["zero_iqr"] = summary["iqr"].eq(0)
    summary["lower_bound"] = summary["q1"] - 1.5 * summary["iqr"]
    summary["upper_bound"] = summary["q3"] + 1.5 * summary["iqr"]
    values = train[summary.index.tolist()]
    summary["below_count"] = values.lt(summary["lower_bound"]).sum()
    summary["above_count"] = values.gt(summary["upper_bound"]).sum()
    summary["outlier_count"] = summary["below_count"] + summary["above_count"]
    for prefix in ("below", "above", "outlier"):
        summary[f"{prefix}_rate_pct"] = 100 * summary[f"{prefix}_count"] / summary["valid_count"]
    return summary.sort_values("outlier_rate_pct", ascending=False, kind="stable")


def pm25_statistics(groups):
    rows = []
    for period, values in groups.items():
        rows.append({
            "period": period,
            "total_days": len(values),
            "valid_days": values.count(),
            "missing_rate_pct": 100 * values.isna().mean(),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(ddof=1),
            "q1": values.quantile(0.25),
            "q3": values.quantile(0.75),
            "p90": values.quantile(0.90),
            "p95": values.quantile(0.95),
        })
    return pd.DataFrame(rows)


def save_figure(fig, title, filename):
    fig.suptitle(f"{title}  |  {TRAIN_LABEL}", fontsize=15, fontweight="bold")
    try:
        fig.savefig(OUTPUT_DIR / filename, dpi=220)
    finally:
        plt.close(fig)


def plot_missing(missing):
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    bars = ax.barh(missing.index, missing["missing_rate_pct"], color="#267787")
    ax.invert_yaxis()
    ax.set_xlabel("Missing days (% of all training days)")
    ax.margins(x=0.16)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=8)
    save_figure(fig, "Missing observations by feature", "feature_missing_rates.png")


def plot_wind_bars(ax, frequency):
    ax.bar(frequency["direction"], frequency["count"], color="#267787")
    ax.set_xlabel("Compass direction")
    ax.set_ylabel("Days")
    ax.tick_params(axis="x", labelrotation=55, labelsize=8)
    ax.margins(x=0.02)


def plot_feature_panels(train, frequency, outliers):
    for group, details in FEATURE_GROUPS.items():
        for kind in ("distributions", "boxplots"):
            is_boxplot = kind == "boxplots"
            features = [feature for feature in details if not (is_boxplot and feature == "wind_direction")]
            rows = math.ceil(len(features) / 3)
            fig, axes = plt.subplots(rows, 3, figsize=(16, 3 * rows), layout="constrained")
            for ax, feature in zip(axes.flat, features):
                title, unit = details[feature]
                values = train[feature].dropna()
                if is_boxplot:
                    # Keep the standard whiskers at 1.5 IQR even when IQR is zero.
                    ax.boxplot(values, whis=1.5, orientation="horizontal",
                               showfliers=True, flierprops={"markersize": 2.2})
                    ax.set_yticks([])
                    ax.set_xlabel(unit)
                    if outliers.at[feature, "zero_iqr"]:
                        title += " (IQR = 0)"
                elif feature == "wind_direction":
                    plot_wind_bars(ax, frequency)
                else:
                    ax.hist(values, bins=32, color="#267787", edgecolor="white", linewidth=0.35)
                    ax.set_xlabel(unit)
                    ax.set_ylabel("Days")
                ax.set_title(title, fontsize=11)
                ax.grid(axis="x" if is_boxplot else "y", alpha=0.18)
                ax.set_axisbelow(True)
            for ax in list(axes.flat)[len(features):]:
                ax.set_visible(False)
            group_title = GROUP_TITLES[group]
            save_figure(fig, f"{group_title} {kind}", f"{group}_{kind}.png")

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    plot_wind_bars(ax, frequency)
    save_figure(fig, "Most frequent daily wind direction", "wind_direction_frequency.png")


def trailing_pm25_mean(pm25):
    # The date index is continuous and daily, so this window covers 30 calendar days.
    return pm25.rolling(window=30, min_periods=30, center=False).mean()


def plot_pm25(pm25, monthly, monthly_groups, seasonal_groups):
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    ax.plot(pm25.index, pm25, linewidth=0.65, color="#659ca8", label="Daily mean")
    ax.plot(pm25.index, trailing_pm25_mean(pm25), linewidth=1.5, color="#ae5429",
            label="Trailing 30-day mean (30 valid days)")
    ax.set_xlim(pm25.index[0], pm25.index[-1])
    ax.set_xlabel("Date")
    ax.set_ylabel(f"PM2.5 ({PM_UNIT})")
    ax.legend(frameon=False)
    save_figure(fig, "Daily PM2.5 and trailing average", "pm25_time_series.png")

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    labels = [MONTH_LABELS[month - 1] for month in monthly["month"]]
    ax.plot(labels, monthly["mean"], marker="o", color="#267787", label="Mean")
    ax.plot(labels, monthly["median"], marker="s", color="#ae5429", label="Median")
    ax.set_xlabel("Calendar month")
    ax.set_ylabel(f"PM2.5 ({PM_UNIT})")
    ax.legend(frameon=False)
    save_figure(fig, "Monthly PM2.5 mean and median", "monthly_pm25_trends.png")

    for period, groups, tick_labels in (
        ("monthly", monthly_groups, labels),
        ("seasonal", seasonal_groups, list(seasonal_groups)),
    ):
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        ax.boxplot([values.dropna() for values in groups.values()], tick_labels=tick_labels,
                   whis=1.5, flierprops={"markersize": 2.5})
        ax.set_xlabel("Calendar month" if period == "monthly" else "Season")
        ax.set_ylabel(f"PM2.5 ({PM_UNIT})")
        save_figure(fig, f"{period.capitalize()} PM2.5 boxplot", f"{period}_pm25_boxplot.png")


def main():
    plt.switch_backend("Agg")
    train = load_training_data()
    statistics = feature_statistics(train)
    missing = statistics[["total_days", "valid_count", "missing_count", "missing_rate_pct"]]
    missing = missing.sort_values("missing_count", ascending=False, kind="stable")
    frequency = wind_frequency(train["wind_direction"])
    outliers = iqr_summary(train, statistics)

    pm25 = train["PM25"]
    month = pm25.index.month
    monthly_groups = {number: pm25.loc[month == number] for number in range(1, 13)}
    seasonal_groups = {season: pm25.loc[month.isin(months)] for season, months in SEASONS.items()}
    monthly = pm25_statistics(monthly_groups).rename(columns={"period": "month"})
    seasonal = pm25_statistics(seasonal_groups).rename(columns={"period": "season"})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, frame, include_index in (
        ("feature_statistics.csv", statistics, True),
        ("feature_missing_summary.csv", missing, True),
        ("wind_direction_frequency.csv", frequency, False),
        ("iqr_outlier_summary.csv", outliers, True),
        ("monthly_pm25_statistics.csv", monthly, False),
        ("seasonal_pm25_statistics.csv", seasonal, False),
    ):
        frame.to_csv(OUTPUT_DIR / filename, encoding="utf-8-sig", index=include_index, na_rep="N/A")

    plot_missing(missing)
    plot_feature_panels(train, frequency, outliers)
    plot_pm25(pm25, monthly, monthly_groups, seasonal_groups)

    print("\nFeatures with missing observations")
    print(missing.loc[missing["missing_count"].gt(0)].round(2).to_string())
    print("\nLargest absolute skewness values (signed)")
    skewness = statistics["skewness"].dropna()
    print(skewness.loc[skewness.abs().nlargest(5).index].round(3).to_string())
    print("\nHighest IQR candidate rates")
    print(outliers[["zero_iqr", "outlier_count", "outlier_rate_pct"]].head().round(2).to_string())
    print("\nFeatures with zero IQR:", ", ".join(outliers.index[outliers["zero_iqr"]]) or "None")
    print("\nMonthly PM2.5 statistics")
    print(monthly.round(2).to_string(index=False))
    print("\nSeasonal PM2.5 statistics")
    print(seasonal.round(2).to_string(index=False))
    print(f"\nOutputs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
