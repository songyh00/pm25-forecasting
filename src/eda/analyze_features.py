"""Analyze feature relationships within the 2015–2022 training period."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eda.eda_train import (
    FEATURE_GROUPS,
    PM_UNIT,
    TRAIN_LABEL,
    WIND_DIRECTIONS,
    load_training_data,
)
from src.paths import PROCESSED_DATA_DIR, RESULTS_DIR


OUTPUT_DIR = RESULTS_DIR / "eda" / "features"
METHODS = ("pearson", "spearman")
COMPASS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
PRIORITY_PAIRS = (
    *combinations(("temp_mean", "temp_min", "temp_max"), 2),
    ("temp_mean", "dew_point_mean"),
    ("wind_speed_mean", "wind_speed_max"),
    ("sunshine_duration", "solar_radiation"),
    ("sunshine_duration", "cloud_cover"),
    ("PM25", "PM10"),
    ("PM25", "pm25_min"),
    ("PM25", "pm25_max"),
    ("PM25", "pm25_morning"),
    ("PM25", "pm25_evening"),
    ("pm25_std", "pm25_range"),
)
POLLUTANTS = ["PM10", "PM25"]
TOLERANCE = 1e-10


def encode_features(train):
    wind = train["wind_direction"]
    unknown = sorted(set(wind.dropna()).difference(WIND_DIRECTIONS))
    if unknown:
        raise ValueError(f"Unexpected wind direction codes: {unknown}")
    # A calm code has no direction. True north is code 360 and center angle 0°.
    center_angles = {direction: position * 22.5 for position, direction in enumerate(COMPASS)}
    degrees = wind.map(WIND_DIRECTIONS).map(center_angles)
    wind_angle = np.deg2rad(degrees)
    month_angle = 2 * np.pi * (train.index.month - 1) / 12
    features = train.drop(columns="wind_direction").assign(
        # Preserve mathematical ties for the rank correlations despite trig roundoff.
        wind_sin=np.sin(wind_angle).round(14),
        wind_cos=np.cos(wind_angle).round(14),
        month_sin=np.sin(month_angle).round(14),
        month_cos=np.cos(month_angle).round(14),
    )
    print(f"Candidates: {features.shape[1]} | Missing wind: {wind.isna().sum()} | Calm: {wind.eq(0).sum()}")
    return features


def target_correlations(features, target):
    aligned = features.join(target)
    complete = aligned.dropna()
    pairwise = pd.DataFrame({
        method: aligned.corr(method=method)[target.name].drop(target.name)
        for method in METHODS
    })
    pairwise["valid_pairs"] = features.loc[target.notna()].count()
    common = pd.DataFrame({
        method: complete.corr(method=method)[target.name].drop(target.name)
        for method in METHODS
    })
    common["valid_pairs"] = len(complete)
    common["eligible_calendar_pairs"] = len(target) - 1
    common["available_targets"] = target.count()
    common["lost_calendar_pairs"] = len(target) - 1 - len(complete)
    common["lost_available_targets"] = target.count() - len(complete)
    common["loss_pct_of_calendar_pairs"] = 100 * common["lost_calendar_pairs"] / (len(target) - 1)
    common["loss_pct_of_available_targets"] = 100 * common["lost_available_targets"] / target.count()
    for table in (pairwise, common):
        for method in METHODS:
            table[f"{method}_abs_rank"] = table[method].abs().rank(method="min", ascending=False).astype("Int64")
        table.index.name = "feature"
    return (pairwise.sort_values("pearson_abs_rank", kind="stable"),
            common.sort_values("pearson_abs_rank", kind="stable"))


def matched_pm25_correlations(features, target):
    matched = features[["PM25", "pm25_evening"]].join(target).dropna()
    result = pd.DataFrame({
        method: matched.corr(method=method)[target.name].drop(target.name)
        for method in METHODS
    })
    result["valid_pairs"] = len(matched)
    return result.rename_axis("feature")


def correlated_pairs(matrices, valid_pairs):
    rows = []
    for first, second in combinations(matrices["pearson"].columns, 2):
        pearson = matrices["pearson"].at[first, second]
        spearman = matrices["spearman"].at[first, second]
        magnitude = np.fmax(abs(pearson), abs(spearman))
        if magnitude >= 0.85:
            rows.append({
                "feature_1": first,
                "feature_2": second,
                "pearson": pearson,
                "spearman": spearman,
                "valid_pairs": valid_pairs.at[first, second],
                "max_abs_correlation": magnitude,
                "at_least_0_95": magnitude >= 0.95,
            })
    return pd.DataFrame(rows, columns=[
        "feature_1", "feature_2", "pearson", "spearman", "valid_pairs",
        "max_abs_correlation", "at_least_0_95",
    ]).sort_values("max_abs_correlation", ascending=False, kind="stable")


def derived_dependencies(features):
    rows = []
    for derived, left, right in (
        ("pm25_range", "pm25_max", "pm25_min"),
        ("pm25_diurnal_change", "pm25_evening", "pm25_morning"),
    ):
        comparable = features[[derived, left, right]].dropna()
        expected = comparable[left] - comparable[right]
        errors = (comparable[derived] - expected).abs()
        matches = np.isclose(comparable[derived], expected, rtol=TOLERANCE, atol=TOLERANCE)
        rows.append({
            "feature": derived,
            "formula": f"{left} - {right}",
            "comparable_days": len(comparable),
            "unavailable_days": len(features) - len(comparable),
            "max_absolute_error": errors.max(),
            "mismatch_count": int((~matches).sum()),
            "atol": TOLERANCE,
            "rtol": TOLERANCE,
        })
    return pd.DataFrame(rows).set_index("feature")


def log_transform_comparison(features, target):
    rows, samples = [], {}
    for feature in ("PM10", "precipitation"):
        observed = features[feature].dropna()
        if observed.lt(0).any():
            raise ValueError(f"log1p comparison expected nonnegative {feature}")
        paired = features[[feature]].join(target).dropna()
        raw = paired[feature]
        transformed = np.log1p(raw)
        samples[feature] = (raw, transformed)
        rows.append({
            "feature": feature,
            "valid_pairs": len(paired),
            "original_skewness": raw.skew(),
            "log1p_skewness": transformed.skew(),
            "original_excess_kurtosis": raw.kurt(),
            "log1p_excess_kurtosis": transformed.kurt(),
            **{
                name: values.corr(paired[target.name], method=method)
                for method in METHODS
                for name, values in ((f"original_{method}", raw), (f"log1p_{method}", transformed))
            },
        })
    return pd.DataFrame(rows).set_index("feature"), samples


def pm10_event_audit(train):
    event_date = train["PM10"].idxmax()
    window = train.loc[event_date - pd.Timedelta(days=3):event_date + pd.Timedelta(days=3), POLLUTANTS]
    hourly_samples = []
    for year in window.index.year.unique():
        source = PROCESSED_DATA_DIR / f"air_quality_{year}_hourly.csv"
        hourly = pd.read_csv(source, encoding="utf-8-sig", usecols=["측정일시", *POLLUTANTS],
                             dtype={"측정일시": str}).rename(columns={"측정일시": "source_timestamp"})
        days = window.index[window.index.year == year].strftime("%Y%m%d")
        selected = hourly.loc[hourly["source_timestamp"].str[:8].isin(days)].copy()
        selected["source_file"] = source.name
        hourly_samples.append(selected)

    hourly = pd.concat(hourly_samples, ignore_index=True)
    timestamps = hourly["source_timestamp"]
    if timestamps.duplicated().any() or not timestamps.str.fullmatch(r"\d{10}").all():
        raise ValueError("Duplicate or malformed hourly timestamps in the PM10 audit window")
    hourly["date"] = pd.to_datetime(timestamps.str[:8], format="%Y%m%d")
    hourly["source_hour"] = timestamps.str[8:].astype(int)
    if not hourly["source_hour"].between(1, 24).all():
        raise ValueError("Hourly PM10 audit found a source hour outside 1–24")
    hourly = hourly.sort_values(["date", "source_hour"])
    hourly[POLLUTANTS] = hourly[POLLUTANTS].apply(pd.to_numeric, errors="coerce")
    valid = hourly[POLLUTANTS].ge(0) & np.isfinite(hourly[POLLUTANTS])
    observations = hourly[POLLUTANTS].where(valid)
    grouped = observations.groupby(hourly["date"])
    valid_hours = grouped.count().reindex(window.index, fill_value=0)
    recalculated = grouped.mean().reindex(window.index).where(valid_hours.ge(18))

    daily = window.copy()
    daily["record_type"] = "daily"
    daily["source_file"] = [f"air_quality_{date.year}_hourly.csv" for date in daily.index]
    daily["source_hourly_rows"] = hourly.groupby("date").size().reindex(window.index, fill_value=0)
    event = hourly.loc[hourly["date"].eq(event_date)].copy()
    event["record_type"] = "hourly"
    for pollutant in POLLUTANTS:
        label = pollutant.lower()
        daily[f"{label}_valid_hours"] = valid_hours[pollutant]
        daily[f"{label}_recalculated_ug_m3"] = recalculated[pollutant]
        daily[f"{label}_consistent"] = np.isclose(
            window[pollutant], recalculated[pollutant],
            atol=TOLERANCE, rtol=TOLERANCE, equal_nan=True,
        )
        event[f"{label}_valid"] = valid.loc[event.index, pollutant]

    audit = pd.concat([daily.reset_index(), event], ignore_index=True)
    audit = audit.rename(columns={name: f"{name.lower()}_ug_m3" for name in POLLUTANTS})
    audit = audit[[
        "record_type", "date", "source_file", "source_timestamp", "source_hour", "pm10_ug_m3",
        "pm25_ug_m3", "pm10_valid", "pm25_valid", "source_hourly_rows", "pm10_valid_hours",
        "pm25_valid_hours", "pm10_recalculated_ug_m3", "pm25_recalculated_ug_m3",
        "pm10_consistent", "pm25_consistent",
    ]]
    for column in ("source_hour", "source_hourly_rows", "pm10_valid_hours", "pm25_valid_hours"):
        audit[column] = audit[column].astype("Int64")
    return audit, daily, event, event_date


def save_figure(fig, title, filename):
    fig.suptitle(f"{title}  |  {TRAIN_LABEL}", fontsize=15, fontweight="bold")
    try:
        fig.savefig(OUTPUT_DIR / filename, dpi=220)
    finally:
        plt.close(fig)


def plot_correlations(matrices, pairwise, common):
    for method, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
        color_map = plt.get_cmap("RdBu_r").with_extremes(bad="#e1e5e9")
        image = ax.imshow(matrix, cmap=color_map, vmin=-1, vmax=1, interpolation="nearest")
        positions = np.arange(len(matrix))
        ax.set_xticks(positions, labels=matrix.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(positions, labels=matrix.index, fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.82, label=f"{method.capitalize()} correlation")
        save_figure(fig, f"{method.capitalize()} feature correlations", f"{method}_correlation_heatmap.png")

        fig, axes = plt.subplots(1, 2, figsize=(14, 9), sharey=True, layout="constrained")
        ordered = pairwise[method].abs().sort_values(ascending=False, kind="stable").index
        for ax, title, table in zip(axes, ("Feature-specific dates", "Common dates"), (pairwise, common)):
            values = table.loc[ordered, method]
            colors = np.where(values.ge(0), "#b9533e", "#2f6c96")
            ax.barh(ordered, values, color=colors)
            ax.axvline(0, color="#444444", linewidth=0.8)
            ax.set(xlim=(-1, 1), xlabel=f"{method.capitalize()} correlation", title=title)
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
        axes[0].invert_yaxis()
        save_figure(fig, "Correlation with next-day PM2.5", f"target_{method}_correlations.png")


def plot_log_comparison(samples):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    units = {**FEATURE_GROUPS["air_quality"], **FEATURE_GROUPS["weather"]}
    for row, (feature, (original, transformed)) in enumerate(samples.items()):
        label, unit = units[feature]
        for ax, values, transform, axis_label in zip(
            axes[row], (original, transformed), ("Original", "log1p"), (unit, f"log1p({unit} value)"),
        ):
            ax.hist(values, bins=32, color="#267787", edgecolor="white", linewidth=0.35)
            ax.set(title=f"{label} · {transform}", xlabel=axis_label, ylabel="Paired days")
    save_figure(fig, "PM10 and precipitation before and after log1p", "log_transform_distributions.png")


def plot_pm10_event(daily, hourly, date):
    fig, (daily_ax, hourly_ax) = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for feature, label, color in (("PM10", "PM10", "#b9533e"), ("PM25", "PM2.5", "#2f6c96")):
        daily_ax.plot(daily.index, daily[feature], marker="o", color=color, label=label)
        hourly_ax.plot(hourly["source_hour"], hourly[feature].where(hourly[f"{feature.lower()}_valid"]),
                       marker="o", color=color, label=label)
    daily_ax.axvline(date, color="#666666", linestyle="--", linewidth=0.8)
    daily_ax.set_xticks(daily.index, labels=daily.index.strftime("%Y-%m-%d"))
    daily_ax.set(title="Daily means in the seven-day window", xlabel="Date")
    hourly_ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    hourly_ax.set(title=f"Hourly observations on {date:%Y-%m-%d}", xlabel="Source hour code (1–24)")
    for ax in (daily_ax, hourly_ax):
        ax.set_ylabel(f"Concentration ({PM_UNIT})")
        ax.legend(frameon=False)
    save_figure(fig, "Training-period PM10 maximum", "pm10_extreme_event_timeseries.png")


def main():
    plt.switch_backend("Agg")
    train = load_training_data()
    features = encode_features(train)
    target = train["PM25"].shift(-1).rename("target_pm25")
    matrices = {method: features.corr(method=method) for method in METHODS}
    present = features.notna().astype("int64")
    valid_pairs = present.T @ present
    pairwise, common = target_correlations(features, target)
    matched = matched_pm25_correlations(features, target)
    high = correlated_pairs(matrices, valid_pairs)
    derived = derived_dependencies(features)
    log_table, samples = log_transform_comparison(features, target)
    audit, daily, hourly, event_date = pm10_event_audit(train)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table, include_index in (
        ("pearson_correlation_matrix", matrices["pearson"], True),
        ("spearman_correlation_matrix", matrices["spearman"], True),
        ("correlation_valid_pairs", valid_pairs, True),
        ("next_day_target_correlations", pairwise, True),
        ("next_day_target_correlations_common", common, True),
        ("matched_pm25_correlations", matched, True),
        ("highly_correlated_features", high, False),
        ("derived_feature_dependencies", derived, True),
        ("log_transform_comparison", log_table, True),
        ("pm10_extreme_event_audit", audit, False),
    ):
        table.to_csv(
            OUTPUT_DIR / f"{name}.csv", encoding="utf-8-sig",
            index=include_index, index_label="feature" if include_index else None,
        )

    plot_correlations(matrices, pairwise, common)
    plot_log_comparison(samples)
    plot_pm10_event(daily, hourly, event_date)

    print("\nNext-day PM2.5 correlations (feature-specific dates)")
    print(pairwise.round(4).to_string())
    print("\nCommon dates")
    print(common[[
        "valid_pairs", "eligible_calendar_pairs", "available_targets", "lost_calendar_pairs",
        "lost_available_targets", "loss_pct_of_calendar_pairs", "loss_pct_of_available_targets",
    ]].iloc[0].round(4).to_string())
    print("\nDaily vs evening PM2.5 (same dates)")
    print(matched.round(4).to_string())
    print("\nPriority feature pairs (Pearson, Spearman, valid pairs)")
    for first, second in PRIORITY_PAIRS:
        pearson = matrices["pearson"].at[first, second]
        spearman = matrices["spearman"].at[first, second]
        print(f"{first} / {second}: {pearson:.4f}, {spearman:.4f}, {valid_pairs.at[first, second]}")
    print(f"High correlation pairs: {len(high)} at |r| ≥ 0.85, {high['at_least_0_95'].sum()} at |r| ≥ 0.95")
    print("\nDerived relationships")
    print(derived.to_string())
    print("\nLog1p comparison")
    print(log_table.round(4).to_string())
    print(f"\nPM10 maximum: {event_date:%Y-%m-%d}, {daily.at[event_date, 'PM10']:.3f} {PM_UNIT}")
    print(audit.loc[audit["record_type"].eq("daily")].dropna(axis=1, how="all").to_string(index=False))
    print(f"\nOutputs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
