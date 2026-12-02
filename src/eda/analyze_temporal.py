"""Analyze training-period calendar lags and lookback sample coverage."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

from src.eda.analyze_features import METHODS, encode_features
from src.eda.eda_train import FEATURE_GROUPS, TRAIN_LABEL, load_training_data
from src.paths import RESULTS_DIR


OUTPUT_DIR = RESULTS_DIR / "eda" / "temporal"
MAX_PM25_LAG = 30
INPUT_LAGS = range(14)
LOOKBACKS = (1, 3, 7, 14)
FILL_LIMITS = (0, 1, 2)
SET_LABELS = {
    "F1": "Base observations",
    "F2": "Base + evening PM2.5",
    "F3": "Base + evening PM2.5 + month",
    "F4": "F3 with fewer temperature variables",
    "F5": "Expanded observations, redundant differences excluded",
}


def correlations(sample, first, second):
    """Correlate two columns of an already aligned, complete sample."""
    values = sample[[first, second]]
    coefficients = dict.fromkeys(METHODS, np.nan)
    if len(values) >= 2 and values.nunique().ge(2).all():
        coefficients = {method: values[first].corr(values[second], method=method) for method in METHODS}
    return {"valid_pairs": len(values), **coefficients}


def partial_correlation(window, lag):
    """Correlate endpoint residuals after controlling for all intermediate lags."""
    size = len(window)
    if size < lag + 2:
        return np.nan, "insufficient_sample"
    endpoints = window[[0, lag]].to_numpy()
    if lag == 1:
        residuals = endpoints - endpoints.mean(axis=0)
        scale = max(endpoints.shape)
    else:
        controls = window.loc[:, 1:lag - 1].to_numpy()
        design = np.column_stack((np.ones(size), controls))
        try:
            coefficients, _, rank, singular = np.linalg.lstsq(design, endpoints, rcond=None)
        except np.linalg.LinAlgError:
            return np.nan, "solver_failed"
        if rank != design.shape[1]:
            return np.nan, "rank_deficient"
        if singular[0] / singular[-1] > 1e10:
            return np.nan, "ill_conditioned"
        residuals = endpoints - design @ coefficients
        scale = max(design.shape)
    tolerance = np.finfo(float).eps * scale * np.linalg.norm(endpoints, axis=0)
    if (np.linalg.norm(residuals, axis=0) <= tolerance).any():
        return np.nan, "degenerate_residuals"
    status = "small_sample" if size < 10 * (lag + 1) else "ok"
    return np.corrcoef(residuals.T)[0, 1], status


def longest_observed_run(series):
    present = series.notna()
    run_ids = present.ne(present.shift(fill_value=False)).cumsum()
    runs = series.loc[present].groupby(run_ids.loc[present], sort=False)
    # When lengths tie, keep the earliest run.
    return max((values for _, values in runs), key=len, default=series.iloc[:0])


def pm25_temporal_statistics(series):
    lags = range(1, MAX_PM25_LAG + 1)
    shifted = pd.DataFrame({lag: series.shift(lag) for lag in range(MAX_PM25_LAG + 1)})
    lag_rows, partial_rows = [], []
    for lag in lags:
        sample = shifted[[0, lag]].dropna()
        lag_rows.append({"lag_days": lag, **correlations(sample, 0, lag)})
        complete = shifted.loc[:, :lag].dropna()
        value, status = partial_correlation(complete, lag)
        partial_rows.append({
            "lag_days": lag, "partial_correlation": value, "valid_windows": len(complete),
            "status": status, "method": "complete_window_regression",
        })
    lag_table = pd.DataFrame(lag_rows)
    partial_table = pd.DataFrame(partial_rows)
    run = longest_observed_run(series)
    # The standard PACF needs a continuous run more than twice the requested lag.
    if len(run) >= 2 * (MAX_PM25_LAG + 1) and run.nunique() > 1:
        lag_table["standard_acf"] = acf(run, nlags=MAX_PM25_LAG, adjusted=False, fft=False)[1:]
        partial_table["standard_pacf"] = pacf(run, nlags=MAX_PM25_LAG, method="ywm")[1:]
    else:
        lag_table["standard_acf"] = np.nan
        partial_table["standard_pacf"] = np.nan
    lag_table["standard_method"] = "statsmodels_acf_unadjusted"
    partial_table["standard_method"] = "statsmodels_pacf_yule_walker_unadjusted"
    for table in (lag_table, partial_table):
        table["standard_run_start"] = run.index.min()
        table["standard_run_end"] = run.index.max()
        table["standard_run_days"] = len(run)
    return lag_table, partial_table


def feature_lag_statistics(features, target):
    transforms = features[["PM10", "precipitation"]]
    if transforms.lt(0).any().any():
        raise ValueError("Expected nonnegative PM10 and precipitation for log1p")
    candidates = features.join(np.log1p(transforms).add_suffix("_log1p"))
    rows, common_rows = [], []
    for feature, series in candidates.items():
        shifted = pd.DataFrame({lag: series.shift(lag) for lag in INPUT_LAGS})
        aligned = shifted.join(target)
        common = aligned.dropna()
        for lag in INPUT_LAGS:
            label = {"feature": feature, "input_lag_days": lag}
            pair = aligned[[lag, target.name]].dropna()
            rows.append({**label, **correlations(pair, lag, target.name)})
            common_rows.append({**label, **correlations(common, lag, target.name)})
    return pd.DataFrame(rows), pd.DataFrame(common_rows)


def feature_sets(features):
    base = [
        name for group in ("air_quality", "weather") for name in FEATURE_GROUPS[group]
        if name != "wind_direction"
    ] + ["wind_sin", "wind_cos"]
    evening = base + ["pm25_evening"]
    seasonal = evening + ["month_sin", "month_cos"]
    return {
        "F1": base,
        "F2": evening,
        "F3": seasonal,
        "F4": [name for name in seasonal if name not in {"temp_min", "temp_max", "dew_point_mean"}],
        "F5": [name for name in features if name not in {"pm25_range", "pm25_diurnal_change"}],
    }


def lookback_coverage(features, target, observed_pm25):
    rows = []
    for name, columns in feature_sets(features).items():
        original = features[columns]
        fill_columns = [column for column in columns if column != "precipitation"]
        for limit in FILL_LIMITS:
            prepared = original.copy()
            if limit:
                prepared[fill_columns] = original[fill_columns].ffill(limit=limit)
            # Unique input cells, excluding the final date without an in-train next day.
            filled_cells = (original.isna() & prepared.notna()).iloc[:-1].sum().sum()
            complete_day = prepared.notna().all(axis=1)
            for lookback in LOOKBACKS:
                eligible = slice(lookback - 1, -1)
                observed_target = target.iloc[eligible].notna()
                complete_window = complete_day.rolling(lookback).sum().eq(lookback).iloc[eligible]
                without_persistence = observed_target & complete_window
                final = without_persistence & observed_pm25.iloc[eligible].notna()
                rows.append({
                    "feature_set": name,
                    "feature_set_description": SET_LABELS[name],
                    "features": "|".join(columns),
                    "feature_count": len(columns),
                    "lookback_days": lookback,
                    "forward_fill_limit_days": limit,
                    "calendar_candidates": len(observed_target),
                    "observed_targets": observed_target.sum(),
                    "complete_input_windows": complete_window.sum(),
                    "samples_without_persistence": without_persistence.sum(),
                    "final_samples": final.sum(),
                    "retention_pct": 100 * final.mean(),
                    "filled_input_cells": filled_cells,
                    "excluded_by_persistence": without_persistence.sum() - final.sum(),
                })
    return pd.DataFrame(rows).sort_values(
        ["feature_set", "lookback_days", "forward_fill_limit_days"]
    ).reset_index(drop=True)


def save_figure(figure, title, filename):
    figure.suptitle(f"{title}  |  {TRAIN_LABEL}", fontsize=15, fontweight="bold")
    try:
        figure.savefig(OUTPUT_DIR / filename, dpi=220)
    finally:
        plt.close(figure)


def plot_pm25_lags(lag_table, partial_table):
    for table, series, title, filename in (
        (lag_table, (("pearson", "Calendar-lag Pearson"), ("spearman", "Calendar-lag Spearman"),
                     ("standard_acf", "Standard ACF")), "PM2.5 autocorrelation", "pm25_autocorrelation.png"),
        (partial_table, (("partial_correlation", "Complete-window partial correlation"),
                         ("standard_pacf", "Standard PACF (Yule–Walker)")),
         "PM2.5 partial autocorrelation", "pm25_partial_autocorrelation.png"),
    ):
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        for column, label in series:
            values = table[column]
            if column.startswith("standard_"):
                if values.isna().all():
                    continue
                first = table.iloc[0]
                label += (f" ({first['standard_run_start']:%Y-%m-%d} to "
                          f"{first['standard_run_end']:%Y-%m-%d}, {first['standard_run_days']} days)")
                ax.plot(table["lag_days"], values, color="#6e678c", linestyle="--", label=label)
            else:
                ax.plot(table["lag_days"], values, marker="o", markersize=3, label=label)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set(xlabel="Calendar lag (days)", ylabel="Correlation", xticks=[1, 5, 10, 15, 20, 25, 30])
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        save_figure(fig, title, filename)


def plot_feature_lags(pairwise, common):
    feature_order = pairwise["feature"].drop_duplicates()
    for method in METHODS:
        fig, axes = plt.subplots(1, 2, figsize=(14, 10), sharey=True, layout="constrained")
        for ax, table, title in zip(axes, (pairwise, common), ("Pairwise dates", "Common dates per feature")):
            matrix = table.pivot(index="feature", columns="input_lag_days", values=method).loc[feature_order]
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto", interpolation="nearest")
            ax.set_xticks(list(INPUT_LAGS))
            ax.set_yticks(range(len(matrix)), labels=matrix.index, fontsize=8)
            ax.set(title=title, xlabel="Input lag (days before input end)")
        fig.colorbar(image, ax=axes, shrink=0.75, label=f"{method.capitalize()} correlation")
        save_figure(fig, f"Input lags vs. next-day PM2.5 ({method.capitalize()})",
                    f"feature_lag_{method}_heatmap.png")

    groups = (
        ("PM2.5 observations", ("PM25", "pm25_evening", "pm25_min")),
        ("PM10", ("PM10", "PM10_log1p")),
        ("Precipitation", ("precipitation", "precipitation_log1p")),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey="row", layout="constrained")
    for row, method in enumerate(METHODS):
        for ax, (label, names) in zip(axes[row], groups):
            for name in names:
                subset = common.loc[common["feature"].eq(name)]
                ax.plot(subset["input_lag_days"], subset[method], marker="o", markersize=3, label=name)
            ax.axhline(0, color="#555555", linewidth=0.8)
            ax.set(ylim=(-0.40, 0.85), xticks=[0, 3, 6, 9, 13])
            if row == 0:
                ax.set_title(label)
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.set_xlabel("Input lag (days)")
        axes[row, 0].set_ylabel(f"{method.capitalize()} correlation")
    save_figure(fig, "Selected feature lag trends on common dates per feature", "selected_feature_lag_trends.png")


def plot_coverage(coverage):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True, layout="constrained")
    for ax, (name, rows) in zip(axes.flat, coverage.groupby("feature_set", sort=False)):
        for limit, values in rows.groupby("forward_fill_limit_days", sort=False):
            ax.plot(values["lookback_days"], values["retention_pct"], marker="o", label=f"FF{limit}")
        ax.set(title=f"{name} ({rows['feature_count'].iat[0]} features)",
               xlabel="Lookback (days)", xticks=LOOKBACKS, ylim=(0, 100))
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Calendar candidates retained (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].set_axis_off()
    axes[1, 2].legend(handles, labels, title="Forward-fill limits (days)", loc="center", frameon=False)
    save_figure(fig, "Usable sequences on persistence-common dates", "lookback_sample_coverage.png")


def main():
    plt.switch_backend("Agg")
    train = load_training_data()
    features = encode_features(train)
    pm25 = train["PM25"]
    target = pm25.shift(-1).rename("target_pm25")

    lag_table, partial_table = pm25_temporal_statistics(pm25)
    pairwise, common = feature_lag_statistics(features, target)
    coverage = lookback_coverage(features, target, pm25)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("pm25_lag_correlations", lag_table),
        ("pm25_partial_autocorrelation", partial_table),
        ("feature_lag_correlations", pairwise),
        ("feature_lag_correlations_common", common),
        ("lookback_sample_coverage", coverage),
    ):
        table.to_csv(OUTPUT_DIR / f"{name}.csv", encoding="utf-8-sig", index=False)
    plot_pm25_lags(lag_table, partial_table)
    plot_feature_lags(pairwise, common)
    plot_coverage(coverage)

    print("\nCalendar-lag correlation (pairwise), distinct from a standard ACF")
    print(lag_table[["lag_days", "pearson", "spearman", "valid_pairs"]].round(4).to_string(index=False))
    print("\nComplete-window partial correlation")
    print(partial_table[["lag_days", "partial_correlation", "valid_windows", "status"]].round(4).to_string(index=False))
    print("\nStandard estimates use only the longest observed continuous run")
    print(lag_table[["standard_run_start", "standard_run_end", "standard_run_days"]].iloc[0].to_string())
    print("\nFinal lookback samples after requiring observed persistence and target values")
    print(coverage.pivot(index=["feature_set", "lookback_days"], columns="forward_fill_limit_days",
                         values="final_samples").to_string())
    print(f"\nOutputs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
