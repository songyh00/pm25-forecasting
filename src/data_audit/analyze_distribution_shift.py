import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from src.paths import DATA_AUDIT_RESULTS_DIR, PROCESSED_DATA_DIR


def main():
    DATA_PATH = PROCESSED_DATA_DIR / "extended_daily.csv"

    DATA_AUDIT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"]
    )

    train = df.loc[
        df["date"].between(
            "2015-01-01",
            "2022-12-31"
        )
    ].copy()

    train["year"] = train["date"].dt.year

    # 1. Yearly PM2.5 statistics

    yearly = train.groupby("year")["PM25"].agg(
        total_days="size",
        valid_days="count",
        mean="mean",
        std="std",
        median="median",
        min="min",
        max="max",
        p90=lambda x: x.quantile(0.90),
        p95=lambda x: x.quantile(0.95)
    )

    yearly["missing_rate"] = (
        1 - yearly["valid_days"] / yearly["total_days"]
    ) * 100

    print("=== Yearly PM2.5 Statistics (Train) ===")
    print(yearly.round(3).to_string())

    yearly.to_csv(
        DATA_AUDIT_RESULTS_DIR / "yearly_pm25_statistics.csv",
        encoding="utf-8-sig"
    )

    # 2. Yearly mean and median trends

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        yearly.index,
        yearly["mean"],
        marker="o",
        label="Mean"
    )

    ax.plot(
        yearly.index,
        yearly["median"],
        marker="s",
        label="Median"
    )

    ax.plot(
        yearly.index,
        yearly["p90"],
        marker="^",
        label="90th percentile"
    )

    ax.set_title("Yearly PM2.5 Trends (2015-2022)")
    ax.set_xlabel("Year")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        DATA_AUDIT_RESULTS_DIR / "yearly_pm25_trends.png",
        dpi=200
    )

    plt.close(fig)

    # 3. Yearly distribution

    years = sorted(train["year"].unique())

    groups = [
        train.loc[
            train["year"] == year,
            "PM25"
        ].dropna().to_numpy()
        for year in years
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.boxplot(
        groups,
        tick_labels=years,
        showfliers=True
    )

    ax.set_title("Yearly PM2.5 Distribution")
    ax.set_xlabel("Year")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        DATA_AUDIT_RESULTS_DIR / "yearly_pm25_distribution.png",
        dpi=200
    )

    plt.close(fig)

    # 4. Compare non-overlapping periods

    periods = [
        ("2015-2016", "2015-01-01", "2016-12-31"),
        ("2017-2018", "2017-01-01", "2018-12-31"),
        ("2019-2020", "2019-01-01", "2020-12-31"),
        ("2021-2022", "2021-01-01", "2022-12-31")
    ]

    period_data = {}

    for name, start, end in periods:

        values = train.loc[
            train["date"].between(start, end),
            "PM25"
        ].dropna()

        period_data[name] = values

    print("\n=== Period Statistics ===")

    period_summary = pd.DataFrame([
        {
            "period": name,
            "valid_days": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "p90": values.quantile(0.90)
        }
        for name, values in period_data.items()
    ])

    print(period_summary.round(3).to_string(index=False))

    period_summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "period_pm25_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 5. Distribution distance from recent training period

    reference = period_data["2021-2022"]
    records = []

    for name, values in period_data.items():

        if name == "2021-2022":
            continue

        result = ks_2samp(values, reference)

        records.append({
            "period": name,
            "reference": "2021-2022",
            "ks_statistic": result.statistic,
            "mean_difference": (
                values.mean() - reference.mean()
            )
        })

    ks_summary = pd.DataFrame(records)

    print("\n=== Distribution Comparison ===")
    print(ks_summary.round(4).to_string(index=False))

    ks_summary.to_csv(
        DATA_AUDIT_RESULTS_DIR / "pm25_distribution_shift.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 6. Fair correlation comparison

    train["target_pm25"] = train["PM25"].shift(-1)

    paired = train[
        ["PM25", "pm25_evening", "target_pm25"]
    ].dropna()

    print("\n=== Matched-date Correlation ===")
    print("Valid pairs:", len(paired))

    for method in ["pearson", "spearman"]:

        print(f"\n{method}")

        print(
            paired.corr(method=method)["target_pm25"]
            .drop("target_pm25")
            .round(4)
        )

    print("\nAll analysis files saved successfully.")


if __name__ == "__main__":
    main()
