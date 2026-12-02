import pandas as pd

from src.paths import WEATHER_RAW_DIR


def main():
    files = sorted(WEATHER_RAW_DIR.glob("*.csv"))

    weather = pd.concat(
        [
            pd.read_csv(path, encoding="cp949")
            for path in files
        ],
        ignore_index=True
    )

    rain = weather["일강수량(mm)"]
    duration = weather["강수 계속시간(hr)"]

    related_columns = [
        "강수 계속시간(hr)",
        "10분 최다 강수량(mm)",
        "1시간 최다강수량(mm)"
    ]

    missing = rain.isna()

    rain_evidence = (
        weather[related_columns].gt(0).any(axis=1)
    )

    suspect = missing & rain_evidence

    print("=== Precipitation Summary ===")
    print("Total days:", len(weather))
    print("Missing:", missing.sum())
    print("Zero precipitation:", rain.eq(0).sum())
    print("Positive precipitation:", rain.gt(0).sum())

    print("\n=== Missing Precipitation Analysis ===")
    print("Missing with no positive rain evidence:",
          (missing & ~rain_evidence).sum())

    print("Missing with positive rain evidence:",
          suspect.sum())

    print("\n=== Rain Duration on Missing Days ===")
    print(duration[missing].describe())

    print("\n=== Suspicious Records ===")
    print(
        weather.loc[
            suspect,
            ["일시", "일강수량(mm)"]
            + related_columns
            + ["기사"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
