import pandas as pd

from src.paths import PROCESSED_DATA_DIR, WEATHER_RAW_DIR


def main():
    FILES = [
        WEATHER_RAW_DIR / "weather_2015_2024.csv",
        WEATHER_RAW_DIR / "weather_2025_2026.csv"
    ]

    OUTPUT_PATH = PROCESSED_DATA_DIR / "weather_daily.csv"

    START_DATE = "2015-01-01"
    END_DATE = "2026-06-30"

    COLUMN_MAP = {
        "평균기온(°C)": "temp_mean",
        "최저기온(°C)": "temp_min",
        "최고기온(°C)": "temp_max",
        "평균 풍속(m/s)": "wind_speed_mean",
        "최대 풍속(m/s)": "wind_speed_max",
        "최다풍향(16방위)": "wind_direction",
        "평균 상대습도(%)": "humidity_mean",
        "평균 이슬점온도(°C)": "dew_point_mean",
        "평균 해면기압(hPa)": "pressure_mean",
        "일강수량(mm)": "precipitation",
        "합계 일조시간(hr)": "sunshine_duration",
        "합계 일사량(MJ/m2)": "solar_radiation",
        "평균 전운량(1/10)": "cloud_cover"
    }

    frames = []

    for path in FILES:

        df = pd.read_csv(path, encoding="cp949")

        if not df["지점"].eq(108).all():
            raise ValueError(f"Unexpected station: {path.name}")

        required = ["일시"] + list(COLUMN_MAP.keys())
        missing_columns = set(required) - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns in {path.name}: {missing_columns}"
            )

        frames.append(df[required].copy())

        print(f"Loaded {path.name}: {len(df):,} rows")

    weather = pd.concat(
        frames,
        ignore_index=True
    )

    weather["일시"] = pd.to_datetime(
        weather["일시"],
        format="%Y-%m-%d"
    )

    weather = weather.sort_values(
        "일시"
    ).reset_index(drop=True)

    if weather["일시"].duplicated().any():
        raise ValueError("Duplicate dates detected")

    expected_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(weather["일시"])

    if not actual_dates.equals(expected_dates):
        raise ValueError("Missing or unexpected dates detected")

    weather = weather.rename(
        columns={"일시": "date", **COLUMN_MAP}
    )

    features = list(COLUMN_MAP.values())

    weather[features] = weather[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    weather.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== Weather Dataset ===")
    print("Shape:", weather.shape)
    print("Start:", weather["date"].min())
    print("End:", weather["date"].max())
    print("Duplicate dates:", weather["date"].duplicated().sum())

    print("\n=== First 5 Days ===")
    print(weather.head().to_string(index=False))

    print("\n=== Missing Values ===")

    summary = pd.DataFrame({
        "missing": weather.isna().sum(),
        "missing_rate (%)": (
            weather.isna().mean() * 100
        ).round(2)
    })

    print(summary.to_string())

    print("\n=== Descriptive Statistics ===")
    print(weather[features].describe().T.round(3).to_string())

    print("\n=== Wind Direction Values ===")
    print(sorted(weather["wind_direction"].dropna().unique()))

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
