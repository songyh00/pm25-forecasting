from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

path = ROOT / "data/processed/air_quality_2015_hourly.csv"

df = pd.read_csv(path, dtype={"측정일시": str})

pollutants = ["SO2", "CO", "O3", "NO2", "PM10", "PM25"]

print("=== Dataset Overview ===")
print("Shape:", df.shape)
print("Station:", df["측정소명"].unique())
print("Start:", df["측정일시"].min())
print("End:", df["측정일시"].max())

print("\n=== Duplicate Timestamps ===")
print(df["측정일시"].duplicated().sum())

print("\n=== Missing Values ===")
print(df.isna().sum())

print("\n=== Negative Values ===")
print((df[pollutants] < 0).sum())

print("\n=== Descriptive Statistics ===")
print(df[pollutants].describe().round(4))

print("\n=== Daily Record Counts ===")
dates = df["측정일시"].str[:8]
daily_counts = dates.value_counts()

print("Unique days:", len(daily_counts))
print("Minimum records:", daily_counts.min())
print("Maximum records:", daily_counts.max())

print("\n=== Days Without 24 Records ===")
print(daily_counts[daily_counts != 24])