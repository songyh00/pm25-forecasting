from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
import argparse
import csv

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--year", type=int, required=True)
args = parser.parse_args()

YEAR = args.year

ZIP_PATH = ROOT / f"data/raw/air_quality/{YEAR}.zip"

OUTPUT_PATH = (
    ROOT / f"data/processed/air_quality_{YEAR}_hourly.csv"
)

STATION_CODE = "111121"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

total_count = 0

with ZipFile(ZIP_PATH) as zf:
    excel_files = sorted([
        name for name in zf.namelist()
        if name.lower().endswith(".xlsx")
        and not name.startswith("__MACOSX/")
    ])

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:

        writer = csv.writer(output)
        saved_header = None

        for i, filename in enumerate(excel_files, start=1):

            print(f"[{i}/{len(excel_files)}] Processing...")

            file_count = 0

            with zf.open(filename) as f:
                wb = load_workbook(f, read_only=True)

                try:
                    ws = wb.active
                    rows = ws.iter_rows(values_only=True)

                    header = next(rows)
                    station_idx = header.index("측정소코드")

                    if saved_header is None:
                        writer.writerow(header)
                        saved_header = header
                    elif header != saved_header:
                        raise ValueError("Excel headers do not match")

                    for row in rows:
                        code = str(row[station_idx]).strip()

                        if code == STATION_CODE:
                            writer.writerow(row)
                            file_count += 1

                finally:
                    wb.close()

            total_count += file_count

            print(f"Extracted rows: {file_count:,}")

print(f"\nTotal rows: {total_count:,}")
print(f"Saved to: {OUTPUT_PATH}")