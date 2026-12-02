import argparse
import csv
import time
from zipfile import ZipFile
from openpyxl import load_workbook

from src.paths import AIR_QUALITY_RAW_DIR, PROCESSED_DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args()

    YEAR = args.year
    STATION_CODE = "111121"

    ZIP_PATH = AIR_QUALITY_RAW_DIR / f"{YEAR}.zip"

    OUTPUT_PATH = (
        PROCESSED_DATA_DIR / f"air_quality_{YEAR}_hourly.csv"
    )

    EXPECTED_HEADER = (
        "지역", "망", "측정소코드", "측정소명",
        "측정일시", "SO2", "CO", "O3", "NO2",
        "PM10", "PM25", "주소"
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    extracted_rows = []

    print(f"\n=== Processing {YEAR} ===", flush=True)

    with ZipFile(ZIP_PATH) as zf:

        excel_files = sorted([
            name for name in zf.namelist()
            if name.lower().endswith(".xlsx")
            and not name.startswith("__MACOSX/")
        ])

        if not excel_files:
            raise ValueError("No Excel files found")

        for i, filename in enumerate(excel_files, start=1):

            file_start = time.perf_counter()
            file_count = 0

            print(
                f"\n[{YEAR}] [{i}/{len(excel_files)}] Processing...",
                flush=True
            )

            with zf.open(filename) as f:

                wb = load_workbook(
                    f,
                    read_only=True,
                    data_only=True
                )

                try:
                    ws = wb["Data"]

                    header = next(
                        ws.iter_rows(
                            max_row=1,
                            values_only=True
                        )
                    )

                    if (
                        header[:12] != EXPECTED_HEADER
                        or any(v is not None for v in header[12:])
                    ):
                        raise ValueError(
                            f"Unexpected header: {header}"
                        )

                    total_rows = ws.max_row - 1

                    rows = ws.iter_rows(
                        min_row=2,
                        max_col=12,
                        values_only=True
                    )

                    for j, row in enumerate(rows, start=1):

                        code = str(row[2]).strip()

                        if code in (STATION_CODE, "111121.0"):
                            extracted_rows.append(row)
                            file_count += 1

                        if j % 100000 == 0:
                            progress = j / total_rows * 100

                            print(
                                f"  {j:,}/{total_rows:,} "
                                f"({progress:.1f}%)",
                                flush=True
                            )

                finally:
                    wb.close()

            elapsed = time.perf_counter() - file_start

            print(f"Extracted rows: {file_count:,}")
            print(f"Elapsed: {elapsed:.1f}s")
            print(
                f"Year file progress: "
                f"{i / len(excel_files) * 100:.1f}%",
                flush=True
            )

    if not extracted_rows:
        raise ValueError(f"No station data found for {YEAR}")

    extracted_rows.sort(key=lambda row: int(row[4]))

    timestamps = [str(row[4]) for row in extracted_rows]

    duplicate_count = len(timestamps) - len(set(timestamps))

    if duplicate_count:
        raise ValueError(
            f"Duplicate timestamps: {duplicate_count}"
        )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(EXPECTED_HEADER)
        writer.writerows(extracted_rows)

    total_elapsed = time.perf_counter() - start_time

    print("\n=== Extraction Summary ===")
    print("Year:", YEAR)
    print(f"Total rows: {len(extracted_rows):,}")
    print("Start:", timestamps[0])
    print("End:", timestamps[-1])
    print("Duplicates:", duplicate_count)
    print(f"Total elapsed: {total_elapsed:.1f}s")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
