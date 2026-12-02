from zipfile import ZipFile
from openpyxl import load_workbook

from src.paths import AIR_QUALITY_RAW_DIR


def main():
    EXPECTED_HEADER = (
        "지역", "망", "측정소코드", "측정소명",
        "측정일시", "SO2", "CO", "O3", "NO2",
        "PM10", "PM25", "주소"
    )

    files = sorted(AIR_QUALITY_RAW_DIR.glob("*.zip"))

    for path in files:
        print("\n" + "=" * 60)
        print("Archive:", path.name)
        print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")

        with ZipFile(path) as zf:
            members = [
                name for name in zf.namelist()
                if not name.endswith("/")
                and not name.startswith("__MACOSX/")
            ]

            excel_files = sorted([
                name for name in members
                if name.lower().endswith(".xlsx")
            ])

            other_files = [
                name for name in members
                if not name.lower().endswith(".xlsx")
            ]

            print("Excel files:", len(excel_files))

            if other_files:
                print("Other files:", other_files)

            for i, name in enumerate(excel_files, start=1):
                with zf.open(name) as f:
                    wb = load_workbook(
                        f,
                        read_only=True,
                        data_only=True
                    )

                    try:
                        ws = wb.active

                        rows = ws.iter_rows(
                            max_row=2,
                            values_only=True
                        )

                        header = next(rows, ())
                        first_row = next(rows, ())

                        header_match = header == EXPECTED_HEADER

                        print(f"\n[{i}/{len(excel_files)}] {name}")
                        print("Sheets:", wb.sheetnames)
                        print("Rows:", ws.max_row)
                        print("Columns:", ws.max_column)
                        print("Header match:", header_match)

                        if not header_match:
                            print("Actual header:", header)

                        if "측정일시" in header and first_row:
                            idx = header.index("측정일시")
                            print("First timestamp:", first_row[idx])

                    finally:
                        wb.close()

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
