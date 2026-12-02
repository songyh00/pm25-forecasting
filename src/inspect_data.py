from zipfile import ZipFile
from openpyxl import load_workbook

path = "data/raw/air_quality/2015.zip"

with ZipFile(path) as zf:
    files = [
        name for name in zf.namelist()
        if name.endswith(".xlsx")
        and not name.startswith("__MACOSX/")
    ]

    print("Excel files:", files)

    with zf.open(files[0]) as f:
        wb = load_workbook(f, read_only=True)
        ws = wb.active

        print("Rows:", ws.max_row)
        print("Columns:", ws.max_column)

        for row in ws.iter_rows(
            max_row=6,
            values_only=True
        ):
            print(row)

        wb.close()