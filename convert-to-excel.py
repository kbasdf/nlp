# save as json_to_xlsx_verbose.py and run: python json_to_xlsx_verbose.py
import sys, json, traceback
from pathlib import Path
import pandas as pd

# === CONFIGURE PATHS ===
INPUT = Path(r"C:\Users\HP\Desktop\c programs\nlp\cleaned_pretty.json")
OUTPUT_DIR = INPUT.parent
OUTPUT_XLSX = OUTPUT_DIR / "output.xlsx"
OUTPUT_CSV = OUTPUT_DIR / "output_fallback.csv"
ERROR_LOG = OUTPUT_DIR / "json_to_xlsx_error.log"

def log(msg):
    print(msg)

def log_error(exc):
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write("\n---\n")
        traceback.print_exc(file=f)
    print("Error details appended to", ERROR_LOG)

def check_environment():
    log("Python executable: " + sys.executable)
    log("Python version: " + sys.version.replace("\n", " "))
    try:
        import openpyxl
        log("openpyxl version: " + openpyxl.__version__)
    except Exception as e:
        log("openpyxl not available in this Python environment.")
        log("Install it with: pip install openpyxl")
        raise

def load_json(path: Path):
    log(f"Loading JSON from: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    log("Top-level JSON type: " + str(type(data)))
    if isinstance(data, dict):
        # pick largest list value if present
        lists = {k: v for k, v in data.items() if isinstance(v, list)}
        if lists:
            key = max(lists.keys(), key=lambda k: len(lists[k]))
            log(f"Top-level dict detected; using list at key '{key}' (len={len(lists[key])})")
            data = lists[key]
    if not isinstance(data, list):
        raise ValueError("JSON top-level is not a list. Wrap objects in [ ... ] or provide an array.")
    log(f"Loaded list with {len(data)} records")
    return data

def normalize_and_write(data, out_xlsx: Path, out_csv: Path):
    # normalize into DataFrame
    log("Normalizing JSON into DataFrame...")
    df = pd.json_normalize(data)
    log(f"DataFrame shape: {df.shape} (rows, cols)")

    # show a quick preview
    log("Preview (first 3 rows):")
    with pd.option_context('display.max_columns', None, 'display.width', 200):
        print(df.head(3).to_string(index=False))

    # flatten list columns to comma strings
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, list)).any():
            log(f"Flattening list column: {col}")
            df[col] = df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)

    # expand nested 'raw' dict into columns if present
    if "raw" in df.columns:
        log("Expanding nested 'raw' column into separate columns...")
        raw_expanded = pd.json_normalize(df["raw"]).add_prefix("raw.")
        df = pd.concat([df.drop(columns=["raw"]), raw_expanded], axis=1)
        log(f"New DataFrame shape after expanding 'raw': {df.shape}")

    # reorder common columns if present
    preferred = ["linkedin_link","name","designation","company","location","followers","skills"]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols]

    # attempt to write Excel
    try:
        log("Writing Excel to: " + str(out_xlsx.resolve()))
        df.to_excel(out_xlsx, index=False, engine="openpyxl")
        log("Excel write succeeded.")
    except Exception as e:
        log("Excel write failed: " + str(e))
        log_error(e)
        log("Attempting fallback: write CSV to " + str(out_csv.resolve()))
        try:
            df.to_csv(out_csv, index=False, encoding="utf-8")
            log("CSV fallback write succeeded.")
        except Exception as e2:
            log("CSV fallback also failed: " + str(e2))
            log_error(e2)
            raise

    return df

def main():
    try:
        check_environment()
    except Exception as e:
        print("Environment check failed. Install openpyxl in the same Python environment and re-run.")
        return

    try:
        data = load_json(INPUT)
    except Exception as e:
        print("Failed to load JSON:", e)
        log_error(e)
        return

    try:
        df = normalize_and_write(data, OUTPUT_XLSX, OUTPUT_CSV)
        print("Done. Output files (if created):")
        if OUTPUT_XLSX.exists():
            print(" - XLSX:", OUTPUT_XLSX.resolve())
        if OUTPUT_CSV.exists():
            print(" - CSV:", OUTPUT_CSV.resolve())
        print("Rows written:", len(df))
    except Exception as e:
        print("Conversion failed. See error log for details.")
        log_error(e)

if __name__ == "__main__":
    main()
