from pathlib import Path
import pandas as pd

# ============================================================
# IBDMDB - STEP 1: inspect all downloaded files
# Put this .py file in the same folder as the IBDMDB data files.
# ============================================================

DATA_DIR = Path(__file__).resolve().parent

FILES = {
    "metadata": DATA_DIR / "hmp2_metadata_2018-08-20.csv",
    "dysbiosis": DATA_DIR / "dysbiosis_scores.tsv",
    "taxonomic": DATA_DIR / "taxonomic_profiles_3.tsv.gz",
}

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 80)


def show_file_status():
    print("\n" + "=" * 90)
    print("IBDMDB FILE CHECK")
    print("=" * 90)

    for name, path in FILES.items():
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[OK] {name:12s} -> {path.name:40s} {size_mb:.2f} MB")
        else:
            print(f"[MISSING] {name:12s} -> {path.name}")


def inspect_metadata():
    path = FILES["metadata"]
    if not path.exists():
        return

    print("\n" + "=" * 90)
    print("1) METADATA")
    print("=" * 90)

    df = pd.read_csv(path, low_memory=False)

    print("Shape:", df.shape)
    print("\nColumns:")
    for i, c in enumerate(df.columns, 1):
        print(f"{i:3d}. {c}")

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nDtypes:")
    print(df.dtypes.to_string())

    print("\nMissing values - top 30:")
    print(df.isna().sum().sort_values(ascending=False).head(30).to_string())

    for col in ["Participant ID", "week_num", "visit_num", "data_type", "diagnosis"]:
        if col in df.columns:
            print(f"\nValue summary: {col}")
            print(df[col].value_counts(dropna=False).head(30).to_string())

    if "Participant ID" in df.columns:
        print("\nUnique participants:", df["Participant ID"].nunique())

        tp = df.groupby("Participant ID").size()
        print("\nMetadata rows per participant:")
        print(tp.describe().to_string())

    if "Participant ID" in df.columns and "week_num" in df.columns:
        weeks = df.groupby("Participant ID")["week_num"].nunique()
        print("\nUnique weeks per participant:")
        print(weeks.describe().to_string())


def inspect_dysbiosis():
    path = FILES["dysbiosis"]
    if not path.exists():
        return

    print("\n" + "=" * 90)
    print("2) DYSBIOSIS SCORES")
    print("=" * 90)

    df = pd.read_csv(path, sep="\t", low_memory=False)

    print("Shape:", df.shape)

    print("\nColumns:")
    for i, c in enumerate(df.columns, 1):
        print(f"{i:3d}. {c}")

    print("\nFirst 10 rows:")
    print(df.head(10).to_string())

    print("\nDtypes:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).head(30).to_string())


def inspect_taxonomic():
    path = FILES["taxonomic"]
    if not path.exists():
        return

    print("\n" + "=" * 90)
    print("3) TAXONOMIC PROFILES 3.0")
    print("=" * 90)

    df = pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)

    print("Shape:", df.shape)

    print("\nALL column names:")
    for i, c in enumerate(df.columns, 1):
        print(f"{i:4d}. {c}")

    print("\nFirst 10 rows x first 10 columns:")
    print(df.iloc[:10, :10].to_string())

    print("\nDtypes - first 30:")
    print(df.dtypes.head(30).to_string())

    print("\nNumeric columns:", df.select_dtypes(include="number").shape[1])
    print("Non-numeric columns:", df.select_dtypes(exclude="number").shape[1])

    # Try to identify likely sample columns.
    metadata_path = FILES["metadata"]
    if metadata_path.exists():
        meta = pd.read_csv(metadata_path, low_memory=False)

        possible_meta_cols = [
            c for c in meta.columns
            if any(k in c.lower() for k in [
                "sample", "specimen", "participant", "subject"
            ])
        ]

        print("\nPossible metadata ID columns:")
        print(possible_meta_cols)

        meta_ids = set()
        for c in possible_meta_cols:
            vals = meta[c].dropna().astype(str).str.strip()
            meta_ids.update(vals)

        tax_col_names = set(df.columns.astype(str))
        matched = sorted(meta_ids.intersection(tax_col_names))

        print("\nNumber of metadata IDs matching TAXONOMIC column names:", len(matched))
        print("First 30 matches:")
        print(matched[:30])

    print("\n" + "-" * 90)
    print("IMPORTANT")
    print("-" * 90)
    print("Do NOT merge anything yet.")
    print("We first need to see whether samples are rows or columns and which ID is shared.")
    print("-" * 90)


if __name__ == "__main__":
    show_file_status()
    inspect_metadata()
    inspect_dysbiosis()
    inspect_taxonomic()

    print("\n" + "=" * 90)
    print("STEP 1 FINISHED")
    print("=" * 90)
    print("Send me the terminal output, especially:")
    print(" - metadata Shape")
    print(" - metadata columns")
    print(" - unique participants")
    print(" - dysbiosis Shape + columns")
    print(" - taxonomic Shape")
    print(" - taxonomic ALL column names")
    print(" - number of metadata IDs matching taxonomic column names")
