from pathlib import Path
import pandas as pd

# ============================================================
# IBDMDB - STEP 3: inspect MGX structure and sample matching
# This script deliberately DOES NOT merge data yet.
# ============================================================

DATA_DIR = Path(__file__).resolve().parent

META_FILE = DATA_DIR / "hmp2_metadata_2018-08-20.csv"
MGX_FILE = DATA_DIR / "taxonomic_profiles_3.tsv.gz"

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 100)


def main():
    if not META_FILE.exists():
        raise FileNotFoundError(f"Missing: {META_FILE}")

    if not MGX_FILE.exists():
        raise FileNotFoundError(f"Missing: {MGX_FILE}")

    print("=" * 100)
    print("IBDMDB MGX STRUCTURE CHECK")
    print("=" * 100)

    meta = pd.read_csv(META_FILE, low_memory=False)

    # Read only a preview first
    mgx_preview = pd.read_csv(
        MGX_FILE,
        sep="\t",
        compression="gzip",
        nrows=10,
        low_memory=False
    )

    print("\nMGX preview shape:", mgx_preview.shape)
    print("\nMGX columns:")
    for i, c in enumerate(mgx_preview.columns, 1):
        print(f"{i:4d}. {c}")

    print("\nMGX preview:")
    print(mgx_preview.to_string())

    # --------------------------------------------------------
    # Possible metadata identifier columns
    # --------------------------------------------------------
    possible_meta_cols = [
        c for c in meta.columns
        if any(k in c.lower() for k in [
            "sample", "specimen", "participant", "subject"
        ])
    ]

    print("\nPossible metadata identifier columns:")
    print(possible_meta_cols)

    meta_ids_by_col = {}

    for col in possible_meta_cols:
        vals = set(
            meta[col]
            .dropna()
            .astype(str)
            .str.strip()
        )
        meta_ids_by_col[col] = vals

        print(
            f"\n{col}: {len(vals)} unique non-null IDs"
        )
        print("Examples:", list(vals)[:10])

    # --------------------------------------------------------
    # Compare metadata IDs with MGX column names
    # --------------------------------------------------------
    mgx_columns = set(mgx_preview.columns.astype(str))

    print("\n" + "-" * 100)
    print("COLUMN-NAME MATCHING")
    print("-" * 100)

    for col, ids in meta_ids_by_col.items():
        matches = sorted(ids.intersection(mgx_columns))

        print(f"\nMetadata column: {col}")
        print("Matches with MGX columns:", len(matches))
        print("First 30 matches:", matches[:30])

    # --------------------------------------------------------
    # Heuristic: does it look like samples are columns?
    # --------------------------------------------------------
    numeric_preview = mgx_preview.select_dtypes(include="number")

    print("\n" + "-" * 100)
    print("ORIENTATION HINT")
    print("-" * 100)

    print("Total MGX columns:", len(mgx_preview.columns))
    print("Numeric MGX columns in preview:", len(numeric_preview.columns))

    print("""
Interpretation:
- If many MGX column names match metadata sample IDs, MGX is probably taxa x samples.
- If very few/no matches occur, samples may be stored as rows or use another identifier.
- DO NOT reshape or merge until we inspect these results.
""")

    print("=" * 100)
    print("STEP 3 FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()
