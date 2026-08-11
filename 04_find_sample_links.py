from pathlib import Path
import pandas as pd
import re

# ============================================================
# IBDMDB - STEP 4
# Find the exact link between metadata sample IDs,
# dysbiosis scores and MGX taxonomic profiles.
# ============================================================

DATA_DIR = Path(__file__).resolve().parent

META_FILE = DATA_DIR / "hmp2_metadata_2018-08-20.csv"
DYSBIOSIS_FILE = DATA_DIR / "dysbiosis_scores.tsv"
MGX_FILE = DATA_DIR / "taxonomic_profiles_3.tsv.gz"

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 100)


def clean_id(value):
    """Convert a possible sample ID to a comparable string."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() == "nan":
        return None

    return value


def main():

    print("=" * 100)
    print("IBDMDB SAMPLE ID LINK ANALYSIS")
    print("=" * 100)

    # --------------------------------------------------------
    # LOAD METADATA
    # --------------------------------------------------------

    print("\nLoading metadata...")

    metadata = pd.read_csv(
        META_FILE,
        low_memory=False
    )

    print("Metadata shape:", metadata.shape)

    # --------------------------------------------------------
    # LOAD DYSBIOSIS
    # --------------------------------------------------------

    print("\nLoading dysbiosis scores...")

    dysbiosis = pd.read_csv(
        DYSBIOSIS_FILE,
        sep="\t",
        low_memory=False
    )

    print("Dysbiosis shape:", dysbiosis.shape)

    # --------------------------------------------------------
    # LOAD MGX
    # --------------------------------------------------------

    print("\nLoading taxonomic profiles...")

    tax = pd.read_csv(
        MGX_FILE,
        sep="\t",
        compression="gzip",
        low_memory=False
    )

    print("Taxonomic shape:", tax.shape)

    # --------------------------------------------------------
    # MGX SAMPLE IDS
    # --------------------------------------------------------

    mgx_columns = [
        str(c)
        for c in tax.columns
        if str(c) != "Feature\\Sample"
    ]

    print("\nNumber of MGX profile columns:", len(mgx_columns))

    print("\nFirst 20 MGX profile columns:")

    for x in mgx_columns[:20]:
        print(" ", x)

    # Remove known suffix
    mgx_base_ids = {}

    for col in mgx_columns:

        base = col

        if base.endswith("_P_profile"):
            base = base[:-len("_P_profile")]

        mgx_base_ids[base] = col

    print("\nFirst 20 normalized MGX IDs:")

    for x in list(mgx_base_ids.keys())[:20]:
        print(" ", x)

    # --------------------------------------------------------
    # FIND ALL METADATA CELLS THAT MATCH MGX IDs
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("SEARCHING METADATA FOR MGX SAMPLE IDS")
    print("=" * 100)

    matches = []

    mgx_id_set = set(mgx_base_ids.keys())

    # We scan every metadata column because the sample identifier
    # may be stored in a specific field such as stool_id or
    # "Stool Sample ID..." rather than a column literally called sample_id.

    for col in metadata.columns:

        values = metadata[col]

        for row_idx, value in values.items():

            cleaned = clean_id(value)

            if cleaned in mgx_id_set:

                matches.append({
                    "metadata_row": row_idx,
                    "metadata_column": col,
                    "sample_id": cleaned,
                    "mgx_column": mgx_base_ids[cleaned],
                    "participant_id": metadata.loc[
                        row_idx, "Participant ID"
                    ] if "Participant ID" in metadata.columns else None,
                    "week_num": metadata.loc[
                        row_idx, "week_num"
                    ] if "week_num" in metadata.columns else None,
                    "visit_num": metadata.loc[
                        row_idx, "visit_num"
                    ] if "visit_num" in metadata.columns else None,
                    "data_type": metadata.loc[
                        row_idx, "data_type"
                    ] if "data_type" in metadata.columns else None,
                    "diagnosis": metadata.loc[
                        row_idx, "diagnosis"
                    ] if "diagnosis" in metadata.columns else None,
                })

    matches_df = pd.DataFrame(matches)

    print("\nTOTAL METADATA -> MGX MATCHES:", len(matches_df))

    if len(matches_df) > 0:

        print("\nFirst 30 matches:")
        print(
            matches_df.head(30).to_string(index=False)
        )

        print("\nMatches by metadata column:")
        print(
            matches_df[
                "metadata_column"
            ].value_counts().head(30).to_string()
        )

        print("\nUnique MGX samples matched:")
        print(
            matches_df["sample_id"].nunique()
        )

        print("\nUnique participants with MGX:")
        print(
            matches_df["participant_id"].nunique()
        )

        print("\nUnique weeks with MGX:")
        print(
            matches_df["week_num"].nunique()
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        output_file = DATA_DIR / "metadata_mgx_matches.csv"

        matches_df.to_csv(
            output_file,
            index=False
        )

        print("\nSaved:")
        print(output_file)

    else:

        print("""
NO MATCHES FOUND.

This means the MGX identifiers use another naming convention.
We will investigate that next.
""")

    # --------------------------------------------------------
    # DYSBIOSIS IDs
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("DYSBIOSIS SAMPLE ID CHECK")
    print("=" * 100)

    dys_ids = set(
        dysbiosis.iloc[:, 0]
        .dropna()
        .astype(str)
        .str.strip()
    )

    print("Unique dysbiosis sample IDs:", len(dys_ids))

    dys_mgx_matches = dys_ids.intersection(
        mgx_id_set
    )

    print(
        "Dysbiosis IDs matching MGX base IDs:",
        len(dys_mgx_matches)
    )

    print(
        "First 30 matches:",
        list(dys_mgx_matches)[:30]
    )

    # --------------------------------------------------------
    # Search metadata for dysbiosis IDs
    # --------------------------------------------------------

    dys_metadata_matches = []

    for col in metadata.columns:

        for row_idx, value in metadata[col].items():

            cleaned = clean_id(value)

            if cleaned in dys_ids:

                dys_metadata_matches.append({
                    "metadata_row": row_idx,
                    "metadata_column": col,
                    "sample_id": cleaned,
                    "participant_id": metadata.loc[
                        row_idx, "Participant ID"
                    ],
                    "week_num": metadata.loc[
                        row_idx, "week_num"
                    ],
                    "visit_num": metadata.loc[
                        row_idx, "visit_num"
                    ],
                    "data_type": metadata.loc[
                        row_idx, "data_type"
                    ],
                    "diagnosis": metadata.loc[
                        row_idx, "diagnosis"
                    ],
                })

    dys_meta_df = pd.DataFrame(
        dys_metadata_matches
    )

    print(
        "\nDysbiosis IDs found anywhere in metadata:",
        len(dys_meta_df)
    )

    if len(dys_meta_df) > 0:

        print("\nFirst 30:")
        print(
            dys_meta_df.head(30).to_string(index=False)
        )

        print("\nMatches by metadata column:")
        print(
            dys_meta_df[
                "metadata_column"
            ].value_counts().head(20).to_string()
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    print("Metadata rows:", len(metadata))
    print("Metadata participants:", metadata["Participant ID"].nunique())
    print("MGX profiles:", len(mgx_columns))
    print("MGX taxa/features:", len(tax))
    print("Dysbiosis samples:", len(dysbiosis))

    if len(matches_df) > 0:
        print(
            "Metadata rows linked to MGX:",
            len(matches_df)
        )
        print(
            "Unique MGX samples linked:",
            matches_df["sample_id"].nunique()
        )
        print(
            "Participants with MGX:",
            matches_df["participant_id"].nunique()
        )

    print("\n" + "=" * 100)
    print("STEP 4 FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()