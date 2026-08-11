from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent

META_FILE = DATA_DIR / "hmp2_metadata_2018-08-20.csv"
MGX_FILE = DATA_DIR / "taxonomic_profiles_3.tsv.gz"
MATCH_FILE = DATA_DIR / "metadata_mgx_matches.csv"

OUT_DIR = DATA_DIR / "longitudinal_output"
OUT_DIR.mkdir(exist_ok=True)


def main():

    print("=" * 100)
    print("STEP 6 - BUILD LONGITUDINAL MGX DATASET")
    print("=" * 100)

    # --------------------------------------------------------
    # Load mapping
    # --------------------------------------------------------

    matches = pd.read_csv(MATCH_FILE)

    print("\nMapping:")
    print("rows:", len(matches))
    print("patients:", matches["participant_id"].nunique())
    print("samples:", matches["sample_id"].nunique())

    # --------------------------------------------------------
    # Load MGX
    # --------------------------------------------------------

    print("\nLoading MGX...")

    mgx = pd.read_csv(
        MGX_FILE,
        sep="\t",
        compression="gzip",
        low_memory=False
    )

    print("Raw MGX shape:", mgx.shape)

    # First column contains taxon / feature name
    feature_col = mgx.columns[0]

    mgx = mgx.set_index(feature_col)

    # --------------------------------------------------------
    # Keep only samples that we successfully mapped
    # --------------------------------------------------------

    mapped_mgx_columns = []

    for sample_id in matches["sample_id"].unique():

        mgx_column = sample_id + "_P_profile"

        if mgx_column in mgx.columns:
            mapped_mgx_columns.append(mgx_column)

    print(
        "\nMapped MGX columns found:",
        len(mapped_mgx_columns)
    )

    # --------------------------------------------------------
    # Transpose
    # --------------------------------------------------------

    microbiome = mgx[mapped_mgx_columns].T

    microbiome.index.name = "mgx_column"

    microbiome = microbiome.reset_index()

    # Convert MGX column back to sample ID
    microbiome["sample_id"] = (
        microbiome["mgx_column"]
        .str.replace(
            "_P_profile",
            "",
            regex=False
        )
    )

    print(
        "\nTransposed microbiome shape:",
        microbiome.shape
    )

    # --------------------------------------------------------
    # Merge with metadata mapping
    # --------------------------------------------------------

    meta_cols = [
        "participant_id",
        "sample_id",
        "week_num",
        "visit_num",
        "diagnosis",
        "metadata_column",
        "mgx_column"
    ]

    available_cols = [
        c for c in meta_cols
        if c in matches.columns
    ]

    mapping = matches[available_cols].copy()

    # One sample can occur more than once in metadata.
    # Keep unique patient/sample/week combinations.
    mapping = mapping.drop_duplicates()

    print(
        "\nUnique mapping rows:",
        len(mapping)
    )

    # --------------------------------------------------------
    # Merge
    # --------------------------------------------------------

    long_df = mapping.merge(
        microbiome,
        on="sample_id",
        how="inner"
    )

    print(
        "\nFinal longitudinal dataset:",
        long_df.shape
    )

    # --------------------------------------------------------
    # Basic checks
    # --------------------------------------------------------

    print("\nPatients:")
    print(
        long_df["participant_id"]
        .nunique()
    )

    print("\nSamples:")
    print(
        long_df["sample_id"]
        .nunique()
    )

    print("\nWeeks:")
    print(
        long_df["week_num"]
        .nunique()
    )

    # --------------------------------------------------------
    # Number of observations per patient
    # --------------------------------------------------------

    patient_counts = (
        long_df
        .groupby("participant_id")
        .agg(
            n_rows=("sample_id", "size"),
            n_samples=("sample_id", "nunique"),
            n_weeks=("week_num", "nunique")
        )
        .sort_values(
            "n_weeks",
            ascending=False
        )
    )

    print("\n" + "=" * 100)
    print("LONGITUDINAL DEPTH")
    print("=" * 100)

    print(
        patient_counts.to_string()
    )

    # --------------------------------------------------------
    # Check duplicate patient/week combinations
    # --------------------------------------------------------

    duplicates = (
        long_df
        .groupby(
            [
                "participant_id",
                "week_num"
            ]
        )
        .size()
        .reset_index(
            name="n_samples"
        )
    )

    duplicates = duplicates[
        duplicates["n_samples"] > 1
    ]

    print("\n" + "=" * 100)
    print("PATIENT-WEEK DUPLICATES")
    print("=" * 100)

    print(
        "Patient-week combinations with >1 sample:",
        len(duplicates)
    )

    if len(duplicates) > 0:
        print(
            duplicates.head(30).to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        OUT_DIR /
        "ibdmdb_longitudinal_mgx.csv"
    )

    long_df.to_csv(
        output_file,
        index=False
    )

    patient_counts.to_csv(
        OUT_DIR /
        "patient_longitudinal_counts.csv"
    )

    duplicates.to_csv(
        OUT_DIR /
        "patient_week_duplicates.csv",
        index=False
    )

    print("\nSaved:")
    print(output_file)

    print("\n" + "=" * 100)
    print("STEP 6 FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()