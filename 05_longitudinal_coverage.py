from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent

MATCHES_FILE = DATA_DIR / "metadata_mgx_matches.csv"

OUT_DIR = DATA_DIR / "coverage_output"
OUT_DIR.mkdir(exist_ok=True)

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 180)


def main():

    print("=" * 100)
    print("IBDMDB LONGITUDINAL MGX COVERAGE")
    print("=" * 100)

    df = pd.read_csv(MATCHES_FILE)

    # --------------------------------------------------------
    # Basic cleaning
    # --------------------------------------------------------

    df["week_num"] = pd.to_numeric(
        df["week_num"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["participant_id", "sample_id", "week_num"]
    )

    # One sample per patient/week/sample
    df = df.drop_duplicates(
        subset=[
            "participant_id",
            "week_num",
            "sample_id"
        ]
    )

    print("\nUnique linked samples:", df["sample_id"].nunique())
    print("Unique participants:", df["participant_id"].nunique())

    # --------------------------------------------------------
    # Timepoints per patient
    # --------------------------------------------------------

    coverage = (
        df.groupby("participant_id")
        .agg(
            n_samples=("sample_id", "nunique"),
            n_weeks=("week_num", "nunique"),
            first_week=("week_num", "min"),
            last_week=("week_num", "max")
        )
        .reset_index()
    )

    coverage["duration_weeks"] = (
        coverage["last_week"]
        - coverage["first_week"]
    )

    coverage = coverage.sort_values(
        ["n_weeks", "duration_weeks"],
        ascending=False
    )

    print("\n" + "=" * 100)
    print("PATIENT LONGITUDINAL COVERAGE")
    print("=" * 100)

    print(
        coverage.to_string(index=False)
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("DISTRIBUTION")
    print("=" * 100)

    print("\nSamples per patient:")
    print(
        coverage["n_samples"]
        .describe()
        .to_string()
    )

    print("\nWeeks per patient:")
    print(
        coverage["n_weeks"]
        .describe()
        .to_string()
    )

    print("\nDuration in weeks:")
    print(
        coverage["duration_weeks"]
        .describe()
        .to_string()
    )

    # --------------------------------------------------------
    # Thresholds
    # --------------------------------------------------------

    print("\n" + "=" * 100)
    print("PATIENT COUNTS BY LONGITUDINAL DEPTH")
    print("=" * 100)

    for threshold in [1, 2, 3, 4, 5, 6, 8, 10]:

        n = (
            coverage["n_weeks"] >= threshold
        ).sum()

        print(
            f"Patients with >= {threshold:2d} timepoints: {n}"
        )

    # --------------------------------------------------------
    # Diagnosis
    # --------------------------------------------------------

    if "diagnosis" in df.columns:

        diagnosis_per_patient = (
            df.groupby("participant_id")["diagnosis"]
            .first()
        )

        coverage["diagnosis"] = coverage[
            "participant_id"
        ].map(
            diagnosis_per_patient
        )

        print("\nPatients by diagnosis:")

        print(
            coverage["diagnosis"]
            .value_counts()
            .to_string()
        )

    # --------------------------------------------------------
    # Timepoint table
    # --------------------------------------------------------

    patient_timepoints = (
        df.groupby("participant_id")["week_num"]
        .apply(
            lambda x: sorted(
                x.dropna().unique()
            )
        )
        .reset_index()
    )

    patient_timepoints.columns = [
        "participant_id",
        "weeks"
    ]

    print("\n" + "=" * 100)
    print("EXAMPLE PATIENT TRAJECTORIES")
    print("=" * 100)

    for _, row in patient_timepoints.head(20).iterrows():

        print(
            row["participant_id"],
            "->",
            row["weeks"]
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    coverage.to_csv(
        OUT_DIR / "patient_longitudinal_coverage.csv",
        index=False
    )

    patient_timepoints.to_csv(
        OUT_DIR / "patient_timepoints.csv",
        index=False
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    coverage["n_weeks"].hist(
        bins=range(
            1,
            int(coverage["n_weeks"].max()) + 2
        )
    )

    plt.xlabel("Number of MGX timepoints")
    plt.ylabel("Number of patients")
    plt.title(
        "Longitudinal MGX coverage per patient"
    )

    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "longitudinal_coverage.png",
        dpi=150
    )

    plt.close()

    print("\nSaved results to:")
    print(OUT_DIR.resolve())

    print("\n" + "=" * 100)
    print("STEP 5 FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()