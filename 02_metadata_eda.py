from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# IBDMDB - STEP 2: metadata longitudinal EDA
# ============================================================

DATA_DIR = Path(__file__).resolve().parent
META_FILE = DATA_DIR / "hmp2_metadata_2018-08-20.csv"

OUT_DIR = DATA_DIR / "eda_output"
OUT_DIR.mkdir(exist_ok=True)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 180)


def main():
    if not META_FILE.exists():
        raise FileNotFoundError(f"Missing: {META_FILE}")

    df = pd.read_csv(META_FILE, low_memory=False)

    print("=" * 90)
    print("METADATA LONGITUDINAL EDA")
    print("=" * 90)

    patient_col = "Participant ID"
    week_col = "week_num"
    visit_col = "visit_num"

    if patient_col not in df.columns:
        raise ValueError(f"Column not found: {patient_col}")

    print("\nShape:", df.shape)
    print("Unique participants:", df[patient_col].nunique())

    # --------------------------------------------------------
    # Participants
    # --------------------------------------------------------
    rows_per_patient = df.groupby(patient_col).size().sort_values(ascending=False)

    print("\nRows per participant:")
    print(rows_per_patient.describe().to_string())

    rows_per_patient.to_csv(OUT_DIR / "rows_per_participant.csv")

    # --------------------------------------------------------
    # Longitudinal weeks
    # --------------------------------------------------------
    if week_col in df.columns:
        weeks_per_patient = (
            df.groupby(patient_col)[week_col]
            .nunique()
            .sort_values(ascending=False)
        )

        print("\nUnique weeks per participant:")
        print(weeks_per_patient.describe().to_string())

        print("\nTop 20 participants by number of weeks:")
        print(weeks_per_patient.head(20).to_string())

        weeks_per_patient.to_csv(OUT_DIR / "weeks_per_participant.csv")

        plt.figure(figsize=(10, 5))
        weeks_per_patient.hist(bins=20)
        plt.xlabel("Number of unique study weeks")
        plt.ylabel("Number of participants")
        plt.title("Longitudinal coverage per participant")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "weeks_per_participant.png", dpi=150)
        plt.close()

        plt.figure(figsize=(12, 5))
        df[week_col].value_counts().sort_index().plot(kind="bar")
        plt.xlabel("Study week")
        plt.ylabel("Number of metadata rows")
        plt.title("Records across study weeks")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "records_by_week.png", dpi=150)
        plt.close()

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------
    if "data_type" in df.columns:
        print("\nData types:")
        print(df["data_type"].value_counts(dropna=False).to_string())

        df["data_type"].value_counts(dropna=False).to_csv(
            OUT_DIR / "data_type_counts.csv"
        )

    # --------------------------------------------------------
    # Diagnosis
    # --------------------------------------------------------
    if "diagnosis" in df.columns:
        print("\nDiagnosis:")
        print(df["diagnosis"].value_counts(dropna=False).to_string())

        df["diagnosis"].value_counts(dropna=False).to_csv(
            OUT_DIR / "diagnosis_counts.csv"
        )

    # --------------------------------------------------------
    # Example patients with many timepoints
    # --------------------------------------------------------
    if week_col in df.columns:
        top_patients = (
            df.groupby(patient_col)[week_col]
            .nunique()
            .sort_values(ascending=False)
            .head(5)
            .index
        )

        print("\n" + "=" * 90)
        print("EXAMPLE LONGITUDINAL PATIENTS")
        print("=" * 90)

        for patient in top_patients:
            p = df[df[patient_col] == patient].sort_values(
                [week_col] + ([visit_col] if visit_col in df.columns else [])
            )

            print(f"\nPATIENT: {patient}")
            cols = [
                c for c in [
                    patient_col,
                    week_col,
                    visit_col,
                    "data_type",
                    "diagnosis",
                    "is_inflamed",
                    "hbi",
                    "sccai",
                    "fecalcal",
                    "CRP",
                    "ESR",
                ]
                if c in p.columns
            ]
            print(p[cols].to_string(index=False))

    print("\nOutput files saved to:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
