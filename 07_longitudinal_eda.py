from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import braycurtis
from sklearn.decomposition import PCA


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "longitudinal_output"
    / "ibdmdb_longitudinal_mgx.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "longitudinal_eda_output"

PCA_DIR = OUTPUT_DIR / "pca"
DISTANCE_DIR = OUTPUT_DIR / "distances"
TRAJECTORY_DIR = OUTPUT_DIR / "trajectories"
SUMMARY_DIR = OUTPUT_DIR / "summaries"

for directory in [
    OUTPUT_DIR,
    PCA_DIR,
    DISTANCE_DIR,
    TRAJECTORY_DIR,
    SUMMARY_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# Existing PCA file, if available
PCA_INPUT_CANDIDATES = [
    PCA_DIR / "pca_coordinates.csv",
    OUTPUT_DIR / "pca_coordinates.csv",
]


TOP_N_FEATURES = 100
MIN_TIMEPOINTS_FOR_TRAJECTORY = 3

# If a patient has multiple samples at exactly the same week,
# keep the first sample for longitudinal transition analysis.
# The duplicate samples are still reported.
DUPLICATE_WEEK_POLICY = "first"


# ============================================================
# HELPERS
# ============================================================

def find_existing_pca_file():
    for path in PCA_INPUT_CANDIDATES:
        if path.exists():
            return path
    return None


def identify_metadata_columns(df):
    expected = [
        "participant_id",
        "sample_id",
        "week_num",
        "visit_num",
        "diagnosis",
        "metadata_column",
        "mgx_column_x",
        "mgx_column_y",
    ]

    return [c for c in expected if c in df.columns]


def clean_numeric_features(df, metadata_columns):
    """
    Select numeric microbiome features while excluding metadata.
    """
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    feature_columns = [
        c for c in numeric_columns
        if c not in metadata_columns
    ]

    # Remove columns that are entirely missing
    feature_columns = [
        c for c in feature_columns
        if not df[c].isna().all()
    ]

    # Replace remaining missing values with zero.
    # This is appropriate for sparse abundance-style microbiome tables.
    df_features = df[feature_columns].fillna(0.0)

    return df_features, feature_columns


def select_top_variable_features(feature_df, top_n):
    """
    Select most variable microbiome features.
    """
    variances = feature_df.var(axis=0)

    variances = variances.replace([np.inf, -np.inf], np.nan).dropna()

    variances = variances.sort_values(ascending=False)

    selected = variances.head(
        min(top_n, len(variances))
    ).index.tolist()

    return selected, variances


def normalize_for_bray_curtis(feature_df):
    """
    Convert abundance vectors to relative abundance per sample.

    Bray-Curtis is then calculated on compositional profiles.
    """
    row_sums = feature_df.sum(axis=1)

    # Avoid division by zero
    row_sums = row_sums.replace(0, np.nan)

    relative = feature_df.div(row_sums, axis=0)

    relative = relative.fillna(0.0)

    return relative


def calculate_pca_from_features(feature_df):
    """
    Fallback PCA calculation if no existing PCA coordinates are available.
    """
    pca = PCA(n_components=2)

    coordinates = pca.fit_transform(feature_df)

    explained = pca.explained_variance_ratio_

    return coordinates, explained


def load_or_create_pca(
    df,
    feature_df,
    metadata_columns,
):
    """
    Prefer an existing PCA coordinate file.

    If unavailable, calculate PCA as fallback.
    """

    pca_path = find_existing_pca_file()

    required_columns = [
        "participant_id",
        "sample_id",
        "week_num",
        "diagnosis",
        "PC1",
        "PC2",
    ]

    if pca_path is not None:

        print()
        print("Existing PCA coordinates found:")
        print(pca_path)

        pca_df = pd.read_csv(pca_path)

        missing = [
            c for c in required_columns
            if c not in pca_df.columns
        ]

        if missing:
            warnings.warn(
                "Existing PCA file is missing columns: "
                + str(missing)
                + ". Recomputing PCA."
            )
        else:

            # Keep only expected columns
            pca_df = pca_df[required_columns].copy()

            # Check sample uniqueness
            duplicate_samples = (
                pca_df["sample_id"]
                .duplicated()
                .sum()
            )

            if duplicate_samples > 0:
                warnings.warn(
                    f"PCA file contains {duplicate_samples} "
                    "duplicate sample_id values."
                )

            # Verify overlap
            source_samples = set(df["sample_id"])
            pca_samples = set(pca_df["sample_id"])

            overlap = source_samples.intersection(pca_samples)

            print(
                f"PCA sample overlap: "
                f"{len(overlap)} / {len(source_samples)}"
            )

            if len(overlap) == len(source_samples):

                print("Using existing PCA coordinates.")

                return pca_df, None

    # --------------------------------------------------------
    # FALLBACK PCA
    # --------------------------------------------------------

    print()
    print("No valid existing PCA coordinates found.")
    print("Calculating PCA from microbiome features...")

    # Use top variable features
    selected_features, variances = select_top_variable_features(
        feature_df,
        TOP_N_FEATURES,
    )

    X = feature_df[selected_features].values

    coordinates, explained = calculate_pca_from_features(X)

    pca_df = df[
        [
            "participant_id",
            "sample_id",
            "week_num",
            "diagnosis",
        ]
    ].copy()

    pca_df["PC1"] = coordinates[:, 0]
    pca_df["PC2"] = coordinates[:, 1]

    pca_path = PCA_DIR / "pca_coordinates.csv"

    pca_df.to_csv(
        pca_path,
        index=False,
    )

    print(f"Saved PCA coordinates: {pca_path}")

    return pca_df, explained


def plot_pca_all_samples(pca_df):
    plt.figure(figsize=(14, 10))

    diagnoses = sorted(
        pca_df["diagnosis"].dropna().unique()
    )

    for diagnosis in diagnoses:

        subset = pca_df[
            pca_df["diagnosis"] == diagnosis
        ]

        plt.scatter(
            subset["PC1"],
            subset["PC2"],
            label=diagnosis,
            alpha=0.75,
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("IBDMDB MGX microbiome PCA")
    plt.legend()
    plt.tight_layout()

    output = PCA_DIR / "pca_all_samples.png"

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved plot: {output}")


def plot_individual_trajectories(
    pca_df,
    trajectory_patients,
):
    plt.figure(figsize=(14, 10))

    for patient_id in trajectory_patients:

        patient = pca_df[
            pca_df["participant_id"] == patient_id
        ].sort_values("week_num")

        if len(patient) < 2:
            continue

        plt.plot(
            patient["PC1"],
            patient["PC2"],
            marker="o",
            alpha=0.35,
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(
        "Individual longitudinal microbiome trajectories"
    )

    plt.tight_layout()

    output = PCA_DIR / "pca_individual_trajectories.png"

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved plot: {output}")


def plot_patient_trajectory(
    pca_df,
    patient_id,
):
    patient = pca_df[
        pca_df["participant_id"] == patient_id
    ].sort_values("week_num")

    if len(patient) < 2:
        return

    plt.figure(figsize=(9, 7))

    plt.plot(
        patient["PC1"],
        patient["PC2"],
        marker="o",
    )

    for _, row in patient.iterrows():

        plt.annotate(
            f"w{row['week_num']}",
            (
                row["PC1"],
                row["PC2"],
            ),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )

    diagnosis = patient["diagnosis"].iloc[0]

    plt.xlabel("PC1")
    plt.ylabel("PC2")

    plt.title(
        f"Microbiome trajectory: "
        f"{patient_id} ({diagnosis})"
    )

    plt.tight_layout()

    output = (
        TRAJECTORY_DIR
        / f"trajectory_{patient_id}.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved plot: {output}")


def plot_distance_distribution(distance_df):

    plt.figure(figsize=(12, 7))

    plt.hist(
        distance_df["bray_curtis_distance"],
        bins=25,
    )

    plt.xlabel(
        "Bray-Curtis distance between consecutive samples"
    )

    plt.ylabel("Number of transitions")

    plt.title(
        "Within-patient longitudinal microbiome change"
    )

    plt.tight_layout()

    output = (
        DISTANCE_DIR
        / "longitudinal_distance_distribution.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved plot: {output}")


def plot_distance_vs_time_gap(distance_df):

    if distance_df.empty:
        return

    plt.figure(figsize=(10, 7))

    plt.scatter(
        distance_df["time_gap_weeks"],
        distance_df["bray_curtis_distance"],
        alpha=0.7,
    )

    plt.xlabel("Time gap between samples (weeks)")
    plt.ylabel("Bray-Curtis distance")

    plt.title(
        "Microbiome change vs. time between samples"
    )

    plt.tight_layout()

    output = (
        DISTANCE_DIR
        / "distance_vs_time_gap.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved plot: {output}")


def calculate_longitudinal_distances(
    df,
    relative_features,
):
    """
    Calculate Bray-Curtis distance between consecutive
    samples for each patient.

    Duplicate patient-week samples are excluded from
    transition analysis using DUPLICATE_WEEK_POLICY.
    """

    work = df[
        [
            "participant_id",
            "sample_id",
            "week_num",
            "diagnosis",
        ]
    ].copy()

    feature_data = relative_features.copy()

    work = work.reset_index(drop=True)
    feature_data = feature_data.reset_index(drop=True)

    combined = pd.concat(
        [
            work,
            feature_data,
        ],
        axis=1,
    )

    # --------------------------------------------------------
    # Remove duplicate patient-week combinations
    # --------------------------------------------------------

    duplicate_counts = (
        combined
        .groupby(
            ["participant_id", "week_num"],
            dropna=False,
        )
        .size()
        .reset_index(name="n_samples")
    )

    duplicates = duplicate_counts[
        duplicate_counts["n_samples"] > 1
    ]

    if not duplicates.empty:

        print()
        print(
            "WARNING: patient-week combinations "
            "with more than one sample:"
        )

        print(
            duplicates.to_string(index=False)
        )

        duplicate_path = (
            DISTANCE_DIR
            / "duplicate_patient_week_samples.csv"
        )

        duplicates.to_csv(
            duplicate_path,
            index=False,
        )

        print(
            f"Saved duplicate report: "
            f"{duplicate_path}"
        )

    if DUPLICATE_WEEK_POLICY == "first":

        combined = combined.sort_values(
            [
                "participant_id",
                "week_num",
                "sample_id",
            ]
        )

        combined = combined.drop_duplicates(
            subset=[
                "participant_id",
                "week_num",
            ],
            keep="first",
        )

    feature_columns = relative_features.columns.tolist()

    transitions = []

    for patient_id, patient in combined.groupby(
        "participant_id"
    ):

        patient = patient.sort_values(
            "week_num"
        )

        if len(patient) < 2:
            continue

        for i in range(1, len(patient)):

            previous = patient.iloc[i - 1]
            current = patient.iloc[i]

            previous_vector = previous[
                feature_columns
            ].astype(float).values

            current_vector = current[
                feature_columns
            ].astype(float).values

            distance = braycurtis(
                previous_vector,
                current_vector,
            )

            transitions.append(
                {
                    "participant_id": patient_id,

                    "previous_sample_id":
                        previous["sample_id"],

                    "current_sample_id":
                        current["sample_id"],

                    "previous_week":
                        previous["week_num"],

                    "current_week":
                        current["week_num"],

                    "time_gap_weeks":
                        current["week_num"]
                        - previous["week_num"],

                    "diagnosis":
                        current["diagnosis"],

                    "bray_curtis_distance":
                        distance,
                }
            )

    return pd.DataFrame(transitions)


def create_patient_distance_summary(distance_df):

    if distance_df.empty:
        return pd.DataFrame()

    summary = (
        distance_df
        .groupby("participant_id")
        ["bray_curtis_distance"]
        .agg(
            n_transitions="count",
            mean_distance="mean",
            median_distance="median",
            max_distance="max",
            std_distance="std",
        )
        .sort_values(
            "mean_distance",
            ascending=False,
        )
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("07 - LONGITUDINAL MICROBIOME EDA")
    print("=" * 70)

    print()
    print(f"Input file: {INPUT_FILE}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}"
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    print(f"Shape: {df.shape}")

    print()
    print("Columns:")
    print(df.columns.tolist())

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata_columns = identify_metadata_columns(df)

    print()
    print("Metadata columns:")
    for column in metadata_columns:
        print(column)

    required = [
        "participant_id",
        "sample_id",
        "week_num",
        "diagnosis",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # BASIC SUMMARY
    # --------------------------------------------------------

    print()
    print(
        f"Unique patients: "
        f"{df['participant_id'].nunique()}"
    )

    print(
        f"Unique samples: "
        f"{df['sample_id'].nunique()}"
    )

    print(
        f"Unique weeks: "
        f"{df['week_num'].nunique()}"
    )

    print()
    print("Diagnosis:")
    print(
        df["diagnosis"]
        .value_counts()
    )

    # --------------------------------------------------------
    # PATIENT LONGITUDINAL SUMMARY
    # --------------------------------------------------------

    patient_summary = (
        df.groupby("participant_id")
        .agg(
            n_samples=("sample_id", "nunique"),
            n_weeks=("week_num", "nunique"),
            first_week=("week_num", "min"),
            last_week=("week_num", "max"),
        )
    )

    patient_summary["duration_weeks"] = (
        patient_summary["last_week"]
        - patient_summary["first_week"]
    )

    patient_summary = patient_summary.sort_values(
        [
            "n_samples",
            "duration_weeks",
        ],
        ascending=False,
    )

    print()
    print("Patient longitudinal summary:")
    print(patient_summary.to_string())

    patient_summary.to_csv(
        SUMMARY_DIR
        / "patient_longitudinal_summary.csv"
    )

    # --------------------------------------------------------
    # TIMEPOINT COUNTS
    # --------------------------------------------------------

    n_ge_2 = (
        patient_summary["n_weeks"] >= 2
    ).sum()

    n_ge_3 = (
        patient_summary["n_weeks"] >= 3
    ).sum()

    n_ge_4 = (
        patient_summary["n_weeks"] >= 4
    ).sum()

    n_ge_5 = (
        patient_summary["n_weeks"] >= 5
    ).sum()

    n_ge_6 = (
        patient_summary["n_weeks"] >= 6
    ).sum()

    print()
    print(
        f"Patients with >= 2 timepoints: "
        f"{n_ge_2}"
    )

    print(
        f"Patients with >= 3 timepoints: "
        f"{n_ge_3}"
    )

    print(
        f"Patients with >= 4 timepoints: "
        f"{n_ge_4}"
    )

    print(
        f"Patients with >= 5 timepoints: "
        f"{n_ge_5}"
    )

    print(
        f"Patients with >= 6 timepoints: "
        f"{n_ge_6}"
    )

    # --------------------------------------------------------
    # TRAJECTORY PATIENTS
    # --------------------------------------------------------

    trajectory_patients = patient_summary[
        patient_summary["n_weeks"]
        >= MIN_TIMEPOINTS_FOR_TRAJECTORY
    ].index.tolist()

    trajectory_df = (
        df[
            df["participant_id"]
            .isin(trajectory_patients)
        ]
        .copy()
        .sort_values(
            [
                "participant_id",
                "week_num",
            ]
        )
    )

    print()
    print(
        "Patients selected for trajectory analysis "
        f"(>= {MIN_TIMEPOINTS_FOR_TRAJECTORY} "
        "timepoints): "
        f"{len(trajectory_patients)}"
    )

    print(
        "Samples belonging to trajectory patients: "
        f"{len(trajectory_df)}"
    )

    trajectory_df.to_csv(
        SUMMARY_DIR
        / "trajectory_patients.csv",
        index=False,
    )

    # --------------------------------------------------------
    # DUPLICATE PATIENT-WEEK CHECK
    # --------------------------------------------------------

    duplicate_patient_week = (
        df.groupby(
            [
                "participant_id",
                "week_num",
            ]
        )
        .size()
        .reset_index(name="n_samples")
    )

    duplicate_patient_week = duplicate_patient_week[
        duplicate_patient_week["n_samples"] > 1
    ]

    if not duplicate_patient_week.empty:

        print()
        print(
            "WARNING: patient-week combinations "
            "with more than one sample:"
        )

        print(
            duplicate_patient_week.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # MICROBIOME FEATURES
    # --------------------------------------------------------

    feature_df, feature_columns = (
        clean_numeric_features(
            df,
            metadata_columns,
        )
    )

    print()
    print(
        f"Numeric microbiome features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Feature matrix: "
        f"{feature_df.shape}"
    )

    # --------------------------------------------------------
    # TOP VARIABLE FEATURES
    # --------------------------------------------------------

    selected_features, variances = (
        select_top_variable_features(
            feature_df,
            TOP_N_FEATURES,
        )
    )

    print()
    print(
        f"Using top {len(selected_features)} "
        "most variable features."
    )

    print()
    print("Top 20 variable features:")

    for feature in variances.head(20).index:

        print(
            f"{feature}: "
            f"variance={variances.loc[feature]:.6f}"
        )

    pd.DataFrame(
        {
            "feature": variances.index,
            "variance": variances.values,
        }
    ).to_csv(
        SUMMARY_DIR
        / "feature_variance_ranking.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "feature": selected_features,
        }
    ).to_csv(
        SUMMARY_DIR
        / "selected_top_variable_features.csv",
        index=False,
    )

    # --------------------------------------------------------
    # NORMALIZE FOR BRAY-CURTIS
    # --------------------------------------------------------

    selected_feature_df = (
        feature_df[selected_features]
        .copy()
    )

    relative_abundance = normalize_for_bray_curtis(
        selected_feature_df
    )

    # --------------------------------------------------------
    # LONGITUDINAL DISTANCES
    # --------------------------------------------------------

    distance_df = calculate_longitudinal_distances(
        df,
        relative_abundance,
    )

    print()
    print(
        f"Longitudinal transitions calculated: "
        f"{len(distance_df)}"
    )

    if not distance_df.empty:

        print()
        print("Distance summary:")

        print(
            distance_df[
                "bray_curtis_distance"
            ].describe()
        )

        distance_df.to_csv(
            DISTANCE_DIR
            / "longitudinal_distances.csv",
            index=False,
        )

        # Patient-level summary
        patient_distance_summary = (
            create_patient_distance_summary(
                distance_df
            )
        )

        print()
        print(
            patient_distance_summary.to_string()
        )

        patient_distance_summary.to_csv(
            DISTANCE_DIR
            / "patient_distance_summary.csv"
        )

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------

    pca_df, explained = load_or_create_pca(
        df,
        selected_feature_df,
        metadata_columns,
    )

    # Save a standardized copy
    pca_df.to_csv(
        PCA_DIR / "pca_coordinates.csv",
        index=False,
    )

    if explained is not None:

        print()
        print(
            f"PC1 explained variance: "
            f"{explained[0]:.4f}"
        )

        print(
            f"PC2 explained variance: "
            f"{explained[1]:.4f}"
        )

        print(
            f"Total PC1+PC2: "
            f"{explained[:2].sum():.4f}"
        )

    # --------------------------------------------------------
    # PCA PLOTS
    # --------------------------------------------------------

    plot_pca_all_samples(
        pca_df
    )

    plot_individual_trajectories(
        pca_df,
        trajectory_patients,
    )

    # --------------------------------------------------------
    # EXAMPLE PATIENTS
    # --------------------------------------------------------

    # Choose patients with the most timepoints.
    example_patients = (
        patient_summary[
            patient_summary.index.isin(
                trajectory_patients
            )
        ]
        .sort_values(
            [
                "n_weeks",
                "duration_weeks",
            ],
            ascending=False,
        )
        .head(6)
        .index
        .tolist()
    )

    print()
    print(
        f"Example patients: "
        f"{example_patients}"
    )

    for patient_id in example_patients:

        plot_patient_trajectory(
            pca_df,
            patient_id,
        )

    # --------------------------------------------------------
    # DISTANCE PLOTS
    # --------------------------------------------------------

    if not distance_df.empty:

        plot_distance_distribution(
            distance_df
        )

        plot_distance_vs_time_gap(
            distance_df
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            {
                "total_samples":
                    df["sample_id"].nunique(),

                "total_patients":
                    df["participant_id"].nunique(),

                "total_features":
                    len(feature_columns),

                "patients_ge_2_timepoints":
                    n_ge_2,

                "patients_ge_3_timepoints":
                    n_ge_3,

                "patients_ge_4_timepoints":
                    n_ge_4,

                "patients_ge_5_timepoints":
                    n_ge_5,

                "patients_ge_6_timepoints":
                    n_ge_6,

                "trajectory_patients":
                    len(trajectory_patients),

                "longitudinal_transitions":
                    len(distance_df),
            }
        ]
    )

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    print()
    print(summary.to_string(index=False))

    print()
    print("All outputs saved to:")
    print(OUTPUT_DIR)

    print()
    print("=" * 70)
    print("07 - LONGITUDINAL MICROBIOME EDA COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()