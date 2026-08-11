"""
STEP 8 - PERSONAL REFERENCE ANALYSIS

Purpose
-------
Build patient-specific microbiome references from longitudinal MGX data
and quantify how much each subsequent sample deviates from the patient's
own historical microbiome state.

IMPORTANT:
---------
The personal reference is TEMPORALLY CAUSAL.

For a sample at time t:
    reference(t) = mean of previous samples from the same patient

Therefore:
    - current sample is NOT used in its own reference
    - future samples are NOT used
    - this is suitable for prospective prediction experiments

Outputs
-------
longitudinal_output/
    personal_reference/
        personal_reference_distances.csv
        patient_reference_summary.csv
        personal_reference_summary.csv
        reference_analysis_summary.csv

longitudinal_eda_output/
    personal_reference/
        distance_distribution.png
        distance_by_diagnosis.png
        distance_over_time.png
        patient_reference_trajectories.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import braycurtis



# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "longitudinal_output"
    / "ibdmdb_longitudinal_mgx.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "personal_reference"
)

PLOT_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "personal_reference"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# Minimum number of previous samples required to calculate a personal
# reference.
MIN_HISTORY = 1

# Number of most variable microbiome features to use.
# Keep consistent with 07_longitudinal_eda.py.
N_TOP_FEATURES = 100


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 8 - PERSONAL REFERENCE ANALYSIS")
print("=" * 70)

print(f"\nInput file: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"Shape: {df.shape}")


# ============================================================
# BASIC VALIDATION
# ============================================================

required_columns = [
    "participant_id",
    "sample_id",
    "week_num",
    "diagnosis",
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

df["week_num"] = pd.to_numeric(
    df["week_num"],
    errors="coerce"
)

df = df.sort_values(
    ["participant_id", "week_num", "sample_id"]
).reset_index(drop=True)


# ============================================================
# IDENTIFY MICROBIOME FEATURES
# ============================================================

metadata_columns = {
    "participant_id",
    "sample_id",
    "week_num",
    "visit_num",
    "diagnosis",
    "metadata_column",
    "mgx_column_x",
    "mgx_column_y",
}

candidate_features = [
    col
    for col in df.columns
    if col not in metadata_columns
]

numeric_features = []

for col in candidate_features:
    if pd.api.types.is_numeric_dtype(df[col]):
        numeric_features.append(col)

print(f"\nNumeric microbiome features: {len(numeric_features)}")


if len(numeric_features) == 0:
    raise ValueError(
        "No numeric microbiome features found."
    )


# ============================================================
# CLEAN FEATURE MATRIX
# ============================================================

X = df[numeric_features].copy()

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0.0)

print(
    f"Feature matrix: {X.shape}"
)


# ============================================================
# SELECT MOST VARIABLE FEATURES
# ============================================================

variances = X.var(axis=0)

top_features = (
    variances
    .sort_values(ascending=False)
    .head(N_TOP_FEATURES)
    .index
    .tolist()
)

X_top = X[top_features].copy()

print(
    f"\nUsing top {len(top_features)} "
    "most variable features."
)

print("\nTop 10 features:")

for feature in top_features[:10]:
    print(
        f"{feature}: "
        f"variance={variances[feature]:.6f}"
    )


# ============================================================
# HELPER: NORMALIZE PROFILE
# ============================================================

def normalize_profile(values):
    """
    Convert abundance profile into relative abundance.

    This is important for Bray-Curtis comparison when raw
    microbiome abundance/count scales differ between samples.
    """

    values = np.asarray(
        values,
        dtype=float
    )

    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    total = values.sum()

    if total <= 0:
        return np.zeros_like(values)

    return values / total


# ============================================================
# BUILD TEMPORALLY CAUSAL PERSONAL REFERENCES
# ============================================================

print("\nBuilding temporally causal personal references...")

results = []

for patient_id, patient_df in df.groupby(
    "participant_id",
    sort=False
):

    patient_df = (
        patient_df
        .sort_values(
            ["week_num", "sample_id"]
        )
    )

    patient_indices = patient_df.index.tolist()

    history_profiles = []

    history_sample_ids = []

    history_weeks = []

    for position, row_index in enumerate(
        patient_indices
    ):

        row = df.loc[row_index]

        current_profile = normalize_profile(
            X_top.loc[row_index].values
        )

        # ----------------------------------------------------
        # First observation:
        # No historical reference exists.
        # ----------------------------------------------------

        if len(history_profiles) < MIN_HISTORY:

            results.append(
                {
                    "participant_id":
                        row["participant_id"],

                    "sample_id":
                        row["sample_id"],

                    "week_num":
                        row["week_num"],

                    "diagnosis":
                        row["diagnosis"],

                    "reference_available":
                        False,

                    "n_previous_samples":
                        len(history_profiles),

                    "reference_sample_ids":
                        ";".join(
                            history_sample_ids
                        ),

                    "reference_first_week":
                        (
                            min(history_weeks)
                            if history_weeks
                            else np.nan
                        ),

                    "reference_last_week":
                        (
                            max(history_weeks)
                            if history_weeks
                            else np.nan
                        ),

                    "bray_curtis_to_personal_reference":
                        np.nan,
                }
            )

        # ----------------------------------------------------
        # Historical reference exists.
        # IMPORTANT:
        # current sample is NOT included.
        # ----------------------------------------------------

        else:

            reference_profile = np.mean(
                np.vstack(history_profiles),
                axis=0
            )

            reference_profile = normalize_profile(
                reference_profile
            )

            distance = braycurtis(
                current_profile,
                reference_profile
            )

            results.append(
                {
                    "participant_id":
                        row["participant_id"],

                    "sample_id":
                        row["sample_id"],

                    "week_num":
                        row["week_num"],

                    "diagnosis":
                        row["diagnosis"],

                    "reference_available":
                        True,

                    "n_previous_samples":
                        len(history_profiles),

                    "reference_sample_ids":
                        ";".join(
                            history_sample_ids
                        ),

                    "reference_first_week":
                        min(history_weeks),

                    "reference_last_week":
                        max(history_weeks),

                    "bray_curtis_to_personal_reference":
                        distance,
                }
            )

        # ----------------------------------------------------
        # Add CURRENT sample to history only AFTER
        # calculating its distance.
        # ----------------------------------------------------

        history_profiles.append(
            current_profile
        )

        history_sample_ids.append(
            str(row["sample_id"])
        )

        history_weeks.append(
            row["week_num"]
        )


personal_reference_df = pd.DataFrame(
    results
)


# ============================================================
# SUMMARY
# ============================================================

print(
    "\nPersonal-reference observations:"
)

print(
    personal_reference_df[
        "reference_available"
    ].value_counts()
)

n_reference_observations = (
    personal_reference_df[
        "reference_available"
    ]
    .sum()
)

print(
    "\nObservations with personal reference:",
    n_reference_observations
)


# ============================================================
# DISTANCE SUMMARY
# ============================================================

valid_distances = (
    personal_reference_df[
        "bray_curtis_to_personal_reference"
    ]
    .dropna()
)

print(
    "\nPersonal reference distance summary:"
)

print(
    valid_distances.describe()
)


# ============================================================
# PATIENT-LEVEL SUMMARY
# ============================================================

patient_summary = (
    personal_reference_df
    .groupby("participant_id")
    .agg(
        n_samples=(
            "sample_id",
            "count"
        ),

        n_reference_observations=(
            "reference_available",
            "sum"
        ),

        mean_personal_distance=(
            "bray_curtis_to_personal_reference",
            "mean"
        ),

        median_personal_distance=(
            "bray_curtis_to_personal_reference",
            "median"
        ),

        max_personal_distance=(
            "bray_curtis_to_personal_reference",
            "max"
        ),

        std_personal_distance=(
            "bray_curtis_to_personal_reference",
            "std"
        ),
    )
    .reset_index()
)

# Add diagnosis per patient
patient_diagnosis = (
    df[
        [
            "participant_id",
            "diagnosis",
        ]
    ]
    .drop_duplicates(
        "participant_id"
    )
)

patient_summary = patient_summary.merge(
    patient_diagnosis,
    on="participant_id",
    how="left",
)


# ============================================================
# DIAGNOSIS SUMMARY
# ============================================================

diagnosis_summary = (
    personal_reference_df[
        personal_reference_df[
            "reference_available"
        ]
    ]
    .groupby("diagnosis")
    .agg(
        n_observations=(
            "bray_curtis_to_personal_reference",
            "count"
        ),

        mean_distance=(
            "bray_curtis_to_personal_reference",
            "mean"
        ),

        median_distance=(
            "bray_curtis_to_personal_reference",
            "median"
        ),

        std_distance=(
            "bray_curtis_to_personal_reference",
            "std"
        ),

        max_distance=(
            "bray_curtis_to_personal_reference",
            "max"
        ),
    )
    .reset_index()
)


# ============================================================
# OVERALL ANALYSIS SUMMARY
# ============================================================

analysis_summary = pd.DataFrame(
    [
        {
            "total_samples":
                len(df),

            "total_patients":
                df[
                    "participant_id"
                ].nunique(),

            "total_features":
                len(numeric_features),

            "features_used":
                len(top_features),

            "observations_with_reference":
                int(
                    n_reference_observations
                ),

            "mean_personal_distance":
                valid_distances.mean(),

            "median_personal_distance":
                valid_distances.median(),

            "std_personal_distance":
                valid_distances.std(),

            "max_personal_distance":
                valid_distances.max(),
        }
    ]
)


# ============================================================
# SAVE DATA
# ============================================================

distance_file = (
    OUTPUT_DIR
    / "personal_reference_distances.csv"
)

patient_file = (
    OUTPUT_DIR
    / "patient_reference_summary.csv"
)

diagnosis_file = (
    OUTPUT_DIR
    / "personal_reference_summary.csv"
)

summary_file = (
    OUTPUT_DIR
    / "reference_analysis_summary.csv"
)

personal_reference_df.to_csv(
    distance_file,
    index=False
)

patient_summary.to_csv(
    patient_file,
    index=False
)

diagnosis_summary.to_csv(
    diagnosis_file,
    index=False
)

analysis_summary.to_csv(
    summary_file,
    index=False
)

print("\nSaved:")
print(distance_file)
print(patient_file)
print(diagnosis_file)
print(summary_file)


# ============================================================
# PLOT 1 - DISTANCE DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    valid_distances,
    bins=30
)

plt.xlabel(
    "Bray-Curtis distance to personal reference"
)

plt.ylabel(
    "Number of observations"
)

plt.title(
    "Distribution of Personal Microbiome Deviation"
)

plt.tight_layout()

plot_file = (
    PLOT_DIR
    / "distance_distribution.png"
)

plt.savefig(
    plot_file,
    dpi=200
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# PLOT 2 - DISTANCE BY DIAGNOSIS
# ============================================================

plot_df = personal_reference_df[
    personal_reference_df[
        "reference_available"
    ]
].copy()

diagnoses = [
    d
    for d in ["nonIBD", "CD", "UC"]
    if d in plot_df["diagnosis"].unique()
]

data = [
    plot_df.loc[
        plot_df["diagnosis"] == d,
        "bray_curtis_to_personal_reference"
    ].dropna()
    for d in diagnoses
]

plt.figure(figsize=(9, 6))

plt.boxplot(
    data,
    tick_labels=diagnoses
)

plt.xlabel("Diagnosis")

plt.ylabel(
    "Bray-Curtis distance to personal reference"
)

plt.title(
    "Personal Microbiome Deviation by Diagnosis"
)

plt.tight_layout()

plot_file = (
    PLOT_DIR
    / "distance_by_diagnosis.png"
)

plt.savefig(
    plot_file,
    dpi=200
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# PLOT 3 - PERSONAL DEVIATION OVER TIME
# ============================================================

plt.figure(figsize=(11, 7))

for patient_id, patient_df in (
    plot_df
    .groupby("participant_id")
):

    patient_df = patient_df.sort_values(
        "week_num"
    )

    plt.plot(
        patient_df["week_num"],
        patient_df[
            "bray_curtis_to_personal_reference"
        ],
        marker="o",
        alpha=0.45,
        linewidth=1
    )

plt.xlabel("Week")

plt.ylabel(
    "Bray-Curtis distance to personal reference"
)

plt.title(
    "Patient-Specific Microbiome Deviation Over Time"
)

plt.tight_layout()

plot_file = (
    PLOT_DIR
    / "distance_over_time.png"
)

plt.savefig(
    plot_file,
    dpi=200
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# PLOT 4 - PATIENT REFERENCE TRAJECTORIES
# ============================================================

# Select patients with at least 3 reference observations
patient_counts = (
    plot_df
    .groupby("participant_id")
    .size()
)

trajectory_patients = (
    patient_counts[
        patient_counts >= 2
    ]
    .sort_values(
        ascending=False
    )
    .head(15)
    .index
)

plt.figure(figsize=(12, 8))

for patient_id in trajectory_patients:

    patient_df = (
        plot_df[
            plot_df["participant_id"]
            == patient_id
        ]
        .sort_values("week_num")
    )

    plt.plot(
        patient_df["week_num"],
        patient_df[
            "bray_curtis_to_personal_reference"
        ],
        marker="o",
        linewidth=1.5,
        label=patient_id
    )

plt.xlabel("Week")

plt.ylabel(
    "Distance to personal reference"
)

plt.title(
    "Examples of Patient-Specific Microbiome Deviation"
)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()

plot_file = (
    PLOT_DIR
    / "patient_reference_trajectories.png"
)

plt.savefig(
    plot_file,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved plot: {plot_file}"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("PERSONAL REFERENCE ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"\nTotal samples: "
    f"{len(df)}"
)

print(
    f"Total patients: "
    f"{df['participant_id'].nunique()}"
)

print(
    f"Microbiome features: "
    f"{len(numeric_features)}"
)

print(
    f"Features used: "
    f"{len(top_features)}"
)

print(
    f"Observations with personal reference: "
    f"{n_reference_observations}"
)

print(
    f"Mean personal distance: "
    f"{valid_distances.mean():.4f}"
)

print(
    f"Median personal distance: "
    f"{valid_distances.median():.4f}"
)

print(
    f"Maximum personal distance: "
    f"{valid_distances.max():.4f}"
)

print(
    "\nAll outputs saved to:"
)

print(
    OUTPUT_DIR
)

print(
    PLOT_DIR
)