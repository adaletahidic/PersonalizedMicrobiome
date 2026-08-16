"""
09_population_vs_personal_comparison.py

Goal
----
Compare two reference strategies for longitudinal microbiome analysis:

1. Population reference:
   A reference microbiome profile computed from the population.

2. Personal reference:
   A temporally causal reference computed only from observations
   available BEFORE the current observation for the same patient.

Main research question
----------------------
Does a patient-specific historical reference better capture/predict
future microbiome trajectory shifts than a population-level reference?

Important
---------
This script does NOT claim to predict clinical IBD flare.

The current longitudinal dataset contains microbiome observations,
participant IDs, weeks and diagnosis, but no explicit future flare label.

Therefore the current endpoint is:

    FUTURE_MICROBIOME_SHIFT

defined as the Bray-Curtis distance between the current observation
and the patient's NEXT available observation.

This is a methodological evaluation of trajectory prediction.

Evaluation is temporally causal:
current features/reference -> future microbiome shift.

Patient identity is preserved throughout the analysis.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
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
    / "population_vs_personal"
)

PLOT_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "population_vs_personal"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N_FEATURES = 100


# ============================================================
# HELPERS
# ============================================================

def safe_bray_curtis(a, b):
    """
    Bray-Curtis distance with protection against zero vectors.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if np.all(a == 0) and np.all(b == 0):
        return 0.0

    return float(braycurtis(a, b))


def normalize_profile(x):
    """
    Convert abundance profile to relative abundance.

    This makes Bray-Curtis comparisons less sensitive to
    total sequencing depth.
    """
    x = np.asarray(x, dtype=float)

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    total = x.sum()

    if total <= 0:
        return x

    return x / total


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 09 - POPULATION VS PERSONAL REFERENCE")
print("=" * 70)

print(f"\nInput file: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"Shape: {df.shape}")

required_columns = [
    "participant_id",
    "sample_id",
    "week_num",
    "diagnosis",
]

missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# SORT TEMPORALLY
# ============================================================

df = df.sort_values(
    ["participant_id", "week_num"]
).reset_index(drop=True)


# ============================================================
# IDENTIFY MICROBIOME FEATURES
# ============================================================

metadata_columns = {
    "participant_id",
    "sample_id",
    "week_num",
    "diagnosis",
    "site",
    "subject",
    "timepoint",
    "date",
}

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

feature_columns = [
    c for c in numeric_columns
    if c not in metadata_columns
]

print(f"\nNumeric microbiome features: {len(feature_columns)}")

if len(feature_columns) == 0:
    raise ValueError("No numeric microbiome features found.")


# ============================================================
# SELECT TOP VARIABLE FEATURES
# ============================================================

variances = df[feature_columns].var(
    axis=0,
    numeric_only=True
)

top_features = (
    variances
    .sort_values(ascending=False)
    .head(TOP_N_FEATURES)
    .index
    .tolist()
)

print(
    f"Using top {len(top_features)} most variable features."
)

print("\nTop 10 features:")

for feature in top_features[:10]:
    print(
        f"{feature}: "
        f"variance={variances[feature]:.6f}"
    )


# ============================================================
# BUILD FEATURE MATRIX
# ============================================================

X = (
    df[top_features]
    .fillna(0.0)
    .values
)

# Relative abundance representation
X = np.vstack([
    normalize_profile(row)
    for row in X
])


# ============================================================
# POPULATION REFERENCE
# ============================================================

print("\nBuilding population reference...")

population_reference = X.mean(axis=0)

population_reference = normalize_profile(
    population_reference
)

print("Population reference created.")


# ============================================================
# PERSONAL REFERENCE
# ============================================================

print("\nBuilding temporally causal personal references...")

personal_references = {}
personal_reference_available = []

for patient_id, group in df.groupby("participant_id"):

    indices = group.index.tolist()

    patient_history = []

    for idx in indices:

        if len(patient_history) == 0:

            personal_references[idx] = None
            personal_reference_available.append(False)

        else:

            reference = X[patient_history].mean(axis=0)

            reference = normalize_profile(reference)

            personal_references[idx] = reference

            personal_reference_available.append(True)

        patient_history.append(idx)


# ============================================================
# CALCULATE CURRENT DEVIATION
# ============================================================

population_distances = []
personal_distances = []

for idx in range(len(df)):

    current = X[idx]

    population_distance = safe_bray_curtis(
        current,
        population_reference
    )

    population_distances.append(
        population_distance
    )

    personal_reference = personal_references.get(idx)

    if personal_reference is None:

        personal_distances.append(np.nan)

    else:

        personal_distances.append(
            safe_bray_curtis(
                current,
                personal_reference
            )
        )


df["population_distance"] = population_distances

df["personal_distance"] = personal_distances

df["personal_reference_available"] = (
    df["personal_distance"].notna()
)


# ============================================================
# FUTURE SHIFT
# ============================================================

print("\nCalculating future microbiome shifts...")

future_shift = []
next_sample_id = []
next_week = []

for patient_id, group in df.groupby(
    "participant_id",
    sort=False
):

    indices = group.index.tolist()

    for position, idx in enumerate(indices):

        if position == len(indices) - 1:

            future_shift.append(np.nan)
            next_sample_id.append(None)
            next_week.append(np.nan)

        else:

            next_idx = indices[position + 1]

            shift = safe_bray_curtis(
                X[idx],
                X[next_idx]
            )

            future_shift.append(shift)

            next_sample_id.append(
                df.loc[next_idx, "sample_id"]
            )

            next_week.append(
                df.loc[next_idx, "week_num"]
            )


# Because groupby iteration follows the sorted dataframe,
# the values above are generated in dataframe order.
df["future_microbiome_shift"] = future_shift

df["next_sample_id"] = next_sample_id

df["next_week"] = next_week


# ============================================================
# REMOVE OBSERVATIONS WITHOUT FUTURE TARGET
# ============================================================

evaluation_df = df[
    df["future_microbiome_shift"].notna()
].copy()

print(
    "\nObservations with future target:",
    len(evaluation_df)
)

print(
    "Patients represented:",
    evaluation_df["participant_id"].nunique()
)


# ============================================================
# ONLY PERSONAL-REFERENCE OBSERVATIONS
# ============================================================

personal_eval = evaluation_df[
    evaluation_df["personal_reference_available"]
].copy()

print(
    "Observations with personal reference:",
    len(personal_eval)
)


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION WITH FUTURE MICROBIOME SHIFT")
print("=" * 70)


def correlation_report(
    data,
    predictor,
    target
):

    subset = data[
        [predictor, target]
    ].dropna()

    rho, p_value = spearmanr(
        subset[predictor],
        subset[target]
    )

    return {
        "predictor": predictor,
        "n": len(subset),
        "spearman_rho": rho,
        "p_value": p_value,
    }


population_corr = correlation_report(
    evaluation_df,
    "population_distance",
    "future_microbiome_shift",
)

personal_corr = correlation_report(
    personal_eval,
    "personal_distance",
    "future_microbiome_shift",
)

print(
    "\nPopulation reference:"
)

print(population_corr)

print(
    "\nPersonal reference:"
)

print(personal_corr)


# ============================================================
# REGRESSION PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION PERFORMANCE")
print("=" * 70)


def evaluate_predictor(
    data,
    predictor,
    target
):

    subset = data[
        [predictor, target]
    ].dropna()

    X_pred = subset[[predictor]].values
    y = subset[target].values

    model = LinearRegression()

    model.fit(
        X_pred,
        y
    )

    prediction = model.predict(
        X_pred
    )

    mae = mean_absolute_error(
        y,
        prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            prediction
        )
    )

    return {
        "predictor": predictor,
        "n": len(subset),
        "mae": mae,
        "rmse": rmse,
        "r2": model.score(
            X_pred,
            y
        ),
    }


population_performance = evaluate_predictor(
    evaluation_df,
    "population_distance",
    "future_microbiome_shift",
)

personal_performance = evaluate_predictor(
    personal_eval,
    "personal_distance",
    "future_microbiome_shift",
)

print("\nPopulation:")
print(population_performance)

print("\nPersonal:")
print(personal_performance)


# ============================================================
# PATIENT-LEVEL PAIRED COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("PATIENT-LEVEL COMPARISON")
print("=" * 70)


patient_summary = (
    personal_eval
    .groupby("participant_id")
    .agg(
        n_observations=(
            "future_microbiome_shift",
            "count",
        ),

        mean_personal_distance=(
            "personal_distance",
            "mean",
        ),

        mean_population_distance=(
            "population_distance",
            "mean",
        ),

        mean_future_shift=(
            "future_microbiome_shift",
            "mean",
        ),
    )
    .reset_index()
)

patient_summary[
    "personal_minus_population"
] = (
    patient_summary["mean_personal_distance"]
    -
    patient_summary["mean_population_distance"]
)

patient_summary.to_csv(
    OUTPUT_DIR
    / "patient_level_comparison.csv",
    index=False
)


# ============================================================
# SAVE OBSERVATION-LEVEL DATA
# ============================================================

output_columns = [
    "participant_id",
    "sample_id",
    "week_num",
    "diagnosis",
    "next_sample_id",
    "next_week",
    "population_distance",
    "personal_distance",
    "personal_reference_available",
    "future_microbiome_shift",
]

evaluation_df[
    output_columns
].to_csv(
    OUTPUT_DIR
    / "population_vs_personal_observations.csv",
    index=False
)


# ============================================================
# SAVE PERFORMANCE SUMMARY
# ============================================================

performance_df = pd.DataFrame([
    {
        **population_corr,
        **{
            f"performance_{k}": v
            for k, v in population_performance.items()
            if k != "predictor"
        },
        "reference_type": "population",
    },

    {
        **personal_corr,
        **{
            f"performance_{k}": v
            for k, v in personal_performance.items()
            if k != "predictor"
        },
        "reference_type": "personal",
    },
])

performance_df.to_csv(
    OUTPUT_DIR
    / "reference_performance_summary.csv",
    index=False
)


# ============================================================
# PLOT 1
# POPULATION VS PERSONAL PREDICTOR
# ============================================================

plt.figure(figsize=(10, 7))

plt.scatter(
    personal_eval["personal_distance"],
    personal_eval["future_microbiome_shift"],
    alpha=0.65,
    label="Personal reference",
)

plt.scatter(
    personal_eval["population_distance"],
    personal_eval["future_microbiome_shift"],
    alpha=0.65,
    label="Population reference",
)

plt.xlabel(
    "Current distance to reference"
)

plt.ylabel(
    "Future microbiome shift"
)

plt.title(
    "Reference Distance vs Future Microbiome Shift"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "reference_vs_future_shift.png",
    dpi=200
)

plt.close()


# ============================================================
# PLOT 2
# PATIENT-LEVEL COMPARISON
# ============================================================

plt.figure(figsize=(10, 7))

x = np.arange(
    len(patient_summary)
)

plt.scatter(
    patient_summary["mean_population_distance"],
    patient_summary["mean_personal_distance"],
    alpha=0.7
)

min_value = min(
    patient_summary["mean_population_distance"].min(),
    patient_summary["mean_personal_distance"].min()
)

max_value = max(
    patient_summary["mean_population_distance"].max(),
    patient_summary["mean_personal_distance"].max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel(
    "Mean population-reference distance"
)

plt.ylabel(
    "Mean personal-reference distance"
)

plt.title(
    "Patient-Level Population vs Personal Reference"
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "patient_level_population_vs_personal.png",
    dpi=200
)

plt.close()

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print("\nPopulation reference:")
print(
    f"  Spearman rho = "
    f"{population_corr['spearman_rho']:.4f}"
)
print(
    f"  p-value = "
    f"{population_corr['p_value']:.6g}"
)
print(
    f"  MAE = "
    f"{population_performance['mae']:.4f}"
)
print(
    f"  RMSE = "
    f"{population_performance['rmse']:.4f}"
)
print(
    f"  R² = "
    f"{population_performance['r2']:.4f}"
)

print("\nPersonal reference:")
print(
    f"  Spearman rho = "
    f"{personal_corr['spearman_rho']:.4f}"
)
print(
    f"  p-value = "
    f"{personal_corr['p_value']:.6g}"
)
print(
    f"  MAE = "
    f"{personal_performance['mae']:.4f}"
)
print(
    f"  RMSE = "
    f"{personal_performance['rmse']:.4f}"
)
print(
    f"  R² = "
    f"{personal_performance['r2']:.4f}"
)

print("\nSaved:")
print(
    OUTPUT_DIR
    / "population_vs_personal_observations.csv"
)

print(
    OUTPUT_DIR
    / "patient_level_comparison.csv"
)

print(
    OUTPUT_DIR
    / "reference_performance_summary.csv"
)

print(
    PLOT_DIR
    / "reference_vs_future_shift.png"
)

print(
    PLOT_DIR
    / "patient_level_population_vs_personal.png"
)

print("\nSTEP 09 COMPLETE.")