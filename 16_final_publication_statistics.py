"""
STEP 16 - FINAL PUBLICATION-READY STATISTICAL ANALYSIS

Purpose
-------
Final statistical analysis for the PersonalizedMicrobiome study.

Primary hypothesis:
    A patient-specific microbiome reference improves prediction of
    future microbiome trajectory shift compared with a population reference.

IMPORTANT
---------
This step DOES NOT train new models.

It uses:
    Step 11 strict patient-held-out OOF predictions
    Step 12 statistical robustness results
    Step 14 sensitivity / robustness results

Primary inferential unit:
    PATIENT

Primary comparison:
    PERSONAL vs POPULATION

Primary models:
    Random Forest
    Gradient Boosting
    SVR
    KNN

MLP is intentionally excluded from the primary publication analysis
because previous steps demonstrated severe numerical instability / failure.

Main outputs:
    1. publication_primary_statistics.csv
    2. publication_effect_sizes.csv
    3. publication_bootstrap_ci.csv
    4. publication_multiple_testing.csv
    5. publication_model_consistency.csv
    6. publication_final_summary.csv
    7. publication_table_main.csv
    8. publication_statistical_report.txt
    9. publication_effect_size_forest.png
    10. publication_model_consistency.png
    11. publication_win_rates.png
    12. publication_pvalues.png

Interpretation
--------------
Negative delta means PERSONAL has lower error than POPULATION.

The analysis reports:
    - patient-level MAE
    - patient-level RMSE
    - paired mean difference
    - median difference
    - 95% patient-level bootstrap CI
    - Wilcoxon signed-rank p-value
    - paired sign-flip permutation p-value
    - Cohen's dz
    - rank-biserial correlation
    - patient win rate
    - FDR-adjusted p-values
    - sensitivity after removal of extreme patients

No statistical superiority is claimed unless the predefined
criteria are satisfied.

Prediction target:
    future microbiome trajectory shift / anomaly behavior

This does NOT establish:
    clinical IBD flare prediction
    diagnosis
    treatment response
    clinical outcome prediction
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    wilcoxon,
    spearmanr,
)

warnings.filterwarnings("ignore")


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(r"C:\Endava\EndevLocal\PersonalizedMicrobiome")

STEP11_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "patient_held_out_validation"
)

STEP12_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "statistical_robustness"
)

STEP14_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "sensitivity_robustness"
)

OUTPUT_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "final_publication_statistics"
)

FIGURE_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "final_publication_statistics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


OOF_FILE = STEP11_DIR / "strict_oof_predictions.csv"

STEP12_STATS_FILE = (
    STEP12_DIR
    / "personal_vs_population_statistical_tests.csv"
)

STEP14_ROBUSTNESS_FILE = (
    STEP14_DIR
    / "step14_model_robustness.csv"
)

STEP14_EXTREME_FILE = (
    STEP14_DIR
    / "step14_extreme_patient_sensitivity.csv"
)


PRIMARY_MODELS = [
    "Random Forest",
    "Gradient Boosting",
    "SVR",
    "KNN",
]

PRIMARY_REFERENCES = [
    "population",
    "personal",
]

N_BOOTSTRAP = 20000
N_PERMUTATION = 20000

RANDOM_SEED = 42

ALPHA = 0.05
FDR_ALPHA = 0.05


# ============================================================================
# HELPERS
# ============================================================================

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def format_p(p):
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def format_num(x, digits=4):
    if pd.isna(x):
        return "NA"
    return f"{x:.{digits}f}"


def cohens_dz(differences):
    """
    Paired standardized effect size.

    delta = Personal - Population

    Negative d_z favors Personal because lower error is better.
    """
    differences = np.asarray(differences, dtype=float)

    differences = differences[np.isfinite(differences)]

    if len(differences) < 2:
        return np.nan

    sd = np.std(differences, ddof=1)

    if sd == 0:
        return np.nan

    return np.mean(differences) / sd


def rank_biserial_from_differences(differences):
    """
    Rank-biserial style effect size based on positive vs negative
    paired differences.

    Negative values favor Personal.

    For continuous paired differences:

        effect = (W_negative - W_positive) / total_rank_sum

    depending on direction convention.

    We explicitly use:
        negative difference = Personal better
    """

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0]

    if len(d) == 0:
        return np.nan

    abs_d = np.abs(d)

    ranks = pd.Series(abs_d).rank(method="average").to_numpy()

    positive_rank_sum = ranks[d > 0].sum()
    negative_rank_sum = ranks[d < 0].sum()

    total = positive_rank_sum + negative_rank_sum

    if total == 0:
        return np.nan

    # Negative => Personal favored
    return (positive_rank_sum - negative_rank_sum) / total


def bootstrap_mean_difference(
    differences,
    n_bootstrap=20000,
    seed=42,
):
    """
    Patient-level paired bootstrap.

    Resamples PATIENT differences rather than observations.
    """

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]

    if len(d) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)

    n = len(d)

    indices = rng.integers(
        low=0,
        high=n,
        size=(n_bootstrap, n),
    )

    bootstrap_means = d[indices].mean(axis=1)

    lower = np.percentile(
        bootstrap_means,
        2.5,
    )

    upper = np.percentile(
        bootstrap_means,
        97.5,
    )

    return (
        float(d.mean()),
        float(lower),
        float(upper),
    )


def sign_flip_permutation(
    differences,
    n_permutations=20000,
    seed=42,
):
    """
    Paired sign-flip permutation test.

    Null hypothesis:
        mean paired difference = 0

    Negative difference:
        Personal better.

    Two-sided p-value.
    """

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]

    if len(d) == 0:
        return np.nan

    observed = np.mean(d)

    rng = np.random.default_rng(seed)

    signs = rng.choice(
        np.array([-1.0, 1.0]),
        size=(n_permutations, len(d)),
    )

    permuted_means = np.mean(
        signs * d,
        axis=1,
    )

    extreme = np.sum(
        np.abs(permuted_means)
        >= abs(observed)
    )

    # Add-one correction
    p = (extreme + 1) / (
        n_permutations + 1
    )

    return float(p)


def wilcoxon_pvalue(differences):
    """
    Two-sided paired Wilcoxon signed-rank test.
    """

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]

    if len(d) == 0:
        return np.nan

    d = d[d != 0]

    if len(d) == 0:
        return 1.0

    try:
        result = wilcoxon(
            d,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        return float(result.pvalue)
    except Exception:
        return np.nan


def benjamini_hochberg(pvalues):
    """
    Benjamini-Hochberg FDR correction.
    """

    p = np.asarray(pvalues, dtype=float)

    result = np.full(
        len(p),
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(p)

    if not valid.any():
        return result

    pv = p[valid]

    order = np.argsort(pv)

    ranked = pv[order]

    n = len(ranked)

    adjusted = np.empty(n)

    previous = 1.0

    for i in range(
        n - 1,
        -1,
        -1,
    ):
        rank = i + 1

        value = (
            ranked[i] * n / rank
        )

        value = min(
            value,
            previous,
        )

        adjusted[i] = value
        previous = value

    corrected = np.empty(n)

    corrected[order] = adjusted

    result[valid] = corrected

    return result


def patient_metrics_from_oof(
    df,
):
    """
    Calculate one MAE/RMSE per patient for each
    reference/model combination.
    """

    records = []

    grouped = df.groupby(
        [
            "reference_type",
            "model",
            "participant_id",
        ]
    )

    for (
        reference,
        model,
        patient,
    ), group in grouped:

        y_true = group["y_true"].to_numpy(
            dtype=float
        )

        y_pred = group["y_pred"].to_numpy(
            dtype=float
        )

        valid = (
            np.isfinite(y_true)
            & np.isfinite(y_pred)
        )

        y_true = y_true[valid]
        y_pred = y_pred[valid]

        if len(y_true) == 0:
            continue

        errors = y_pred - y_true

        mae = np.mean(
            np.abs(errors)
        )

        rmse = np.sqrt(
            np.mean(
                errors ** 2
            )
        )

        records.append(
            {
                "reference_type": reference,
                "model": model,
                "participant_id": patient,
                "n_observations": len(y_true),
                "mae": mae,
                "rmse": rmse,
            }
        )

    return pd.DataFrame(records)


def paired_patient_comparison(
    patient_metrics,
    model,
):
    """
    Pair Personal and Population by patient.
    """

    personal = (
        patient_metrics[
            (
                patient_metrics["model"]
                == model
            )
            & (
                patient_metrics[
                    "reference_type"
                ]
                == "personal"
            )
        ]
        .copy()
    )

    population = (
        patient_metrics[
            (
                patient_metrics["model"]
                == model
            )
            & (
                patient_metrics[
                    "reference_type"
                ]
                == "population"
            )
        ]
        .copy()
    )

    personal = personal.rename(
        columns={
            "mae": "personal_mae",
            "rmse": "personal_rmse",
            "n_observations":
                "personal_n_observations",
        }
    )

    population = population.rename(
        columns={
            "mae": "population_mae",
            "rmse": "population_rmse",
            "n_observations":
                "population_n_observations",
        }
    )

    merged = pd.merge(
        personal,
        population,
        on="participant_id",
        how="inner",
    )

    if merged.empty:
        return merged

    merged[
        "delta_mae"
    ] = (
        merged["personal_mae"]
        - merged["population_mae"]
    )

    merged[
        "delta_rmse"
    ] = (
        merged["personal_rmse"]
        - merged["population_rmse"]
    )

    return merged


# ============================================================================
# START
# ============================================================================

print("=" * 70)
print("STEP 16 - FINAL PUBLICATION-READY STATISTICAL ANALYSIS")
print("=" * 70)

print()
print("Primary hypothesis:")
print(
    "A patient-specific microbiome reference improves "
    "prediction of future trajectory shift compared "
    "with a population reference."
)

print()
print("Primary inferential unit: PATIENT")
print("Primary comparison: PERSONAL vs POPULATION")
print(
    "Primary models:",
    ", ".join(PRIMARY_MODELS),
)

print()
print(
    "MLP is excluded from the primary publication "
    "analysis because of severe numerical instability "
    "observed in previous steps."
)

# ============================================================================
# LOAD OOF
# ============================================================================

print()
print("=" * 70)
print("LOADING STEP 11 STRICT OOF PREDICTIONS")
print("=" * 70)

if not OOF_FILE.exists():
    raise FileNotFoundError(
        f"Missing Step 11 file:\n{OOF_FILE}"
    )

oof = pd.read_csv(
    OOF_FILE
)

print("Loaded:")
print(OOF_FILE)

print(
    "Shape:",
    oof.shape,
)

required_columns = [
    "fold",
    "participant_id",
    "sample_id",
    "week_num",
    "reference_type",
    "model",
    "y_true",
    "y_pred",
]

missing = [
    c
    for c in required_columns
    if c not in oof.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

oof = oof[
    oof["reference_type"].isin(
        PRIMARY_REFERENCES
    )
    & oof["model"].isin(
        PRIMARY_MODELS
    )
].copy()

oof["y_true"] = pd.to_numeric(
    oof["y_true"],
    errors="coerce",
)

oof["y_pred"] = pd.to_numeric(
    oof["y_pred"],
    errors="coerce",
)

oof = oof[
    np.isfinite(oof["y_true"])
    & np.isfinite(oof["y_pred"])
].copy()

print(
    "Primary OOF shape:",
    oof.shape,
)

print(
    "Patients:",
    oof["participant_id"].nunique(),
)

# ============================================================================
# PATIENT LEVEL METRICS
# ============================================================================

print()
print("=" * 70)
print("CALCULATING PATIENT-LEVEL PERFORMANCE")
print("=" * 70)

patient_metrics = patient_metrics_from_oof(
    oof
)

patient_metrics_file = (
    OUTPUT_DIR
    / "publication_patient_level_metrics.csv"
)

patient_metrics.to_csv(
    patient_metrics_file,
    index=False,
)

print("Saved:")
print(patient_metrics_file)

# ============================================================================
# PRIMARY STATISTICS
# ============================================================================

print()
print("=" * 70)
print("PRIMARY PAIRED PATIENT-LEVEL ANALYSIS")
print("=" * 70)

primary_records = []

for model_index, model in enumerate(
    PRIMARY_MODELS
):

    paired = paired_patient_comparison(
        patient_metrics,
        model,
    )

    if paired.empty:
        print(
            f"WARNING: no paired patients for {model}"
        )
        continue

    mae_delta = paired[
        "delta_mae"
    ].to_numpy()

    rmse_delta = paired[
        "delta_rmse"
    ].to_numpy()

    n_patients = len(paired)

    # --------------------------
    # MAE
    # --------------------------

    mae_mean, mae_ci_low, mae_ci_high = (
        bootstrap_mean_difference(
            mae_delta,
            n_bootstrap=N_BOOTSTRAP,
            seed=RANDOM_SEED + model_index,
        )
    )

    mae_wilcoxon = (
        wilcoxon_pvalue(
            mae_delta
        )
    )

    mae_permutation = (
        sign_flip_permutation(
            mae_delta,
            n_permutations=N_PERMUTATION,
            seed=RANDOM_SEED + 100 + model_index,
        )
    )

    mae_effect = cohens_dz(
        mae_delta
    )

    mae_rank_effect = (
        rank_biserial_from_differences(
            mae_delta
        )
    )

    mae_win_rate = np.mean(
        mae_delta < 0
    )

    mae_tie_rate = np.mean(
        mae_delta == 0
    )

    # --------------------------
    # RMSE
    # --------------------------

    rmse_mean, rmse_ci_low, rmse_ci_high = (
        bootstrap_mean_difference(
            rmse_delta,
            n_bootstrap=N_BOOTSTRAP,
            seed=RANDOM_SEED + 500 + model_index,
        )
    )

    rmse_wilcoxon = (
        wilcoxon_pvalue(
            rmse_delta
        )
    )

    rmse_permutation = (
        sign_flip_permutation(
            rmse_delta,
            n_permutations=N_PERMUTATION,
            seed=RANDOM_SEED + 600 + model_index,
        )
    )

    rmse_effect = cohens_dz(
        rmse_delta
    )

    rmse_rank_effect = (
        rank_biserial_from_differences(
            rmse_delta
        )
    )

    rmse_win_rate = np.mean(
        rmse_delta < 0
    )

    rmse_tie_rate = np.mean(
        rmse_delta == 0
    )

    # --------------------------
    # MEDIANS
    # --------------------------

    median_mae_delta = np.median(
        mae_delta
    )

    median_rmse_delta = np.median(
        rmse_delta
    )

    # --------------------------
    # DESCRIPTIVE DIRECTION
    # --------------------------

    personal_better_mae = (
        mae_mean < 0
    )

    personal_better_rmse = (
        rmse_mean < 0
    )

    # CI excludes zero
    mae_ci_excludes_zero = (
        mae_ci_high < 0
        or mae_ci_low > 0
    )

    rmse_ci_excludes_zero = (
        rmse_ci_high < 0
        or rmse_ci_low > 0
    )

    primary_records.append(
        {
            "model": model,
            "paired_patients": n_patients,

            "mean_delta_mae":
                mae_mean,
            "median_delta_mae":
                median_mae_delta,
            "mae_ci_lower":
                mae_ci_low,
            "mae_ci_upper":
                mae_ci_high,
            "mae_wilcoxon_p":
                mae_wilcoxon,
            "mae_permutation_p":
                mae_permutation,
            "mae_cohens_dz":
                mae_effect,
            "mae_rank_biserial":
                mae_rank_effect,
            "mae_personal_win_rate":
                mae_win_rate,
            "mae_tie_rate":
                mae_tie_rate,
            "mae_ci_excludes_zero":
                mae_ci_excludes_zero,
            "personal_better_mae":
                personal_better_mae,

            "mean_delta_rmse":
                rmse_mean,
            "median_delta_rmse":
                median_rmse_delta,
            "rmse_ci_lower":
                rmse_ci_low,
            "rmse_ci_upper":
                rmse_ci_high,
            "rmse_wilcoxon_p":
                rmse_wilcoxon,
            "rmse_permutation_p":
                rmse_permutation,
            "rmse_cohens_dz":
                rmse_effect,
            "rmse_rank_biserial":
                rmse_rank_effect,
            "rmse_personal_win_rate":
                rmse_win_rate,
            "rmse_tie_rate":
                rmse_tie_rate,
            "rmse_ci_excludes_zero":
                rmse_ci_excludes_zero,
            "personal_better_rmse":
                personal_better_rmse,
        }
    )


primary = pd.DataFrame(
    primary_records
)

# ============================================================================
# MULTIPLE TESTING
# ============================================================================

print()
print("=" * 70)
print("MULTIPLE-TESTING CORRECTION")
print("=" * 70)

primary[
    "mae_wilcoxon_fdr_p"
] = benjamini_hochberg(
    primary[
        "mae_wilcoxon_p"
    ].to_numpy()
)

primary[
    "mae_permutation_fdr_p"
] = benjamini_hochberg(
    primary[
        "mae_permutation_p"
    ].to_numpy()
)

primary[
    "rmse_wilcoxon_fdr_p"
] = benjamini_hochberg(
    primary[
        "rmse_wilcoxon_p"
    ].to_numpy()
)

primary[
    "rmse_permutation_fdr_p"
] = benjamini_hochberg(
    primary[
        "rmse_permutation_p"
    ].to_numpy()
)

# Conservative statistical support definition:
# BOTH bootstrap CI excludes zero AND
# permutation FDR < 0.05.

primary[
    "mae_statistically_supported"
] = (
    primary[
        "mae_ci_excludes_zero"
    ]
    &
    (
        primary[
            "mae_permutation_fdr_p"
        ]
        < FDR_ALPHA
    )
)

primary[
    "rmse_statistically_supported"
] = (
    primary[
        "rmse_ci_excludes_zero"
    ]
    &
    (
        primary[
            "rmse_permutation_fdr_p"
        ]
        < FDR_ALPHA
    )
)

# Direction is favorable if Personal has lower error.
primary[
    "mae_direction"
] = np.where(
    primary[
        "mean_delta_mae"
    ] < 0,
    "PERSONAL",
    "POPULATION",
)

primary[
    "rmse_direction"
] = np.where(
    primary[
        "mean_delta_rmse"
    ] < 0,
    "PERSONAL",
    "POPULATION",
)

# ============================================================================
# EFFECT SIZE CLASSIFICATION
# ============================================================================

def classify_effect(d):
    if pd.isna(d):
        return "UNAVAILABLE"

    magnitude = abs(d)

    if magnitude < 0.2:
        return "NEGLIGIBLE"
    elif magnitude < 0.5:
        return "SMALL"
    elif magnitude < 0.8:
        return "MEDIUM"
    else:
        return "LARGE"


primary[
    "mae_effect_class"
] = primary[
    "mae_cohens_dz"
].apply(
    classify_effect
)

primary[
    "rmse_effect_class"
] = primary[
    "rmse_cohens_dz"
].apply(
    classify_effect
)

# ============================================================================
# SAVE PRIMARY STATISTICS
# ============================================================================

primary_file = (
    OUTPUT_DIR
    / "publication_primary_statistics.csv"
)

primary.to_csv(
    primary_file,
    index=False,
)

print("Saved:")
print(primary_file)

# ============================================================================
# EFFECT SIZE TABLE
# ============================================================================

effect_size = primary[
    [
        "model",
        "paired_patients",
        "mean_delta_mae",
        "mae_cohens_dz",
        "mae_rank_biserial",
        "mae_effect_class",
        "mean_delta_rmse",
        "rmse_cohens_dz",
        "rmse_rank_biserial",
        "rmse_effect_class",
    ]
].copy()

effect_file = (
    OUTPUT_DIR
    / "publication_effect_sizes.csv"
)

effect_size.to_csv(
    effect_file,
    index=False,
)

print("Saved:")
print(effect_file)

# ============================================================================
# BOOTSTRAP TABLE
# ============================================================================

bootstrap_table = primary[
    [
        "model",
        "paired_patients",
        "mean_delta_mae",
        "mae_ci_lower",
        "mae_ci_upper",
        "mean_delta_rmse",
        "rmse_ci_lower",
        "rmse_ci_upper",
    ]
].copy()

bootstrap_file = (
    OUTPUT_DIR
    / "publication_bootstrap_ci.csv"
)

bootstrap_table.to_csv(
    bootstrap_file,
    index=False,
)

print("Saved:")
print(bootstrap_file)

# ============================================================================
# MULTIPLE TESTING TABLE
# ============================================================================

multiple_testing = primary[
    [
        "model",
        "mae_wilcoxon_p",
        "mae_permutation_p",
        "mae_wilcoxon_fdr_p",
        "mae_permutation_fdr_p",
        "rmse_wilcoxon_p",
        "rmse_permutation_p",
        "rmse_wilcoxon_fdr_p",
        "rmse_permutation_fdr_p",
    ]
].copy()

multiple_file = (
    OUTPUT_DIR
    / "publication_multiple_testing.csv"
)

multiple_testing.to_csv(
    multiple_file,
    index=False,
)

print("Saved:")
print(multiple_file)

# ============================================================================
# LOAD STEP 14 ROBUSTNESS
# ============================================================================

print()
print("=" * 70)
print("LOADING STEP 14 ROBUSTNESS")
print("=" * 70)

if STEP14_ROBUSTNESS_FILE.exists():

    step14 = pd.read_csv(
        STEP14_ROBUSTNESS_FILE
    )

    step14 = step14[
        step14["model"].isin(
            PRIMARY_MODELS
        )
    ].copy()

else:

    step14 = pd.DataFrame()


if STEP14_EXTREME_FILE.exists():

    extreme = pd.read_csv(
        STEP14_EXTREME_FILE
    )

    extreme = extreme[
        extreme["model"].isin(
            PRIMARY_MODELS
        )
    ].copy()

else:

    extreme = pd.DataFrame()


# ============================================================================
# MODEL CONSISTENCY
# ============================================================================

print()
print("=" * 70)
print("MODEL-LEVEL CONSISTENCY")
print("=" * 70)

consistency_records = []

for _, row in primary.iterrows():

    model = row["model"]

    robustness_row = (
        step14[
            step14["model"] == model
        ]
        if not step14.empty
        else pd.DataFrame()
    )

    extreme_row = (
        extreme[
            extreme["model"] == model
        ]
        if not extreme.empty
        else pd.DataFrame()
    )

    if not robustness_row.empty:

        robustness_row = robustness_row.iloc[0]

        step14_mae_win = safe_float(
            robustness_row.get(
                "pp_mae_win_rate"
            )
        )

        step14_rmse_win = safe_float(
            robustness_row.get(
                "pp_rmse_win_rate"
            )
        )

    else:

        step14_mae_win = np.nan
        step14_rmse_win = np.nan

    if not extreme_row.empty:

        extreme_row = extreme_row.iloc[0]

        trimmed_mae = safe_float(
            extreme_row.get(
                "trimmed_delta_mae"
            )
        )

        trimmed_rmse = safe_float(
            extreme_row.get(
                "trimmed_delta_rmse"
            )
        )

        mae_trimmed_preserved = (
            trimmed_mae < 0
        )

        rmse_trimmed_preserved = (
            trimmed_rmse < 0
        )

    else:

        trimmed_mae = np.nan
        trimmed_rmse = np.nan
        mae_trimmed_preserved = np.nan
        rmse_trimmed_preserved = np.nan

    consistency_records.append(
        {
            "model": model,

            "primary_mae_direction":
                row["mae_direction"],

            "primary_rmse_direction":
                row["rmse_direction"],

            "primary_mae_win_rate":
                row[
                    "mae_personal_win_rate"
                ],

            "primary_rmse_win_rate":
                row[
                    "rmse_personal_win_rate"
                ],

            "step14_mae_win_rate":
                step14_mae_win,

            "step14_rmse_win_rate":
                step14_rmse_win,

            "trimmed_delta_mae":
                trimmed_mae,

            "trimmed_delta_rmse":
                trimmed_rmse,

            "mae_direction_preserved_after_trim":
                mae_trimmed_preserved,

            "rmse_direction_preserved_after_trim":
                rmse_trimmed_preserved,

            "mae_statistically_supported":
                row[
                    "mae_statistically_supported"
                ],

            "rmse_statistically_supported":
                row[
                    "rmse_statistically_supported"
                ],
        }
    )


consistency = pd.DataFrame(
    consistency_records
)

consistency_file = (
    OUTPUT_DIR
    / "publication_model_consistency.csv"
)

consistency.to_csv(
    consistency_file,
    index=False,
)

print("Saved:")
print(consistency_file)

# ============================================================================
# OVERALL EVIDENCE COUNTS
# ============================================================================

n_models = len(primary)

personal_lower_mae = int(
    primary[
        "personal_better_mae"
    ].sum()
)

personal_lower_rmse = int(
    primary[
        "personal_better_rmse"
    ].sum()
)

mae_supported = int(
    primary[
        "mae_statistically_supported"
    ].sum()
)

rmse_supported = int(
    primary[
        "rmse_statistically_supported"
    ].sum()
)

mae_win_gt50 = int(
    (
        primary[
            "mae_personal_win_rate"
        ]
        > 0.5
    ).sum()
)

rmse_win_gt50 = int(
    (
        primary[
            "rmse_personal_win_rate"
        ]
        > 0.5
    ).sum()
)

# ============================================================================
# FINAL EVIDENCE CLASS
# ============================================================================

if (
    mae_supported >= 1
    and rmse_supported >= 1
):
    evidence_class = (
        "STATISTICALLY_SUPPORTED_PERSONALIZATION"
    )

elif (
    personal_lower_mae >= 3
    and personal_lower_rmse >= 3
):
    evidence_class = (
        "FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED"
    )

elif (
    personal_lower_mae >= 2
    or personal_lower_rmse >= 2
):
    evidence_class = (
        "MIXED_PERSONALIZATION_SIGNAL"
    )

else:
    evidence_class = (
        "NO_CONVINCING_PERSONALIZATION_ADVANTAGE"
    )


# ============================================================================
# PRIMARY PUBLICATION TABLE
# ============================================================================

publication_table = primary[
    [
        "model",
        "paired_patients",

        "mean_delta_mae",
        "mae_ci_lower",
        "mae_ci_upper",
        "mae_permutation_fdr_p",
        "mae_cohens_dz",
        "mae_personal_win_rate",

        "mean_delta_rmse",
        "rmse_ci_lower",
        "rmse_ci_upper",
        "rmse_permutation_fdr_p",
        "rmse_cohens_dz",
        "rmse_personal_win_rate",

        "mae_statistically_supported",
        "rmse_statistically_supported",
    ]
].copy()

publication_table_file = (
    OUTPUT_DIR
    / "publication_table_main.csv"
)

publication_table.to_csv(
    publication_table_file,
    index=False,
)

print()
print("Saved:")
print(publication_table_file)

# ============================================================================
# MASTER SUMMARY
# ============================================================================

master_summary = pd.DataFrame(
    [
        {
            "evidence_class":
                evidence_class,

            "models_evaluated":
                n_models,

            "personal_lower_mae":
                personal_lower_mae,

            "personal_lower_rmse":
                personal_lower_rmse,

            "statistically_supported_mae":
                mae_supported,

            "statistically_supported_rmse":
                rmse_supported,

            "models_patient_mae_win_rate_gt_50":
                mae_win_gt50,

            "models_patient_rmse_win_rate_gt_50":
                rmse_win_gt50,

            "primary_inferential_unit":
                "patient",

            "primary_comparison":
                "personal_vs_population",

            "prediction_target":
                "future microbiome trajectory shift / anomaly behavior",

            "clinical_flare_prediction":
                False,
        }
    ]
)

master_file = (
    OUTPUT_DIR
    / "publication_final_summary.csv"
)

master_summary.to_csv(
    master_file,
    index=False,
)

print("Saved:")
print(master_file)

# ============================================================================
# FIGURE 1 - EFFECT SIZE FOREST
# ============================================================================

print()
print("=" * 70)
print("CREATING PUBLICATION FIGURES")
print("=" * 70)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

y = np.arange(
    len(primary)
)

x = primary[
    "mean_delta_mae"
].to_numpy()

lower = (
    primary["mae_ci_lower"].to_numpy()
)

upper = (
    primary["mae_ci_upper"].to_numpy()
)

xerr = np.vstack(
    [
        x - lower,
        upper - x,
    ]
)

ax.errorbar(
    x,
    y,
    xerr=xerr,
    fmt="o",
    capsize=4,
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1,
)

ax.set_yticks(y)
ax.set_yticklabels(
    primary["model"]
)

ax.invert_yaxis()

ax.set_xlabel(
    "MAE difference: Personal − Population"
)

ax.set_title(
    "Patient-level paired effect with 95% bootstrap CI"
)

ax.grid(
    axis="x",
    alpha=0.25,
)

plt.tight_layout()

forest_file = (
    FIGURE_DIR
    / "publication_effect_size_forest.png"
)

plt.savefig(
    forest_file,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Saved:")
print(forest_file)

# ============================================================================
# FIGURE 2 - WIN RATES
# ============================================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

xpos = np.arange(
    len(primary)
)

width = 0.36

ax.bar(
    xpos - width / 2,
    primary[
        "mae_personal_win_rate"
    ],
    width,
    label="MAE",
)

ax.bar(
    xpos + width / 2,
    primary[
        "rmse_personal_win_rate"
    ],
    width,
    label="RMSE",
)

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
)

ax.set_xticks(
    xpos
)

ax.set_xticklabels(
    primary["model"]
)

ax.set_ylabel(
    "Personal patient win rate"
)

ax.set_ylim(
    0,
    1
)

ax.set_title(
    "Patient-level Personal vs Population win rates"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25,
)

plt.tight_layout()

win_file = (
    FIGURE_DIR
    / "publication_win_rates.png"
)

plt.savefig(
    win_file,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Saved:")
print(win_file)

# ============================================================================
# FIGURE 3 - P VALUES
# ============================================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

xpos = np.arange(
    len(primary)
)

ax.bar(
    xpos - width / 2,
    primary[
        "mae_permutation_fdr_p"
    ],
    width,
    label="MAE",
)

ax.bar(
    xpos + width / 2,
    primary[
        "rmse_permutation_fdr_p"
    ],
    width,
    label="RMSE",
)

ax.axhline(
    FDR_ALPHA,
    linestyle="--",
    linewidth=1,
)

ax.set_xticks(
    xpos
)

ax.set_xticklabels(
    primary["model"]
)

ax.set_ylabel(
    "FDR-adjusted permutation p-value"
)

ax.set_title(
    "Multiple-testing-adjusted statistical evidence"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25,
)

plt.tight_layout()

pvalue_file = (
    FIGURE_DIR
    / "publication_adjusted_pvalues.png"
)

plt.savefig(
    pvalue_file,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Saved:")
print(pvalue_file)

# ============================================================================
# FIGURE 4 - CONSISTENCY MATRIX
# ============================================================================

matrix = primary[
    [
        "personal_better_mae",
        "personal_better_rmse",
        "mae_ci_excludes_zero",
        "rmse_ci_excludes_zero",
        "mae_statistically_supported",
        "rmse_statistically_supported",
    ]
].astype(int)

matrix.index = primary[
    "model"
]

fig, ax = plt.subplots(
    figsize=(10, 5)
)

im = ax.imshow(
    matrix.to_numpy(),
    aspect="auto",
    interpolation="nearest",
)

ax.set_xticks(
    np.arange(
        matrix.shape[1]
    )
)

ax.set_xticklabels(
    [
        "MAE direction",
        "RMSE direction",
        "MAE CI",
        "RMSE CI",
        "MAE supported",
        "RMSE supported",
    ],
    rotation=35,
    ha="right",
)

ax.set_yticks(
    np.arange(
        matrix.shape[0]
    )
)

ax.set_yticklabels(
    matrix.index
)

for i in range(
    matrix.shape[0]
):

    for j in range(
        matrix.shape[1]
    ):

        ax.text(
            j,
            i,
            str(
                matrix.iloc[i, j]
            ),
            ha="center",
            va="center",
        )

ax.set_title(
    "Model-level evidence consistency"
)

plt.colorbar(
    im,
    ax=ax,
    label="Indicator"
)

plt.tight_layout()

consistency_fig = (
    FIGURE_DIR
    / "publication_model_consistency.png"
)

plt.savefig(
    consistency_fig,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Saved:")
print(consistency_fig)

# ============================================================================
# PUBLICATION-READY TEXT REPORT
# ============================================================================

print()
print("=" * 70)
print("GENERATING PUBLICATION-READY REPORT")
print("=" * 70)

report_lines = []

report_lines.append(
    "STEP 16 - FINAL PUBLICATION-READY STATISTICAL ANALYSIS"
)

report_lines.append(
    "=" * 70
)

report_lines.append("")

report_lines.append(
    "Research question:"
)

report_lines.append(
    "Does a patient-specific microbiome reference improve "
    "prediction of future microbiome trajectory shift "
    "compared with a population-level reference?"
)

report_lines.append("")

report_lines.append(
    "PRIMARY ANALYSIS"
)

report_lines.append(
    f"Models evaluated: {n_models}"
)

report_lines.append(
    "Primary inferential unit: patient"
)

report_lines.append(
    "Primary comparison: Personal vs Population"
)

report_lines.append(
    "Primary metrics: MAE and RMSE"
)

report_lines.append(
    "Primary uncertainty method: paired patient-level bootstrap"
)

report_lines.append(
    "Primary significance check: paired sign-flip permutation test"
)

report_lines.append(
    "Secondary non-parametric test: Wilcoxon signed-rank test"
)

report_lines.append(
    "Multiple-testing correction: Benjamini-Hochberg FDR"
)

report_lines.append("")

report_lines.append(
    "OVERALL RESULTS"
)

report_lines.append(
    f"Personal lower MAE: "
    f"{personal_lower_mae}/{n_models}"
)

report_lines.append(
    f"Personal lower RMSE: "
    f"{personal_lower_rmse}/{n_models}"
)

report_lines.append(
    f"Statistically supported MAE advantages: "
    f"{mae_supported}/{n_models}"
)

report_lines.append(
    f"Statistically supported RMSE advantages: "
    f"{rmse_supported}/{n_models}"
)

report_lines.append("")

report_lines.append(
    f"OVERALL EVIDENCE CLASS: {evidence_class}"
)

report_lines.append("")

report_lines.append(
    "MODEL-LEVEL RESULTS"
)

for _, row in primary.iterrows():

    report_lines.append("")

    report_lines.append(
        f"{row['model']}:"
    )

    report_lines.append(
        f"  Paired patients = "
        f"{int(row['paired_patients'])}"
    )

    report_lines.append(
        f"  MAE Δ (Personal - Population) = "
        f"{row['mean_delta_mae']:.6f}"
    )

    report_lines.append(
        f"  MAE 95% bootstrap CI = "
        f"[{row['mae_ci_lower']:.6f}, "
        f"{row['mae_ci_upper']:.6f}]"
    )

    report_lines.append(
        f"  MAE permutation FDR p = "
        f"{row['mae_permutation_fdr_p']:.6f}"
    )

    report_lines.append(
        f"  MAE Cohen dz = "
        f"{row['mae_cohens_dz']:.4f}"
    )

    report_lines.append(
        f"  MAE Personal patient win rate = "
        f"{row['mae_personal_win_rate']:.4f}"
    )

    report_lines.append(
        f"  RMSE Δ (Personal - Population) = "
        f"{row['mean_delta_rmse']:.6f}"
    )

    report_lines.append(
        f"  RMSE 95% bootstrap CI = "
        f"[{row['rmse_ci_lower']:.6f}, "
        f"{row['rmse_ci_upper']:.6f}]"
    )

    report_lines.append(
        f"  RMSE permutation FDR p = "
        f"{row['rmse_permutation_fdr_p']:.6f}"
    )

    report_lines.append(
        f"  RMSE Cohen dz = "
        f"{row['rmse_cohens_dz']:.4f}"
    )

    report_lines.append(
        f"  RMSE Personal patient win rate = "
        f"{row['rmse_personal_win_rate']:.4f}"
    )

    report_lines.append(
        f"  MAE statistically supported = "
        f"{row['mae_statistically_supported']}"
    )

    report_lines.append(
        f"  RMSE statistically supported = "
        f"{row['rmse_statistically_supported']}"
    )

report_lines.append("")
report_lines.append(
    "INTERPRETATION"
)

if evidence_class == (
    "STATISTICALLY_SUPPORTED_PERSONALIZATION"
):

    report_lines.append(
        "The patient-level analysis provides statistically "
        "supported evidence that Personal references outperform "
        "Population references for the evaluated trajectory-shift "
        "prediction task."
    )

elif evidence_class == (
    "FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED"
):

    report_lines.append(
        "The results provide a favorable and reasonably consistent "
        "personalization signal. Personal references outperform "
        "Population references descriptively across most primary "
        "models, but the paired statistical evidence does not "
        "establish statistically confirmed superiority."
    )

elif evidence_class == (
    "MIXED_PERSONALIZATION_SIGNAL"
):

    report_lines.append(
        "The evidence is mixed. Some models favor Personal "
        "references while others favor Population references. "
        "The results do not establish a consistent personalization "
        "advantage."
    )

else:

    report_lines.append(
        "The results do not provide convincing evidence that "
        "Personal references outperform Population references "
        "across the evaluated primary models."
    )


report_lines.append("")

report_lines.append(
    "STATISTICAL QUALIFICATION"
)

report_lines.append(
    "The inferential unit is the patient rather than the individual "
    "longitudinal observation. Personal and Population predictions "
    "are therefore compared within the same held-out patients."
)

report_lines.append(
    "Confidence intervals are obtained by paired bootstrap "
    "resampling of patient-level differences."
)

report_lines.append(
    "Permutation inference uses paired sign-flips of the "
    "patient-level differences."
)

report_lines.append(
    "Benjamini-Hochberg correction is applied across the primary "
    "model-level hypothesis tests."
)

report_lines.append("")

report_lines.append(
    "IMPORTANT SCOPE LIMITATION"
)

report_lines.append(
    "The prediction target is future microbiome trajectory "
    "shift / anomaly behavior."
)

report_lines.append(
    "This analysis does not establish prediction of clinical "
    "IBD flare, diagnosis, treatment response, or other clinical "
    "outcomes."
)

report_lines.append("")

report_lines.append(
    "RECOMMENDED SCIENTIFIC CLAIM"
)

if evidence_class == (
    "STATISTICALLY_SUPPORTED_PERSONALIZATION"
):

    report_lines.append(
        "Patient-specific microbiome references significantly "
        "improved prediction of future microbiome trajectory "
        "shift compared with population references in the "
        "patient-held-out evaluation."
    )

else:

    report_lines.append(
        "Patient-specific microbiome references showed a "
        "modest and generally favorable predictive signal "
        "for future microbiome trajectory shift compared with "
        "population references, although this advantage was "
        "not statistically confirmed."
    )

report_lines.append(
    "The findings motivate validation on larger and independent "
    "longitudinal microbiome cohorts."
)

report_lines.append("")

report_lines.append(
    "WHAT SHOULD NOT BE CLAIMED"
)

report_lines.append(
    "1. Personalization is not statistically proven superior "
    "unless the statistical support criteria above are met."
)

report_lines.append(
    "2. The analysis does not establish clinical IBD flare "
    "prediction."
)

report_lines.append(
    "3. Results should not be generalized beyond the evaluated "
    "longitudinal microbiome trajectory-shift task."
)

report_lines.append("")
report_lines.append(
    "END OF STEP 16"
)

report_file = (
    OUTPUT_DIR
    / "publication_statistical_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "\n".join(
            report_lines
        )
    )

print("Saved:")
print(report_file)

# ============================================================================
# CONSOLE SUMMARY
# ============================================================================

print()
print("=" * 70)
print("FINAL STEP 16 SUMMARY")
print("=" * 70)

print()
print(
    f"Overall evidence class:"
)
print(
    f"  {evidence_class}"
)

print()
print(
    f"Models evaluated: {n_models}"
)

print(
    f"Personal lower MAE: "
    f"{personal_lower_mae}/{n_models}"
)

print(
    f"Personal lower RMSE: "
    f"{personal_lower_rmse}/{n_models}"
)

print(
    f"Statistically supported MAE advantage: "
    f"{mae_supported}/{n_models}"
)

print(
    f"Statistically supported RMSE advantage: "
    f"{rmse_supported}/{n_models}"
)

print()
print(
    "Primary inferential unit: patient"
)

print(
    "Primary comparison: Personal vs Population"
)

print(
    "Primary evaluation: strict patient-held-out OOF predictions"
)

print()
print(
    "Prediction target:"
)

print(
    "  Future microbiome trajectory shift / anomaly behavior"
)

print()
print(
    "This does NOT establish clinical IBD flare prediction."
)

print()
print("=" * 70)
print("SAVED FILES")
print("=" * 70)

for path in [
    patient_metrics_file,
    primary_file,
    effect_file,
    bootstrap_file,
    multiple_file,
    consistency_file,
    publication_table_file,
    master_file,
    report_file,
    forest_file,
    win_file,
    pvalue_file,
    consistency_fig,
]:

    print(path)

print()
print("=" * 70)
print("STEP 16 COMPLETE.")
print("=" * 70)