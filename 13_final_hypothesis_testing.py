# -*- coding: utf-8 -*-
"""
STEP 13 - FINAL HYPOTHESIS TESTING AND EFFECT-SIZE ANALYSIS

Purpose
-------
Final statistical comparison of population-level, patient-specific,
and hybrid references using STRICT PATIENT-HELD-OUT predictions
generated in Step 11.

Primary comparisons
-------------------
1. PERSONAL vs POPULATION
2. HYBRID vs POPULATION
3. HYBRID vs PERSONAL

Primary models
--------------
- Random Forest
- Gradient Boosting
- SVR
- KNN

MLP is excluded from the primary inferential analysis because the
Step 11 results show severe numerical instability and extreme errors.

All comparisons are performed on the same patient-held-out OOF
observations.

Metrics
-------
- MAE
- RMSE
- Mean paired difference
- Median paired difference
- Bootstrap 95% CI
- Wilcoxon signed-rank test
- Paired permutation test
- Cohen's dz effect size
- Patient-level win rate
- Observation-level win rate

Interpretation
--------------
Negative difference means the first/reference model has LOWER error
than the second model.

For example:

Personal - Population < 0

means Personal has lower error and therefore performs better.

This script does NOT claim clinical IBD flare prediction.
The target remains future microbiome trajectory shift.
"""

import os
import warnings
import numpy as np
import pandas as pd

from scipy.stats import (
    wilcoxon,
    spearmanr,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Endava\EndevLocal\PersonalizedMicrobiome"

STEP11_DIR = os.path.join(
    BASE_DIR,
    "longitudinal_output",
    "patient_held_out_validation",
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "longitudinal_output",
    "final_hypothesis_testing",
)

EDA_DIR = os.path.join(
    BASE_DIR,
    "longitudinal_eda_output",
    "final_hypothesis_testing",
)

OOF_FILE = os.path.join(
    STEP11_DIR,
    "strict_oof_predictions.csv",
)

N_BOOTSTRAP = 10000
N_PERMUTATIONS = 10000

RANDOM_SEED = 42

# Primary ML models.
# MLP intentionally excluded from inferential analysis.
PRIMARY_MODELS = [
    "Random Forest",
    "Gradient Boosting",
    "SVR",
    "KNN",
]

REFERENCES = [
    "population",
    "personal",
    "hybrid",
]

COMPARISONS = [
    ("personal", "population"),
    ("hybrid", "population"),
    ("hybrid", "personal"),
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def ensure_directories():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(EDA_DIR, exist_ok=True)


def safe_rmse(y_true, y_pred):
    return float(
        np.sqrt(
            mean_squared_error(y_true, y_pred)
        )
    )


def bootstrap_mean_difference(
    differences,
    n_bootstrap=N_BOOTSTRAP,
    seed=RANDOM_SEED,
):
    """
    Bootstrap confidence interval for the mean paired difference.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if len(differences) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)

    n = len(differences)

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=float,
    )

    for i in range(n_bootstrap):
        sample = rng.choice(
            differences,
            size=n,
            replace=True,
        )

        bootstrap_means[i] = np.mean(sample)

    lower = np.percentile(
        bootstrap_means,
        2.5,
    )

    upper = np.percentile(
        bootstrap_means,
        97.5,
    )

    return (
        float(np.mean(differences)),
        float(lower),
        float(upper),
    )


def paired_permutation_test(
    differences,
    n_permutations=N_PERMUTATIONS,
    seed=RANDOM_SEED,
):
    """
    Paired sign-flipping permutation test.

    H0:
        mean paired difference = 0

    Two-sided test.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if len(differences) == 0:
        return np.nan

    observed = abs(
        np.mean(differences)
    )

    rng = np.random.default_rng(seed)

    n = len(differences)

    count = 0

    for _ in range(n_permutations):

        signs = rng.choice(
            [-1.0, 1.0],
            size=n,
        )

        permuted = (
            differences * signs
        )

        statistic = abs(
            np.mean(permuted)
        )

        if statistic >= observed:
            count += 1

    # +1 correction
    p_value = (
        count + 1
    ) / (
        n_permutations + 1
    )

    return float(p_value)


def cohens_dz(differences):
    """
    Paired effect size:

        dz = mean(difference) / SD(difference)
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if len(differences) < 2:
        return np.nan

    sd = np.std(
        differences,
        ddof=1,
    )

    if sd == 0:
        return np.nan

    return float(
        np.mean(differences) / sd
    )


def interpretation(
    mean_difference,
    ci_lower,
    ci_upper,
    wilcoxon_p,
    permutation_p,
):
    """
    Conservative interpretation.

    Negative difference favors the first method.
    """

    if not np.isfinite(mean_difference):
        return "INSUFFICIENT DATA"

    favorable_direction = (
        mean_difference < 0
    )

    ci_excludes_zero = (
        ci_lower > 0
        or ci_upper < 0
    )

    statistically_supported = (
        favorable_direction
        and ci_excludes_zero
        and wilcoxon_p < 0.05
        and permutation_p < 0.05
    )

    if statistically_supported:
        return (
            "STATISTICALLY SUPPORTED ADVANTAGE "
            "OF FIRST METHOD"
        )

    if favorable_direction:
        return (
            "FAVORABLE DIRECTION, "
            "BUT NOT STATISTICALLY CONFIRMED"
        )

    if mean_difference > 0:
        return (
            "EVIDENCE FAVORS SECOND METHOD"
        )

    return "NO CLEAR DIFFERENCE"


# ============================================================
# PATIENT-LEVEL AGGREGATION
# ============================================================

def calculate_patient_metrics(
    df,
):
    """
    Calculate patient-level MAE/RMSE for every:

        participant × model × reference

    combination.
    """

    rows = []

    grouped = df.groupby(
        [
            "participant_id",
            "reference_type",
            "model",
        ]
    )

    for (
        participant_id,
        reference_type,
        model,
    ), group in grouped:

        y_true = group["y_true"].to_numpy(
            dtype=float
        )

        y_pred = group["y_pred"].to_numpy(
            dtype=float
        )

        valid = (
            np.isfinite(y_true)
            &
            np.isfinite(y_pred)
        )

        y_true = y_true[valid]
        y_pred = y_pred[valid]

        if len(y_true) == 0:
            continue

        mae = mean_absolute_error(
            y_true,
            y_pred,
        )

        rmse = safe_rmse(
            y_true,
            y_pred,
        )

        rows.append(
            {
                "participant_id":
                    participant_id,

                "reference_type":
                    reference_type,

                "model":
                    model,

                "n_observations":
                    len(y_true),

                "mae":
                    mae,

                "rmse":
                    rmse,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PAIRED PATIENT COMPARISON
# ============================================================

def patient_level_comparison(
    patient_metrics,
    model,
    reference_a,
    reference_b,
):
    """
    Compare two references at patient level.

    Difference:

        A - B

    Negative:
        A better

    Positive:
        B better
    """

    a = patient_metrics[
        (
            patient_metrics["model"]
            == model
        )
        &
        (
            patient_metrics["reference_type"]
            == reference_a
        )
    ][
        [
            "participant_id",
            "mae",
            "rmse",
        ]
    ].copy()

    b = patient_metrics[
        (
            patient_metrics["model"]
            == model
        )
        &
        (
            patient_metrics["reference_type"]
            == reference_b
        )
    ][
        [
            "participant_id",
            "mae",
            "rmse",
        ]
    ].copy()

    a = a.rename(
        columns={
            "mae": "mae_a",
            "rmse": "rmse_a",
        }
    )

    b = b.rename(
        columns={
            "mae": "mae_b",
            "rmse": "rmse_b",
        }
    )

    merged = pd.merge(
        a,
        b,
        on="participant_id",
        how="inner",
    )

    if merged.empty:
        return None, None

    merged["mae_difference"] = (
        merged["mae_a"]
        -
        merged["mae_b"]
    )

    merged["rmse_difference"] = (
        merged["rmse_a"]
        -
        merged["rmse_b"]
    )

    return merged, len(merged)


# ============================================================
# STATISTICAL TESTS
# ============================================================

def calculate_statistical_results(
    paired,
    model,
    reference_a,
    reference_b,
):
    """
    Full statistical analysis of paired patient-level errors.
    """

    mae_diff = paired[
        "mae_difference"
    ].to_numpy(
        dtype=float
    )

    rmse_diff = paired[
        "rmse_difference"
    ].to_numpy(
        dtype=float
    )

    mae_diff = mae_diff[
        np.isfinite(mae_diff)
    ]

    rmse_diff = rmse_diff[
        np.isfinite(rmse_diff)
    ]

    n_patients = len(mae_diff)

    # --------------------------------------------------------
    # MAE
    # --------------------------------------------------------

    mean_mae, mae_ci_low, mae_ci_high = (
        bootstrap_mean_difference(
            mae_diff,
            seed=RANDOM_SEED,
        )
    )

    median_mae = float(
        np.median(mae_diff)
    )

    if len(mae_diff) >= 2:

        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore"
                )

                _, mae_wilcoxon_p = (
                    wilcoxon(
                        mae_diff,
                        alternative="two-sided",
                    )
                )

        except Exception:
            mae_wilcoxon_p = np.nan

    else:
        mae_wilcoxon_p = np.nan

    mae_permutation_p = (
        paired_permutation_test(
            mae_diff,
            seed=RANDOM_SEED,
        )
    )

    mae_dz = cohens_dz(
        mae_diff
    )

    personal_or_first_better_mae = int(
        np.sum(mae_diff < 0)
    )

    second_better_mae = int(
        np.sum(mae_diff > 0)
    )

    ties_mae = int(
        np.sum(mae_diff == 0)
    )

    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    mean_rmse, rmse_ci_low, rmse_ci_high = (
        bootstrap_mean_difference(
            rmse_diff,
            seed=RANDOM_SEED + 1,
        )
    )

    median_rmse = float(
        np.median(rmse_diff)
    )

    if len(rmse_diff) >= 2:

        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore"
                )

                _, rmse_wilcoxon_p = (
                    wilcoxon(
                        rmse_diff,
                        alternative="two-sided",
                    )
                )

        except Exception:
            rmse_wilcoxon_p = np.nan

    else:
        rmse_wilcoxon_p = np.nan

    rmse_permutation_p = (
        paired_permutation_test(
            rmse_diff,
            seed=RANDOM_SEED + 1,
        )
    )

    rmse_dz = cohens_dz(
        rmse_diff
    )

    first_better_rmse = int(
        np.sum(rmse_diff < 0)
    )

    second_better_rmse = int(
        np.sum(rmse_diff > 0)
    )

    ties_rmse = int(
        np.sum(rmse_diff == 0)
    )

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    mae_interpretation = interpretation(
        mean_mae,
        mae_ci_low,
        mae_ci_high,
        mae_wilcoxon_p,
        mae_permutation_p,
    )

    rmse_interpretation = interpretation(
        mean_rmse,
        rmse_ci_low,
        rmse_ci_high,
        rmse_wilcoxon_p,
        rmse_permutation_p,
    )

    return {
        "model": model,

        "reference_a": reference_a,
        "reference_b": reference_b,

        "paired_patients": n_patients,

        # -------------------------
        # MAE
        # -------------------------

        "mean_mae_difference":
            mean_mae,

        "median_mae_difference":
            median_mae,

        "mae_ci_lower":
            mae_ci_low,

        "mae_ci_upper":
            mae_ci_high,

        "mae_wilcoxon_p":
            mae_wilcoxon_p,

        "mae_permutation_p":
            mae_permutation_p,

        "mae_cohens_dz":
            mae_dz,

        "first_better_mae_patients":
            personal_or_first_better_mae,

        "second_better_mae_patients":
            second_better_mae,

        "mae_ties":
            ties_mae,

        "first_method_mae_win_rate":
            (
                personal_or_first_better_mae
                /
                n_patients
                if n_patients > 0
                else np.nan
            ),

        "mae_interpretation":
            mae_interpretation,

        # -------------------------
        # RMSE
        # -------------------------

        "mean_rmse_difference":
            mean_rmse,

        "median_rmse_difference":
            median_rmse,

        "rmse_ci_lower":
            rmse_ci_low,

        "rmse_ci_upper":
            rmse_ci_high,

        "rmse_wilcoxon_p":
            rmse_wilcoxon_p,

        "rmse_permutation_p":
            rmse_permutation_p,

        "rmse_cohens_dz":
            rmse_dz,

        "first_better_rmse_patients":
            first_better_rmse,

        "second_better_rmse_patients":
            second_better_rmse,

        "rmse_ties":
            ties_rmse,

        "first_method_rmse_win_rate":
            (
                first_better_rmse
                /
                n_patients
                if n_patients > 0
                else np.nan
            ),

        "rmse_interpretation":
            rmse_interpretation,
    }


# ============================================================
# OBSERVATION-LEVEL COMPARISON
# ============================================================

def observation_level_comparison(
    df,
    model,
    reference_a,
    reference_b,
):
    """
    Compare OOF observations directly.

    Same participant, sample and fold are required.
    """

    cols = [
        "fold",
        "participant_id",
        "sample_id",
        "week_num",
        "model",
        "reference_type",
        "y_true",
        "y_pred",
    ]

    work = df[
        cols
    ].copy()

    a = work[
        (
            work["model"]
            == model
        )
        &
        (
            work["reference_type"]
            == reference_a
        )
    ].copy()

    b = work[
        (
            work["model"]
            == model
        )
        &
        (
            work["reference_type"]
            == reference_b
        )
    ].copy()

    key = [
        "fold",
        "participant_id",
        "sample_id",
        "week_num",
        "model",
    ]

    a["error_a"] = (
        a["y_true"]
        -
        a["y_pred"]
    ).abs()

    b["error_b"] = (
        b["y_true"]
        -
        b["y_pred"]
    ).abs()

    a = a[
        key + ["error_a"]
    ]

    b = b[
        key + ["error_b"]
    ]

    merged = pd.merge(
        a,
        b,
        on=key,
        how="inner",
    )

    if merged.empty:
        return None

    merged["error_difference"] = (
        merged["error_a"]
        -
        merged["error_b"]
    )

    return merged


# ============================================================
# MODEL CONSISTENCY
# ============================================================

def model_consistency(
    results_df,
):
    """
    Summarize how many models favor the first method.
    """

    rows = []

    for comparison in COMPARISONS:

        reference_a, reference_b = comparison

        subset = results_df[
            (
                results_df["reference_a"]
                == reference_a
            )
            &
            (
                results_df["reference_b"]
                == reference_b
            )
        ]

        if subset.empty:
            continue

        mae_favorable = (
            subset[
                "mean_mae_difference"
            ] < 0
        )

        rmse_favorable = (
            subset[
                "mean_rmse_difference"
            ] < 0
        )

        mae_supported = (
            subset[
                "mae_interpretation"
            ]
            ==
            "STATISTICALLY SUPPORTED ADVANTAGE "
            "OF FIRST METHOD"
        )

        rmse_supported = (
            subset[
                "rmse_interpretation"
            ]
            ==
            "STATISTICALLY SUPPORTED ADVANTAGE "
            "OF FIRST METHOD"
        )

        rows.append(
            {
                "comparison":
                    f"{reference_a.upper()} vs "
                    f"{reference_b.upper()}",

                "models_evaluated":
                    len(subset),

                "models_favoring_first_method_mae":
                    int(mae_favorable.sum()),

                "models_favoring_first_method_rmse":
                    int(rmse_favorable.sum()),

                "models_with_statistically_supported_mae":
                    int(mae_supported.sum()),

                "models_with_statistically_supported_rmse":
                    int(rmse_supported.sum()),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "STEP 13 - FINAL HYPOTHESIS TESTING "
        "AND EFFECT-SIZE ANALYSIS"
    )
    print("=" * 70)

    print()
    print("Step 11 directory:")
    print(STEP11_DIR)

    print()
    print("OOF file:")
    print(OOF_FILE)

    print()
    print("Output directory:")
    print(OUTPUT_DIR)

    ensure_directories()

    # ========================================================
    # LOAD DATA
    # ========================================================

    if not os.path.exists(OOF_FILE):

        raise FileNotFoundError(
            "\nStep 11 OOF predictions were not found:\n"
            f"{OOF_FILE}\n\n"
            "Run Step 11 first."
        )

    print()
    print("=" * 70)
    print("LOADING STEP 11 OOF PREDICTIONS")
    print("=" * 70)

    df = pd.read_csv(
        OOF_FILE
    )

    print(
        f"OOF shape: {df.shape}"
    )

    print()
    print("Columns:")
    print(
        list(df.columns)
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
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing)
        )

    # Numeric conversion
    df["y_true"] = pd.to_numeric(
        df["y_true"],
        errors="coerce",
    )

    df["y_pred"] = pd.to_numeric(
        df["y_pred"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "participant_id",
            "reference_type",
            "model",
            "y_true",
            "y_pred",
        ]
    ).copy()

    print()
    print(
        f"Valid OOF rows: {len(df)}"
    )

    print()
    print(
        "References available:"
    )

    print(
        df["reference_type"]
        .value_counts()
    )

    print()
    print(
        "Models available:"
    )

    print(
        df["model"]
        .value_counts()
    )

    # ========================================================
    # FILTER PRIMARY MODELS
    # ========================================================

    df_primary = df[
        df["model"].isin(
            PRIMARY_MODELS
        )
        &
        df["reference_type"].isin(
            REFERENCES
        )
    ].copy()

    print()
    print("=" * 70)
    print("PRIMARY INFERENTIAL DATASET")
    print("=" * 70)

    print(
        f"Rows: {len(df_primary)}"
    )

    print(
        f"Patients: "
        f"{df_primary['participant_id'].nunique()}"
    )

    print(
        f"Models: "
        f"{df_primary['model'].nunique()}"
    )

    # ========================================================
    # PATIENT METRICS
    # ========================================================

    print()
    print("=" * 70)
    print("CALCULATING PATIENT-LEVEL METRICS")
    print("=" * 70)

    patient_metrics = calculate_patient_metrics(
        df_primary
    )

    patient_metrics_file = os.path.join(
        OUTPUT_DIR,
        "step13_patient_level_metrics.csv",
    )

    patient_metrics.to_csv(
        patient_metrics_file,
        index=False,
    )

    print()
    print("Saved:")
    print(patient_metrics_file)

    # ========================================================
    # MAIN STATISTICAL ANALYSIS
    # ========================================================

    all_results = []

    paired_patient_tables = []

    observation_results = []

    for (
        reference_a,
        reference_b,
    ) in COMPARISONS:

        print()
        print("=" * 70)
        print(
            f"COMPARISON: "
            f"{reference_a.upper()} vs "
            f"{reference_b.upper()}"
        )
        print("=" * 70)

        for model in PRIMARY_MODELS:

            print()
            print("-" * 60)
            print(
                f"MODEL: {model}"
            )

            paired, n_patients = (
                patient_level_comparison(
                    patient_metrics,
                    model,
                    reference_a,
                    reference_b,
                )
            )

            if paired is None:
                print(
                    "No paired patients."
                )
                continue

            print(
                f"Paired patients: "
                f"{n_patients}"
            )

            result = (
                calculate_statistical_results(
                    paired,
                    model,
                    reference_a,
                    reference_b,
                )
            )

            all_results.append(
                result
            )

            paired_export = paired.copy()

            paired_export[
                "model"
            ] = model

            paired_export[
                "reference_a"
            ] = reference_a

            paired_export[
                "reference_b"
            ] = reference_b

            paired_patient_tables.append(
                paired_export
            )

            # ------------------------------------------------
            # Observation-level analysis
            # ------------------------------------------------

            observation_paired = (
                observation_level_comparison(
                    df_primary,
                    model,
                    reference_a,
                    reference_b,
                )
            )

            if observation_paired is not None:

                obs_diff = (
                    observation_paired[
                        "error_difference"
                    ].to_numpy(
                        dtype=float
                    )
                )

                obs_diff = obs_diff[
                    np.isfinite(obs_diff)
                ]

                if len(obs_diff) > 0:

                    observation_results.append(
                        {
                            "model": model,
                            "reference_a":
                                reference_a,
                            "reference_b":
                                reference_b,
                            "observations":
                                len(obs_diff),
                            "mean_error_difference":
                                float(
                                    np.mean(
                                        obs_diff
                                    )
                                ),
                            "median_error_difference":
                                float(
                                    np.median(
                                        obs_diff
                                    )
                                ),
                            "first_method_better":
                                int(
                                    np.sum(
                                        obs_diff < 0
                                    )
                                ),
                            "second_method_better":
                                int(
                                    np.sum(
                                        obs_diff > 0
                                    )
                                ),
                            "ties":
                                int(
                                    np.sum(
                                        obs_diff == 0
                                    )
                                ),
                            "first_method_win_rate":
                                float(
                                    np.mean(
                                        obs_diff < 0
                                    )
                                ),
                        }
                    )

            print()
            print(
                f"Mean ΔMAE "
                f"({reference_a} - {reference_b}) = "
                f"{result['mean_mae_difference']:.6f}"
            )

            print(
                "MAE 95% CI = "
                f"[{result['mae_ci_lower']:.6f}, "
                f"{result['mae_ci_upper']:.6f}]"
            )

            print(
                f"Wilcoxon p = "
                f"{result['mae_wilcoxon_p']:.6f}"
            )

            print(
                f"Permutation p = "
                f"{result['mae_permutation_p']:.6f}"
            )

            print(
                f"Cohen dz = "
                f"{result['mae_cohens_dz']:.6f}"
            )

            print(
                f"MAE win rate = "
                f"{result['first_method_mae_win_rate']:.3f}"
            )

            print(
                f"Interpretation: "
                f"{result['mae_interpretation']}"
            )

            print()

            print(
                f"Mean ΔRMSE "
                f"({reference_a} - {reference_b}) = "
                f"{result['mean_rmse_difference']:.6f}"
            )

            print(
                "RMSE 95% CI = "
                f"[{result['rmse_ci_lower']:.6f}, "
                f"{result['rmse_ci_upper']:.6f}]"
            )

            print(
                f"Wilcoxon p = "
                f"{result['rmse_wilcoxon_p']:.6f}"
            )

            print(
                f"Permutation p = "
                f"{result['rmse_permutation_p']:.6f}"
            )

            print(
                f"Cohen dz = "
                f"{result['rmse_cohens_dz']:.6f}"
            )

            print(
                f"RMSE win rate = "
                f"{result['first_method_rmse_win_rate']:.3f}"
            )

            print(
                f"Interpretation: "
                f"{result['rmse_interpretation']}"
            )

    # ========================================================
    # SAVE STATISTICAL RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    results_file = os.path.join(
        OUTPUT_DIR,
        "step13_final_statistical_tests.csv",
    )

    results_df.to_csv(
        results_file,
        index=False,
    )

    print()
    print("=" * 70)
    print("STATISTICAL RESULTS SAVED")
    print("=" * 70)

    print(results_file)

    # ========================================================
    # SAVE PAIRED PATIENT DATA
    # ========================================================

    if paired_patient_tables:

        paired_patients_df = pd.concat(
            paired_patient_tables,
            ignore_index=True,
        )

        paired_patients_file = os.path.join(
            OUTPUT_DIR,
            "step13_paired_patient_differences.csv",
        )

        paired_patients_df.to_csv(
            paired_patients_file,
            index=False,
        )

        print()
        print(
            "Saved:"
        )

        print(
            paired_patients_file
        )

    # ========================================================
    # OBSERVATION LEVEL
    # ========================================================

    if observation_results:

        observation_results_df = pd.DataFrame(
            observation_results
        )

        observation_file = os.path.join(
            OUTPUT_DIR,
            "step13_observation_level_comparison.csv",
        )

        observation_results_df.to_csv(
            observation_file,
            index=False,
        )

        print()
        print(
            "Saved:"
        )

        print(
            observation_file
        )

    # ========================================================
    # MODEL CONSISTENCY
    # ========================================================

    consistency_df = model_consistency(
        results_df
    )

    consistency_file = os.path.join(
        OUTPUT_DIR,
        "step13_model_consistency.csv",
    )

    consistency_df.to_csv(
        consistency_file,
        index=False,
    )

    print()
    print(
        "Saved:"
    )

    print(
        consistency_file
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("FINAL STEP 13 SUMMARY")
    print("=" * 70)

    for (
        reference_a,
        reference_b,
    ) in COMPARISONS:

        print()
        print(
            f"{reference_a.upper()} "
            f"vs "
            f"{reference_b.upper()}"
        )

        subset = results_df[
            (
                results_df["reference_a"]
                == reference_a
            )
            &
            (
                results_df["reference_b"]
                == reference_b
            )
        ]

        for _, row in subset.iterrows():

            print()
            print(
                f"  {row['model']}:"
            )

            print(
                f"    Paired patients = "
                f"{int(row['paired_patients'])}"
            )

            print(
                f"    Mean ΔMAE = "
                f"{row['mean_mae_difference']:.6f}"
            )

            print(
                f"    Median ΔMAE = "
                f"{row['median_mae_difference']:.6f}"
            )

            print(
                f"    MAE 95% CI = "
                f"[{row['mae_ci_lower']:.6f}, "
                f"{row['mae_ci_upper']:.6f}]"
            )

            print(
                f"    Wilcoxon p = "
                f"{row['mae_wilcoxon_p']:.6f}"
            )

            print(
                f"    Permutation p = "
                f"{row['mae_permutation_p']:.6f}"
            )

            print(
                f"    Cohen dz = "
                f"{row['mae_cohens_dz']:.6f}"
            )

            print(
                f"    MAE win rate = "
                f"{row['first_method_mae_win_rate']:.3f}"
            )

            print(
                f"    MAE interpretation = "
                f"{row['mae_interpretation']}"
            )

            print()

            print(
                f"    Mean ΔRMSE = "
                f"{row['mean_rmse_difference']:.6f}"
            )

            print(
                f"    Median ΔRMSE = "
                f"{row['median_rmse_difference']:.6f}"
            )

            print(
                f"    RMSE 95% CI = "
                f"[{row['rmse_ci_lower']:.6f}, "
                f"{row['rmse_ci_upper']:.6f}]"
            )

            print(
                f"    Wilcoxon p = "
                f"{row['rmse_wilcoxon_p']:.6f}"
            )

            print(
                f"    Permutation p = "
                f"{row['rmse_permutation_p']:.6f}"
            )

            print(
                f"    Cohen dz = "
                f"{row['rmse_cohens_dz']:.6f}"
            )

            print(
                f"    RMSE win rate = "
                f"{row['first_method_rmse_win_rate']:.3f}"
            )

            print(
                f"    RMSE interpretation = "
                f"{row['rmse_interpretation']}"
            )

    # ========================================================
    # PRIMARY PERSONALIZATION CONCLUSION
    # ========================================================

    print()
    print("=" * 70)
    print("PRIMARY PERSONALIZATION ASSESSMENT")
    print("=" * 70)

    personal_population = results_df[
        (
            results_df["reference_a"]
            == "personal"
        )
        &
        (
            results_df["reference_b"]
            == "population"
        )
    ]

    if not personal_population.empty:

        n_models = len(
            personal_population
        )

        favorable_mae = int(
            (
                personal_population[
                    "mean_mae_difference"
                ] < 0
            ).sum()
        )

        favorable_rmse = int(
            (
                personal_population[
                    "mean_rmse_difference"
                ] < 0
            ).sum()
        )

        supported_mae = int(
            (
                personal_population[
                    "mae_interpretation"
                ]
                ==
                "STATISTICALLY SUPPORTED ADVANTAGE "
                "OF FIRST METHOD"
            ).sum()
        )

        supported_rmse = int(
            (
                personal_population[
                    "rmse_interpretation"
                ]
                ==
                "STATISTICALLY SUPPORTED ADVANTAGE "
                "OF FIRST METHOD"
            ).sum()
        )

        print()
        print(
            f"Models evaluated: {n_models}"
        )

        print(
            f"Models with lower Personal MAE: "
            f"{favorable_mae}/{n_models}"
        )

        print(
            f"Models with lower Personal RMSE: "
            f"{favorable_rmse}/{n_models}"
        )

        print(
            f"Models with statistically supported "
            f"Personal MAE advantage: "
            f"{supported_mae}/{n_models}"
        )

        print(
            f"Models with statistically supported "
            f"Personal RMSE advantage: "
            f"{supported_rmse}/{n_models}"
        )

    # ========================================================
    # PLOTS
    # ========================================================

    print()
    print("=" * 70)
    print("CREATING FIGURES")
    print("=" * 70)

    # --------------------------------------------------------
    # Plot 1: Personal vs Population MAE
    # --------------------------------------------------------

    pp = results_df[
        (
            results_df["reference_a"]
            == "personal"
        )
        &
        (
            results_df["reference_b"]
            == "population"
        )
    ].copy()

    if not pp.empty:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        x = np.arange(
            len(pp)
        )

        means = pp[
            "mean_mae_difference"
        ].to_numpy()

        lower = pp[
            "mae_ci_lower"
        ].to_numpy()

        upper = pp[
            "mae_ci_upper"
        ].to_numpy()

        errors_low = (
            means - lower
        )

        errors_high = (
            upper - means
        )

        ax.errorbar(
            x,
            means,
            yerr=[
                errors_low,
                errors_high,
            ],
            fmt="o",
            capsize=5,
        )

        ax.axhline(
            0,
            linestyle="--",
        )

        ax.set_xticks(
            x
        )

        ax.set_xticklabels(
            pp["model"],
            rotation=30,
            ha="right",
        )

        ax.set_ylabel(
            "Personal MAE - Population MAE"
        )

        ax.set_title(
            "Personal vs Population: "
            "Paired MAE Difference"
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        fig.tight_layout()

        plot_file = os.path.join(
            EDA_DIR,
            "personal_vs_population_mae_effect.png",
        )

        fig.savefig(
            plot_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(
            "Saved:"
        )

        print(plot_file)

    # --------------------------------------------------------
    # Plot 2: Personal vs Population RMSE
    # --------------------------------------------------------

    if not pp.empty:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        x = np.arange(
            len(pp)
        )

        means = pp[
            "mean_rmse_difference"
        ].to_numpy()

        lower = pp[
            "rmse_ci_lower"
        ].to_numpy()

        upper = pp[
            "rmse_ci_upper"
        ].to_numpy()

        errors_low = (
            means - lower
        )

        errors_high = (
            upper - means
        )

        ax.errorbar(
            x,
            means,
            yerr=[
                errors_low,
                errors_high,
            ],
            fmt="o",
            capsize=5,
        )

        ax.axhline(
            0,
            linestyle="--",
        )

        ax.set_xticks(
            x
        )

        ax.set_xticklabels(
            pp["model"],
            rotation=30,
            ha="right",
        )

        ax.set_ylabel(
            "Personal RMSE - Population RMSE"
        )

        ax.set_title(
            "Personal vs Population: "
            "Paired RMSE Difference"
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        fig.tight_layout()

        plot_file = os.path.join(
            EDA_DIR,
            "personal_vs_population_rmse_effect.png",
        )

        fig.savefig(
            plot_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(
            "Saved:"
        )

        print(plot_file)

    # --------------------------------------------------------
    # Plot 3: All comparisons MAE
    # --------------------------------------------------------

    if not results_df.empty:

        plot_df = results_df.copy()

        plot_df[
            "comparison"
        ] = (
            plot_df[
                "reference_a"
            ].str.upper()
            + " vs "
            +
            plot_df[
                "reference_b"
            ].str.upper()
        )

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        comparisons = (
            plot_df[
                "comparison"
            ].unique()
        )

        width = 0.18

        models = PRIMARY_MODELS

        x = np.arange(
            len(models)
        )

        for i, comparison in enumerate(
            comparisons
        ):

            temp = plot_df[
                plot_df[
                    "comparison"
                ]
                == comparison
            ]

            values = []

            for model in models:

                row = temp[
                    temp["model"]
                    == model
                ]

                if row.empty:
                    values.append(
                        np.nan
                    )
                else:
                    values.append(
                        row[
                            "mean_mae_difference"
                        ].iloc[0]
                    )

            positions = (
                x
                +
                (
                    i
                    -
                    (
                        len(comparisons)
                        - 1
                    ) / 2
                )
                * width
            )

            ax.bar(
                positions,
                values,
                width=width,
                label=comparison,
            )

        ax.axhline(
            0,
            linestyle="--",
        )

        ax.set_xticks(
            x
        )

        ax.set_xticklabels(
            models,
            rotation=30,
            ha="right",
        )

        ax.set_ylabel(
            "Mean paired MAE difference"
        )

        ax.set_title(
            "Final Paired Effect-Size Comparison"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        fig.tight_layout()

        plot_file = os.path.join(
            EDA_DIR,
            "all_reference_mae_effects.png",
        )

        fig.savefig(
            plot_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(
            "Saved:"
        )

        print(plot_file)

    # ========================================================
    # WRITE INTERPRETATION FILE
    # ========================================================

    interpretation_file = os.path.join(
        OUTPUT_DIR,
        "step13_final_interpretation.txt",
    )

    with open(
        interpretation_file,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "STEP 13 - FINAL HYPOTHESIS TESTING\n"
        )

        f.write(
            "=" * 70
            + "\n\n"
        )

        f.write(
            "The analysis uses strict patient-held-out "
            "out-of-fold predictions from Step 11.\n\n"
        )

        f.write(
            "Negative paired differences indicate "
            "lower prediction error for the first "
            "method in each comparison.\n\n"
        )

        f.write(
            "Primary inferential models:\n"
        )

        for model in PRIMARY_MODELS:
            f.write(
                f"- {model}\n"
            )

        f.write(
            "\nMLP was excluded from the primary "
            "inferential comparison because of "
            "severe numerical instability in "
            "Step 11.\n\n"
        )

        for (
            reference_a,
            reference_b,
        ) in COMPARISONS:

            f.write(
                "\n"
                + "-" * 70
                + "\n"
            )

            f.write(
                f"{reference_a.upper()} VS "
                f"{reference_b.upper()}\n"
            )

            f.write(
                "-" * 70
                + "\n"
            )

            subset = results_df[
                (
                    results_df[
                        "reference_a"
                    ]
                    == reference_a
                )
                &
                (
                    results_df[
                        "reference_b"
                    ]
                    == reference_b
                )
            ]

            for _, row in subset.iterrows():

                f.write(
                    f"\nModel: {row['model']}\n"
                )

                f.write(
                    f"Paired patients: "
                    f"{int(row['paired_patients'])}\n"
                )

                f.write(
                    f"Mean MAE difference: "
                    f"{row['mean_mae_difference']:.6f}\n"
                )

                f.write(
                    f"MAE 95% CI: "
                    f"[{row['mae_ci_lower']:.6f}, "
                    f"{row['mae_ci_upper']:.6f}]\n"
                )

                f.write(
                    f"MAE Wilcoxon p: "
                    f"{row['mae_wilcoxon_p']:.6f}\n"
                )

                f.write(
                    f"MAE permutation p: "
                    f"{row['mae_permutation_p']:.6f}\n"
                )

                f.write(
                    f"MAE Cohen dz: "
                    f"{row['mae_cohens_dz']:.6f}\n"
                )

                f.write(
                    f"MAE interpretation: "
                    f"{row['mae_interpretation']}\n"
                )

                f.write(
                    f"Mean RMSE difference: "
                    f"{row['mean_rmse_difference']:.6f}\n"
                )

                f.write(
                    f"RMSE 95% CI: "
                    f"[{row['rmse_ci_lower']:.6f}, "
                    f"{row['rmse_ci_upper']:.6f}]\n"
                )

                f.write(
                    f"RMSE Wilcoxon p: "
                    f"{row['rmse_wilcoxon_p']:.6f}\n"
                )

                f.write(
                    f"RMSE permutation p: "
                    f"{row['rmse_permutation_p']:.6f}\n"
                )

                f.write(
                    f"RMSE Cohen dz: "
                    f"{row['rmse_cohens_dz']:.6f}\n"
                )

                f.write(
                    f"RMSE interpretation: "
                    f"{row['rmse_interpretation']}\n"
                )

        f.write(
            "\n"
            + "=" * 70
            + "\n"
        )

        f.write(
            "SCIENTIFIC INTERPRETATION\n"
        )

        f.write(
            "=" * 70
            + "\n\n"
        )

        f.write(
            "The purpose of Step 13 is to determine "
            "whether the apparent benefit of "
            "patient-specific referencing persists "
            "under paired patient-level statistical "
            "testing using strictly held-out "
            "predictions.\n\n"
        )

        f.write(
            "A statistically supported personalization "
            "effect requires a favorable direction, "
            "a confidence interval excluding zero, "
            "and consistent paired statistical evidence.\n\n"
        )

        f.write(
            "Failure to reach statistical significance "
            "does not demonstrate that personalization "
            "is ineffective. It indicates that the "
            "available sample size and observed effect "
            "are insufficient to establish superiority "
            "with the current dataset.\n\n"
        )

        f.write(
            "The target remains future microbiome "
            "trajectory shift and should not be "
            "interpreted as direct clinical IBD flare "
            "prediction.\n"
        )

    print()
    print(
        "Saved:"
    )

    print(
        interpretation_file
    )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print(
        "STEP 13 COMPLETE."
    )
    print("=" * 70)

    print()
    print(
        "Primary outputs:"
    )

    print(
        results_file
    )

    print(
        patient_metrics_file
    )

    print(
        interpretation_file
    )

    print()
    print(
        "Primary inferential comparisons:"
    )

    print(
        "  Personal vs Population"
    )

    print(
        "  Hybrid vs Population"
    )

    print(
        "  Hybrid vs Personal"
    )

    print()
    print(
        "MLP was excluded from primary "
        "inferential conclusions because "
        "of severe instability."
    )


if __name__ == "__main__":
    main()