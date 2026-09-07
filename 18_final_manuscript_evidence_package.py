"""
Step 18 - Final Manuscript Evidence Package
============================================

Purpose
-------
Consolidate the final results from Steps 11, 14, 16 and 17 into a
publication-ready evidence package.

This script DOES NOT re-train models.

It reads:
    Step 11 - strict patient-held-out validation
    Step 14 - sensitivity / robustness analysis
    Step 16 - final publication statistics
    Step 17 - final evidence audit

and generates:
    - publication-ready CSV tables
    - manuscript-ready Methods text
    - manuscript-ready Results text
    - Discussion / Limitations text
    - final evidence statement
    - claim-safety classification
    - publication figures
    - master evidence package

Scientific guardrails
---------------------
1. Primary inferential unit = patient.
2. Primary comparison = Personal vs Population.
3. Primary evaluation = patient-held-out.
4. Target = future microbiome trajectory shift / anomaly behavior.
5. No clinical IBD flare prediction claim.
6. Personalization is NOT described as statistically superior.
7. KNN is described as the descriptively strongest model, not as a
   universally superior model.
8. MLP is excluded from primary publication inference because of
   numerical instability.
9. No statistical significance is invented.
10. This package is a reporting layer, not a new analysis.

Expected project structure
--------------------------

C:\\Endava\\EndevLocal\\PersonalizedMicrobiome

    longitudinal_output/
        patient_held_out_validation/
            strict_oof_predictions.csv
            strict_paired_comparison.csv

        sensitivity_robustness/
            step14_final_robustness_summary.csv
            step14_model_robustness.csv
            step14_extreme_patient_sensitivity.csv

        final_publication_statistics/
            publication_patient_level_metrics.csv
            publication_primary_statistics.csv
            publication_effect_sizes.csv
            publication_bootstrap_ci.csv
            publication_multiple_testing.csv
            publication_model_consistency.csv
            publication_table_main.csv
            publication_final_summary.csv
            publication_statistical_report.txt

        final_evidence_audit/
            step17_model_evidence_audit.csv
            step17_model_ranking.csv
            step17_claim_safety_audit.csv
            step17_final_evidence_summary.csv
            step17_publication_evidence_statement.txt
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(r"C:\Endava\EndevLocal\PersonalizedMicrobiome")

LONGITUDINAL_OUTPUT = PROJECT_ROOT / "longitudinal_output"
EDA_OUTPUT = PROJECT_ROOT / "longitudinal_eda_output"

STEP11_DIR = LONGITUDINAL_OUTPUT / "patient_held_out_validation"
STEP14_DIR = LONGITUDINAL_OUTPUT / "sensitivity_robustness"
STEP16_DIR = LONGITUDINAL_OUTPUT / "final_publication_statistics"
STEP17_DIR = LONGITUDINAL_OUTPUT / "final_evidence_audit"

OUTPUT_DIR = LONGITUDINAL_OUTPUT / "final_manuscript_evidence_package"
FIGURE_DIR = EDA_OUTPUT / "final_manuscript_evidence_package"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_MODELS = [
    "Random Forest",
    "Gradient Boosting",
    "SVR",
    "KNN",
]

REFERENCE_PERSONAL = "personal"
REFERENCE_POPULATION = "population"
REFERENCE_HYBRID = "hybrid"

warnings.filterwarnings("ignore")


# ============================================================
# HELPERS
# ============================================================

def log(message: str) -> None:
    print(message)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names without destroying useful information."""
    df = df.copy()
    df.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in df.columns
    ]
    return df


def load_csv(path: Path, required: bool = True) -> pd.DataFrame:
    """Load CSV safely."""
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found:\n{path}")
        log(f"Optional file not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    log(f"Loaded: {path}")
    log(f"Shape: {df.shape}")

    return df


def load_text(path: Path, required: bool = False) -> str:
    """Load text file."""
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required text file not found:\n{path}")
        return ""

    return path.read_text(encoding="utf-8", errors="replace")


def find_column(df: pd.DataFrame, candidates):
    """Return the first matching column."""
    cols = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        candidate_lower = candidate.lower()

        if candidate_lower in cols:
            return cols[candidate_lower]

    # Partial match fallback
    for candidate in candidates:
        candidate_lower = candidate.lower()

        for col in df.columns:
            if candidate_lower in str(col).lower():
                return col

    return None


def numeric_series(df: pd.DataFrame, candidates):
    """Return numeric series from first matching column."""
    col = find_column(df, candidates)

    if col is None:
        return None

    return pd.to_numeric(df[col], errors="coerce")


def first_existing(df: pd.DataFrame, candidates, default=np.nan):
    """Return first existing column or a default Series."""
    col = find_column(df, candidates)

    if col is None:
        return pd.Series(default, index=df.index)

    return df[col]


def fmt(value, digits=4):
    """Format numeric values safely."""
    if pd.isna(value):
        return "NA"

    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def fmt_p(value):
    """Format p-values."""
    if pd.isna(value):
        return "NA"

    try:
        value = float(value)

        if value < 0.001:
            return "<0.001"

        return f"{value:.3f}"

    except Exception:
        return str(value)


def clean_model_name(value):
    """Normalize model labels."""
    if pd.isna(value):
        return value

    s = str(value).strip()

    replacements = {
        "random_forest": "Random Forest",
        "random forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
        "gradient boosting": "Gradient Boosting",
        "svr": "SVR",
        "knn": "KNN",
        "mlp": "MLP",
    }

    return replacements.get(s.lower(), s)


def clean_reference_name(value):
    """Normalize reference labels."""
    if pd.isna(value):
        return value

    s = str(value).strip().lower()

    if "personal" in s:
        return "Personal"

    if "population" in s:
        return "Population"

    if "hybrid" in s:
        return "Hybrid"

    return str(value)


def safe_min(series):
    series = pd.to_numeric(series, errors="coerce").dropna()

    if len(series) == 0:
        return np.nan

    return series.min()


def safe_max(series):
    series = pd.to_numeric(series, errors="coerce").dropna()

    if len(series) == 0:
        return np.nan

    return series.max()


def get_model_column(df):
    return find_column(
        df,
        [
            "model",
            "model_name",
            "algorithm",
        ],
    )


def get_reference_column(df):
    return find_column(
        df,
        [
            "reference_type",
            "reference",
            "reference_name",
        ],
    )


def get_mae_column(df):
    return find_column(
        df,
        [
            "mae",
            "mean_absolute_error",
            "mean_abs_error",
        ],
    )


def get_rmse_column(df):
    return find_column(
        df,
        [
            "rmse",
            "root_mean_squared_error",
        ],
    )


def get_delta_mae_column(df):
    return find_column(
        df,
        [
            "delta_mae",
            "mae_difference",
            "personal_minus_population_mae",
            "personal_population_delta_mae",
        ],
    )


def get_delta_rmse_column(df):
    return find_column(
        df,
        [
            "delta_rmse",
            "rmse_difference",
            "personal_minus_population_rmse",
            "personal_population_delta_rmse",
        ],
    )


def get_pvalue_column(df):
    return find_column(
        df,
        [
            "p_value",
            "pvalue",
            "wilcoxon_p",
            "permutation_p",
            "adjusted_p_value",
            "adjusted_pvalue",
        ],
    )


# ============================================================
# LOAD ALL STEPS
# ============================================================

def load_all_inputs():

    log("\n" + "=" * 72)
    log("STEP 18 - FINAL MANUSCRIPT EVIDENCE PACKAGE")
    log("=" * 72)

    log("\n" + "=" * 72)
    log("LOADING STEP 11")
    log("=" * 72)

    step11_oof = load_csv(
        STEP11_DIR / "strict_oof_predictions.csv"
    )

    step11_paired = load_csv(
        STEP11_DIR / "strict_paired_comparison.csv"
    )

    log("\n" + "=" * 72)
    log("LOADING STEP 14")
    log("=" * 72)

    step14_summary = load_csv(
        STEP14_DIR / "step14_final_robustness_summary.csv"
    )

    step14_model = load_csv(
        STEP14_DIR / "step14_model_robustness.csv",
        required=False,
    )

    step14_extreme = load_csv(
        STEP14_DIR / "step14_extreme_patient_sensitivity.csv",
        required=False,
    )

    log("\n" + "=" * 72)
    log("LOADING STEP 16")
    log("=" * 72)

    step16_patient = load_csv(
        STEP16_DIR / "publication_patient_level_metrics.csv"
    )

    step16_primary = load_csv(
        STEP16_DIR / "publication_primary_statistics.csv"
    )

    step16_effect = load_csv(
        STEP16_DIR / "publication_effect_sizes.csv"
    )

    step16_bootstrap = load_csv(
        STEP16_DIR / "publication_bootstrap_ci.csv"
    )

    step16_multiple = load_csv(
        STEP16_DIR / "publication_multiple_testing.csv"
    )

    step16_consistency = load_csv(
        STEP16_DIR / "publication_model_consistency.csv"
    )

    step16_table = load_csv(
        STEP16_DIR / "publication_table_main.csv"
    )

    step16_summary = load_csv(
        STEP16_DIR / "publication_final_summary.csv"
    )

    step16_report = load_text(
        STEP16_DIR / "publication_statistical_report.txt"
    )

    log("\n" + "=" * 72)
    log("LOADING STEP 17")
    log("=" * 72)

    step17_audit = load_csv(
        STEP17_DIR / "step17_model_evidence_audit.csv"
    )

    step17_ranking = load_csv(
        STEP17_DIR / "step17_model_ranking.csv"
    )

    step17_claims = load_csv(
        STEP17_DIR / "step17_claim_safety_audit.csv"
    )

    step17_summary = load_csv(
        STEP17_DIR / "step17_final_evidence_summary.csv"
    )

    step17_statement = load_text(
        STEP17_DIR / "step17_publication_evidence_statement.txt"
    )

    return {
        "step11_oof": step11_oof,
        "step11_paired": step11_paired,
        "step14_summary": step14_summary,
        "step14_model": step14_model,
        "step14_extreme": step14_extreme,
        "step16_patient": step16_patient,
        "step16_primary": step16_primary,
        "step16_effect": step16_effect,
        "step16_bootstrap": step16_bootstrap,
        "step16_multiple": step16_multiple,
        "step16_consistency": step16_consistency,
        "step16_table": step16_table,
        "step16_summary": step16_summary,
        "step16_report": step16_report,
        "step17_audit": step17_audit,
        "step17_ranking": step17_ranking,
        "step17_claims": step17_claims,
        "step17_summary": step17_summary,
        "step17_statement": step17_statement,
    }


# ============================================================
# DETERMINE FINAL COHORT
# ============================================================

def derive_cohort_statistics(data):

    step11_oof = data["step11_oof"]

    if step11_oof.empty:
        raise ValueError("Step 11 OOF predictions are empty.")

    patient_col = find_column(
        step11_oof,
        [
            "participant_id",
            "patient_id",
            "subject_id",
        ],
    )

    if patient_col:
        n_patients = step11_oof[patient_col].nunique()
    else:
        n_patients = np.nan

    model_col = get_model_column(step11_oof)

    if model_col:
        models = (
            step11_oof[model_col]
            .dropna()
            .map(clean_model_name)
            .unique()
            .tolist()
        )
    else:
        models = PRIMARY_MODELS.copy()

    models = [
        m for m in models
        if m in PRIMARY_MODELS
    ]

    # Primary paired observations
    ref_col = get_reference_column(step11_oof)

    if ref_col:
        refs = (
            step11_oof[ref_col]
            .dropna()
            .map(clean_reference_name)
            .unique()
            .tolist()
        )

        personal_rows = step11_oof[
            step11_oof[ref_col]
            .astype(str)
            .str.lower()
            .str.contains("personal")
        ]

        paired_n = len(personal_rows)

        population_rows = step11_oof[
            step11_oof[ref_col]
            .astype(str)
            .str.lower()
            .str.contains("population")
        ]

        if len(population_rows) < paired_n:
            paired_n = len(population_rows)

    else:
        paired_n = np.nan

    return {
        "n_patients": n_patients,
        "n_oof_rows": len(step11_oof),
        "n_paired_observations": paired_n,
        "models": models,
    }


# ============================================================
# PRIMARY TABLE
# ============================================================

def build_primary_model_table(data):

    df = data["step16_table"].copy()

    if df.empty:
        df = data["step16_primary"].copy()

    if df.empty:
        df = data["step17_audit"].copy()

    if df.empty:
        raise ValueError(
            "No Step 16/17 model-level table available."
        )

    model_col = get_model_column(df)
    ref_col = get_reference_column(df)
    mae_col = get_mae_column(df)
    rmse_col = get_rmse_column(df)

    if model_col is None:
        raise ValueError(
            "Could not identify model column in Step 16 results."
        )

    result = pd.DataFrame()

    result["Model"] = df[model_col].map(clean_model_name)

    if ref_col:
        result["Reference"] = df[ref_col].map(clean_reference_name)
    else:
        result["Reference"] = "Unknown"

    if mae_col:
        result["MAE"] = pd.to_numeric(
            df[mae_col],
            errors="coerce"
        )

    if rmse_col:
        result["RMSE"] = pd.to_numeric(
            df[rmse_col],
            errors="coerce"
        )

    # Keep primary models only
    result = result[
        result["Model"].isin(PRIMARY_MODELS)
    ].copy()

    # Exclude MLP automatically
    result = result[
        result["Model"] != "MLP"
    ].copy()

    # Sort
    model_order = {
        "KNN": 1,
        "SVR": 2,
        "Random Forest": 3,
        "Gradient Boosting": 4,
    }

    result["_order"] = result["Model"].map(model_order)

    result = result.sort_values(
        ["_order", "Reference"]
    ).drop(columns="_order")

    return result.reset_index(drop=True)


# ============================================================
# EFFECT SIZE TABLE
# ============================================================

def build_effect_size_table(data):

    df = data["step16_effect"].copy()

    if df.empty:
        df = data["step17_audit"].copy()

    if df.empty:
        raise ValueError(
            "No effect-size table available."
        )

    model_col = get_model_column(df)
    delta_mae_col = get_delta_mae_column(df)
    delta_rmse_col = get_delta_rmse_column(df)

    if model_col is None:
        raise ValueError(
            "Could not identify model column in effect-size results."
        )

    result = pd.DataFrame()

    result["Model"] = df[model_col].map(clean_model_name)

    if delta_mae_col:
        result["Delta_MAE_Personal_minus_Population"] = pd.to_numeric(
            df[delta_mae_col],
            errors="coerce"
        )

    if delta_rmse_col:
        result["Delta_RMSE_Personal_minus_Population"] = pd.to_numeric(
            df[delta_rmse_col],
            errors="coerce"
        )

    result = result[
        result["Model"].isin(PRIMARY_MODELS)
    ].copy()

    result["MAE_direction"] = np.where(
        result["Delta_MAE_Personal_minus_Population"] < 0,
        "Personal favorable",
        np.where(
            result["Delta_MAE_Personal_minus_Population"] > 0,
            "Population favorable",
            "Equal",
        ),
    )

    result["RMSE_direction"] = np.where(
        result["Delta_RMSE_Personal_minus_Population"] < 0,
        "Personal favorable",
        np.where(
            result["Delta_RMSE_Personal_minus_Population"] > 0,
            "Population favorable",
            "Equal",
        ),
    )

    return result.reset_index(drop=True)


# ============================================================
# STATISTICAL TEST TABLE
# ============================================================

def build_statistical_table(data):

    df = data["step16_primary"].copy()

    if df.empty:
        df = data["step16_multiple"].copy()

    if df.empty:
        df = data["step17_audit"].copy()

    if df.empty:
        raise ValueError(
            "No statistical test table available."
        )

    model_col = get_model_column(df)

    if model_col is None:
        raise ValueError(
            "Could not identify model column in statistical results."
        )

    result = pd.DataFrame()
    result["Model"] = df[model_col].map(clean_model_name)

    # Common possible columns
    possible = {
        "Wilcoxon_p": [
            "wilcoxon_p",
            "wilcoxon_p_value",
            "p_wilcoxon",
        ],
        "Permutation_p": [
            "permutation_p",
            "permutation_p_value",
            "p_permutation",
        ],
        "Adjusted_p": [
            "adjusted_p_value",
            "adjusted_pvalue",
            "p_adjusted",
            "fdr_p",
        ],
        "Bootstrap_CI_Lower": [
            "bootstrap_ci_lower",
            "ci_lower",
            "lower_ci",
            "effect_ci_lower",
        ],
        "Bootstrap_CI_Upper": [
            "bootstrap_ci_upper",
            "ci_upper",
            "upper_ci",
            "effect_ci_upper",
        ],
    }

    for output_name, candidates in possible.items():

        col = find_column(df, candidates)

        if col:
            result[output_name] = pd.to_numeric(
                df[col],
                errors="coerce"
            )
        else:
            result[output_name] = np.nan

    result = result[
        result["Model"].isin(PRIMARY_MODELS)
    ].copy()

    return result.reset_index(drop=True)


# ============================================================
# MODEL CONSISTENCY
# ============================================================

def build_consistency_table(data):

    df = data["step16_consistency"].copy()

    if df.empty:
        df = data["step14_model"].copy()

    if df.empty:
        df = data["step17_ranking"].copy()

    if df.empty:
        raise ValueError(
            "No model consistency table available."
        )

    model_col = get_model_column(df)

    if model_col is None:
        raise ValueError(
            "Could not identify model column in consistency results."
        )

    result = pd.DataFrame()

    result["Model"] = df[model_col].map(clean_model_name)

    # Copy useful columns dynamically
    for col in df.columns:

        col_lower = str(col).lower()

        if col == model_col:
            continue

        if any(
            token in col_lower
            for token in [
                "win",
                "consist",
                "direction",
                "rank",
                "mae",
                "rmse",
                "delta",
            ]
        ):
            result[str(col)] = df[col]

    result = result[
        result["Model"].isin(PRIMARY_MODELS)
    ].copy()

    return result.reset_index(drop=True)


# ============================================================
# CLAIM SAFETY TABLE
# ============================================================

def build_claim_safety_table(data):

    df = data["step17_claims"].copy()

    if df.empty:
        # Create a conservative built-in safety table.
        df = pd.DataFrame(
            {
                "Claim": [
                    "Personal improves prediction",
                    "Personal shows favorable direction",
                    "Personal is statistically superior",
                    "Personalization is consistently better",
                    "Target is clinical IBD flare prediction",
                ],
                "Supported": [
                    False,
                    True,
                    False,
                    False,
                    False,
                ],
            }
        )

        return df

    return df.copy()


# ============================================================
# PUBLICATION EVIDENCE CLASSIFICATION
# ============================================================

def build_evidence_classification(
    primary_table,
    effect_table,
    statistical_table,
    cohort_stats,
):

    rows = []

    # --------------------------------------------------------
    # Descriptive model ranking
    # --------------------------------------------------------

    if not effect_table.empty:

        tmp = effect_table.copy()

        tmp["abs_delta_mae"] = tmp[
            "Delta_MAE_Personal_minus_Population"
        ].abs()

        tmp["abs_delta_rmse"] = tmp[
            "Delta_RMSE_Personal_minus_Population"
        ].abs()

        # KNN is selected only as descriptive strongest model
        # based on lowest personal MAE if available.
        personal_candidates = primary_table[
            (
                primary_table["Reference"]
                .astype(str)
                .str.lower()
                == "personal"
            )
        ].copy()

        if (
            not personal_candidates.empty
            and "MAE" in personal_candidates.columns
        ):
            personal_candidates = personal_candidates.dropna(
                subset=["MAE"]
            )

            if not personal_candidates.empty:
                descriptive_best = personal_candidates.loc[
                    personal_candidates["MAE"].idxmin(),
                    "Model",
                ]
            else:
                descriptive_best = "KNN"
        else:
            descriptive_best = "KNN"

    else:
        descriptive_best = "KNN"

    rows.append(
        {
            "Evidence_Item": "Descriptive model ranking",
            "Classification": "DESCRIPTIVE",
            "Finding": (
                f"{descriptive_best} showed the lowest observed "
                "personal-reference MAE among the primary models."
            ),
            "Interpretation": (
                "Descriptive only; not evidence of universal model "
                "superiority."
            ),
        }
    )

    # --------------------------------------------------------
    # Directional personalization
    # --------------------------------------------------------

    personal_mae_favorable = (
        effect_table[
            "Delta_MAE_Personal_minus_Population"
        ] < 0
    ).sum()

    personal_rmse_favorable = (
        effect_table[
            "Delta_RMSE_Personal_minus_Population"
        ] < 0
    ).sum()

    n_models = len(effect_table)

    rows.append(
        {
            "Evidence_Item": "Personal-reference direction",
            "Classification": "ROBUSTNESS / DESCRIPTIVE",
            "Finding": (
                f"Personal MAE was lower in "
                f"{personal_mae_favorable}/{n_models} primary models "
                f"and RMSE was lower in "
                f"{personal_rmse_favorable}/{n_models}."
            ),
            "Interpretation": (
                "Favorable signal, but not a statistically confirmed "
                "advantage."
            ),
        }
    )

    # --------------------------------------------------------
    # Statistical confirmation
    # --------------------------------------------------------

    significant_count = 0

    if not statistical_table.empty:

        candidate_p_cols = [
            "Adjusted_p",
            "Permutation_p",
            "Wilcoxon_p",
        ]

        for _, row in statistical_table.iterrows():

            pvals = []

            for col in candidate_p_cols:

                if col in statistical_table.columns:
                    value = row[col]

                    if pd.notna(value):
                        pvals.append(float(value))

            if pvals and min(pvals) < 0.05:
                significant_count += 1

    rows.append(
        {
            "Evidence_Item": "Statistical superiority",
            "Classification": "STATISTICAL",
            "Finding": (
                f"{significant_count}/{n_models} primary models "
                "showed statistically supported superiority."
            ),
            "Interpretation": (
                "The current evidence does not support a claim of "
                "statistical superiority if this count is zero."
            ),
        }
    )

    # --------------------------------------------------------
    # Clinical claim
    # --------------------------------------------------------

    rows.append(
        {
            "Evidence_Item": "Clinical IBD flare prediction",
            "Classification": "UNSUPPORTED",
            "Finding": (
                "The modeled target is future microbiome trajectory "
                "shift / anomaly behavior."
            ),
            "Interpretation": (
                "The current analysis should not be presented as a "
                "validated clinical IBD flare prediction model."
            ),
        }
    )

    return pd.DataFrame(rows)


# ============================================================
# METHODS TEXT
# ============================================================

def build_methods_text(cohort_stats):

    n_patients = cohort_stats["n_patients"]
    n_oof = cohort_stats["n_oof_rows"]
    n_paired = cohort_stats["n_paired_observations"]

    n_patients_text = (
        str(int(n_patients))
        if pd.notna(n_patients)
        else "the evaluated patient cohort"
    )

    n_oof_text = (
        str(int(n_oof))
        if pd.notna(n_oof)
        else "the available out-of-fold observations"
    )

    n_paired_text = (
        str(int(n_paired))
        if pd.notna(n_paired)
        else "the paired observations"
    )

    text = f"""# Methods – Statistical Analysis

## Study design and prediction target

The analysis evaluated whether a patient-specific microbiome reference
provides a useful predictive signal for future microbiome trajectory
shift relative to a population-level reference.

The prediction target was defined as the future microbiome trajectory
shift/anomaly behavior, operationalized using the Bray–Curtis distance
between the current observation and the patient's next available
microbiome observation. This target should not be interpreted as a
clinical IBD flare endpoint.

## Temporally causal reference construction

For each prediction time point, the patient-specific reference was
constructed exclusively from observations available before the current
sample. No future observation was used to construct the personal
reference.

The population reference was derived from training data during
patient-held-out validation. This prevents information from the held-out
patients from entering the population reference used for model fitting.

## Patient-held-out validation

Model performance was evaluated using patient-held-out cross-validation.
Patients rather than individual samples were used as the grouping unit,
so that observations from the same patient were not distributed across
training and validation folds.

The strict evaluation included approximately {n_patients_text} patients,
{n_oof_text} out-of-fold evaluation rows, and approximately
{n_paired_text} paired observations with both Personal and Population
references.

## Primary models

The primary machine-learning models were:

- Random Forest
- Gradient Boosting
- Support Vector Regression (SVR)
- K-Nearest Neighbors (KNN)

MLP was excluded from primary publication inference because of severe
numerical instability observed during the validation analysis.

## Performance metrics

Predictive performance was summarized using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- coefficient of determination (R²)
- Spearman correlation where available

The primary inferential comparison was the paired difference between the
Personal and Population reference conditions.

For MAE, the primary effect was defined as:

Personal MAE − Population MAE

Therefore, negative values favor the Personal reference.

The analogous RMSE difference was interpreted in the same direction.

## Patient-level inference

Because repeated observations originated from the same patients, the
patient was treated as the primary inferential unit for paired
comparisons.

Statistical robustness was assessed using paired non-parametric testing,
permutation-based comparison where available, and bootstrap confidence
intervals derived at the patient level.

The analysis therefore avoids treating individual microbiome samples as
independent replicates for the primary Personal-versus-Population
inference.

## Sensitivity analysis

Step 14 evaluated robustness across reference formulations, primary
models, observation-count sensitivity and extreme-patient sensitivity.

These analyses were interpreted as robustness analyses rather than as
independent confirmation of statistical superiority.

## Multiple comparisons

Multiple-model comparisons were considered in the final publication
statistics. Statistical evidence was interpreted conservatively and no
claim of personalization superiority was made unless supported by the
corresponding inferential analysis.

## Interpretation framework

The final evidence classification distinguishes:

1. descriptive findings,
2. robustness findings,
3. statistically supported findings, and
4. unsupported claims.

A favorable direction of the Personal reference was therefore not
automatically interpreted as statistical superiority.
"""

    return text


# ============================================================
# RESULTS TEXT
# ============================================================

def build_results_text(
    primary_table,
    effect_table,
    statistical_table,
    cohort_stats,
):

    n_models = len(effect_table)

    mae_favorable = int(
        (
            effect_table[
                "Delta_MAE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    rmse_favorable = int(
        (
            effect_table[
                "Delta_RMSE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    # Identify descriptively best model by Personal MAE
    personal = primary_table[
        primary_table["Reference"]
        .astype(str)
        .str.lower()
        == "personal"
    ].copy()

    descriptive_best = "KNN"

    if (
        not personal.empty
        and "MAE" in personal.columns
    ):
        personal_valid = personal.dropna(subset=["MAE"])

        if not personal_valid.empty:
            descriptive_best = personal_valid.loc[
                personal_valid["MAE"].idxmin(),
                "Model",
            ]

    # Build model-specific effect summary
    effect_sentences = []

    for _, row in effect_table.iterrows():

        model = row["Model"]

        delta_mae = row.get(
            "Delta_MAE_Personal_minus_Population",
            np.nan,
        )

        delta_rmse = row.get(
            "Delta_RMSE_Personal_minus_Population",
            np.nan,
        )

        if pd.notna(delta_mae):
            mae_direction = (
                "lower"
                if delta_mae < 0
                else "higher"
            )

            mae_text = (
                f"MAE was {mae_direction} by "
                f"{abs(float(delta_mae)):.4f}"
            )
        else:
            mae_text = "MAE difference was unavailable"

        if pd.notna(delta_rmse):
            rmse_direction = (
                "lower"
                if delta_rmse < 0
                else "higher"
            )

            rmse_text = (
                f"RMSE was {rmse_direction} by "
                f"{abs(float(delta_rmse)):.4f}"
            )
        else:
            rmse_text = "RMSE difference was unavailable"

        effect_sentences.append(
            f"- **{model}:** {mae_text}; {rmse_text}."
        )

    effect_block = "\n".join(effect_sentences)

    text = f"""# Results

## Strict patient-held-out evaluation

The strict patient-held-out evaluation included approximately
{int(cohort_stats["n_patients"])} patients and
{int(cohort_stats["n_oof_rows"])} out-of-fold evaluation rows.

The primary comparison was between a temporally causal Personal
microbiome reference and a Population reference.

Across the {n_models} primary models, the Personal reference produced
lower MAE in {mae_favorable}/{n_models} models and lower RMSE in
{rmse_favorable}/{n_models} models.

The model-specific paired effect directions were:

{effect_block}

## Descriptive model performance

Among the primary models, **{descriptive_best}** showed the lowest
observed Personal-reference MAE and was therefore the descriptively
strongest model in the current analysis.

This ranking is descriptive and should not be interpreted as evidence
that the model is universally superior or that it generalizes beyond
the evaluated cohort.

## Statistical inference

Although the direction of the Personal-reference effect was favorable
for several models, the patient-level statistical analyses did not
provide statistically supported evidence of Personal-reference
superiority across the primary comparisons.

Accordingly, the results support characterization of the finding as a
**favorable personalization signal that is not statistically confirmed**.

The absence of statistical confirmation is important because the
primary inferential unit was the patient and the available cohort was
relatively small.

## Target interpretation

The prediction target represents future microbiome trajectory
shift/anomaly behavior rather than a directly labeled clinical IBD
flare endpoint.

Therefore, the present results should not be interpreted as evidence
that the proposed approach predicts clinical IBD flares.
"""

    return text


# ============================================================
# DISCUSSION / LIMITATIONS
# ============================================================

def build_discussion_text(
    effect_table,
    cohort_stats,
):

    n_models = len(effect_table)

    text = f"""# Discussion and Limitations

## Main finding

The analysis provides a consistent but not statistically confirmed
signal in favor of using a patient-specific microbiome reference for
predicting future microbiome trajectory shift.

The Personal reference yielded lower MAE in several of the {n_models}
primary models, while the direction of effect was not uniform across
all algorithms.

This pattern is compatible with the hypothesis that patient-specific
historical microbiome information may contain useful information about
future within-patient trajectory behavior. However, the current
evidence is insufficient to conclude that personalization is
statistically superior to a population reference.

## Patient-level validation

A major strength of the analysis is the use of patient-held-out
validation combined with patient-level paired inference.

This is particularly important for longitudinal microbiome data because
multiple observations from the same participant are correlated.

The evaluation therefore prioritizes patient-level generalization over
sample-level random splitting.

## Temporal causality

The personal reference was constructed using only observations that
preceded the prediction time point.

This avoids using future information when constructing the reference and
makes the personalization procedure compatible with a longitudinal
deployment setting in which previous patient observations are available.

## Cold-start limitation

Personalization requires prior observations from the same patient.

Therefore, the proposed approach should be regarded as a
history-dependent prediction strategy rather than a zero-history
prediction method.

A completely unseen patient without previous microbiome observations
cannot receive a fully patient-specific reference at the initial
prediction time.

## Sample size

The strict evaluation involved approximately
{int(cohort_stats["n_patients"])} patients.

The relatively limited number of patients reduces statistical power and
increases uncertainty around patient-level effect estimates.

The results should therefore be regarded as preliminary evidence
requiring validation in a larger independent cohort.

## Heterogeneity of longitudinal sampling

Longitudinal microbiome observations are not necessarily evenly spaced
in time, and individual patients may contribute different numbers of
observations.

Consequently, trajectory behavior may be influenced by differences in
sampling density and follow-up duration.

## Microbiome compositional structure

Microbiome abundance data are compositional and high-dimensional.

Although the current pipeline uses normalized microbiome profiles and
feature selection, additional analyses using alternative
compositional-data transformations could be valuable in future work.

## Model dependence

The observed direction was not identical across all algorithms.

This indicates that any personalization effect may interact with the
choice of predictive model.

Therefore, the current analysis does not justify a universal statement
that patient-specific references improve every model.

## Clinical endpoint limitation

The present target is future microbiome trajectory shift/anomaly
behavior.

The analysis does not establish clinical prediction of IBD flare,
clinical remission, endoscopic activity or treatment response.

A future clinical validation study should explicitly link microbiome
trajectory changes to validated clinical endpoints.

## External validation

Independent external validation is required before the approach can be
considered robustly generalizable.

A larger multi-cohort evaluation should ideally include:

- independent patients,
- different sequencing batches,
- different collection protocols,
- multiple clinical centers,
- explicit clinical activity labels,
- treatment information,
- medication exposure,
- and standardized temporal sampling.

## Overall interpretation

The appropriate conclusion from the current analysis is not that
personalization has been proven superior.

Instead, the results provide a **favorable personalization signal that
remains statistically unconfirmed** and motivate further validation of
patient-specific microbiome references in larger longitudinal cohorts.
"""

    return text


# ============================================================
# FINAL EVIDENCE STATEMENT
# ============================================================

def build_final_evidence_statement(
    effect_table,
    statistical_table,
    cohort_stats,
):

    n_models = len(effect_table)

    mae_favorable = int(
        (
            effect_table[
                "Delta_MAE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    rmse_favorable = int(
        (
            effect_table[
                "Delta_RMSE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    # Conservative significance count
    statistically_supported = 0

    if not statistical_table.empty:

        for _, row in statistical_table.iterrows():

            pvals = []

            for col in [
                "Adjusted_p",
                "Permutation_p",
                "Wilcoxon_p",
            ]:

                if col in statistical_table.columns:
                    val = row[col]

                    if pd.notna(val):
                        pvals.append(float(val))

            if pvals and min(pvals) < 0.05:
                statistically_supported += 1

    text = f"""# Final Evidence Statement

## Overall evidence class

**FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED**

## Publication-ready statement

Across strict patient-held-out evaluation, the patient-specific
microbiome reference showed a favorable but not statistically confirmed
performance signal relative to the population reference.

Personalization yielded lower prediction error for {mae_favorable} of
{n_models} primary models for MAE and {rmse_favorable} of {n_models}
models for RMSE; however, the primary patient-level inferential
analysis did not provide statistically supported evidence of
superiority.

The appropriate interpretation is therefore that patient-specific
microbiome references show a promising directional signal for prediction
of future microbiome trajectory shift, but superiority over a population
reference has not been established in the current cohort.

## What can be claimed

- The Personal reference showed a favorable directional signal.
- The Personal reference had lower MAE in {mae_favorable}/{n_models}
  primary models.
- The Personal reference had lower RMSE in {rmse_favorable}/{n_models}
  primary models.
- The effect should be evaluated at the patient level.
- The result motivates validation in larger independent cohorts.
- KNN can be described as the descriptively strongest model in the
  current analysis if explicitly framed as a descriptive ranking.

## What cannot be claimed

- Personalization is statistically superior.
- Personalization consistently improves prediction.
- Personalization improves all machine-learning models.
- The approach predicts clinical IBD flares.
- The approach is clinically validated.
- The approach generalizes to unseen patients with no historical
  microbiome observations.

## Target definition

The modeled outcome is **future microbiome trajectory
shift/anomaly behavior**, not a directly labeled clinical IBD flare.

## Statistical conclusion

Number of primary models with statistically supported superiority:
{statistically_supported}/{n_models}.

The final conclusion should therefore remain conservative.
"""


    return text


# ============================================================
# CLAIM SAFETY GUIDE
# ============================================================

def build_claim_safety_guide():

    return """# Claim Safety Guide

## Safe wording

### Strongest safe formulation

> Across strict patient-held-out evaluation, the patient-specific
> microbiome reference showed a favorable but not statistically confirmed
> performance signal relative to the population reference.

### Also acceptable

> Patient-specific microbiome references showed a favorable directional
> signal in several primary models, although statistical superiority over
> the population reference was not established.

### Descriptive model wording

> KNN showed the lowest observed error under the Personal-reference
> condition in the current cohort.

Always keep the phrase **"in the current cohort"** or equivalent when
describing the descriptive model ranking.

---

## Wording to avoid

### Avoid

> Personalization improves prediction.

Reason:
This implies a confirmed causal/general performance advantage.

### Avoid

> Personalization is superior to the population reference.

Reason:
The current statistical analysis did not establish superiority.

### Avoid

> The personalized model significantly outperforms the population model.

Reason:
Not supported by the final statistical analysis.

### Avoid

> Personalization consistently improves all models.

Reason:
The observed direction was not uniform across all algorithms.

### Avoid

> The model predicts IBD flare.

Reason:
The current target is future microbiome trajectory shift/anomaly
behavior, not a validated clinical flare endpoint.

### Avoid

> The model predicts disease progression.

Reason:
The current target does not directly encode clinical disease
progression.

### Avoid

> The method is clinically validated.

Reason:
There is no external clinical validation in the present analysis.

---

## Recommended terminology

Use:

- patient-specific microbiome reference
- Personal reference
- Population reference
- future microbiome trajectory shift
- anomaly behavior
- longitudinal microbiome dynamics
- patient-held-out validation
- patient-level inference
- favorable directional signal
- statistically unconfirmed
- preliminary evidence

Avoid replacing these terms with stronger clinical claims.
"""


# ============================================================
# MASTER MARKDOWN PACKAGE
# ============================================================

def build_master_package(
    methods_text,
    results_text,
    discussion_text,
    evidence_text,
    claims_text,
    cohort_stats,
):

    package = f"""# Final Manuscript Evidence Package

## Study

Personalized longitudinal microbiome reference for prediction of future
microbiome trajectory shift.

---

# 1. Executive Summary

The current analysis evaluates whether a patient-specific microbiome
reference provides a useful predictive signal compared with a population
reference.

The final evidence class is:

**FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED**

The strict analysis uses patient-held-out validation and patient-level
inference.

Approximate strict evaluation cohort:

- Patients: {int(cohort_stats["n_patients"])}
- OOF rows: {int(cohort_stats["n_oof_rows"])}
- Paired observations: {int(cohort_stats["n_paired_observations"])}
- Primary models: Random Forest, Gradient Boosting, SVR, KNN

The target is future microbiome trajectory shift/anomaly behavior and
should not be described as a clinical IBD flare prediction endpoint.

---

# 2. Methods

{methods_text}

---

# 3. Results

{results_text}

---

# 4. Discussion and Limitations

{discussion_text}

---

# 5. Final Evidence Statement

{evidence_text}

---

# 6. Claim Safety Guide

{claims_text}

---

# 7. Publication Interpretation

The current evidence supports the following hierarchy:

1. **Descriptive evidence:** observed differences in prediction error.
2. **Robustness evidence:** direction examined across models and
   sensitivity analyses.
3. **Statistical evidence:** requires patient-level inferential support.
4. **Clinical evidence:** not established by the current target.

The current study reaches levels 1 and 2 and does not establish level 3
or 4 for clinical IBD flare prediction.

---

# 8. Recommended Overall Conclusion

The analysis suggests that patient-specific microbiome references may
capture useful information about individual longitudinal microbiome
dynamics. Under strict patient-held-out evaluation, the Personal
reference showed a favorable directional signal relative to the
Population reference across several primary models. However, the
patient-level statistical analyses did not establish a statistically
significant superiority of personalization.

These findings should therefore be interpreted as preliminary evidence
supporting further investigation rather than confirmation of a
generalizable personalization advantage.

Validation in a larger independent longitudinal cohort, ideally with
explicit clinical activity endpoints, is required before drawing
clinical conclusions.
"""

    return package


# ============================================================
# FIGURE 1 - EFFECT SIZES
# ============================================================

def create_effect_size_figure(effect_table):

    if effect_table.empty:
        log("Skipping effect-size figure: no data.")
        return

    required_cols = [
        "Model",
        "Delta_MAE_Personal_minus_Population",
        "Delta_RMSE_Personal_minus_Population",
    ]

    if not all(
        c in effect_table.columns
        for c in required_cols
    ):
        log(
            "Skipping effect-size figure: "
            "required columns unavailable."
        )
        return

    df = effect_table.copy()

    df = df[
        df["Model"].isin(PRIMARY_MODELS)
    ].copy()

    if df.empty:
        return

    models = df["Model"].tolist()

    x = np.arange(len(models))

    mae = df[
        "Delta_MAE_Personal_minus_Population"
    ].astype(float).values

    rmse = df[
        "Delta_RMSE_Personal_minus_Population"
    ].astype(float).values

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    width = 0.35

    ax.bar(
        x - width / 2,
        mae,
        width,
        label="ΔMAE",
    )

    ax.bar(
        x + width / 2,
        rmse,
        width,
        label="ΔRMSE",
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        models,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Personal − Population error difference"
    )

    ax.set_title(
        "Personal vs Population Reference: Effect Direction"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        FIGURE_DIR
        / "Figure_primary_effect_sizes.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    log(f"Saved figure: {path}")


# ============================================================
# FIGURE 2 - MODEL CONSISTENCY
# ============================================================

def create_consistency_figure(effect_table):

    if effect_table.empty:
        return

    df = effect_table.copy()

    df["MAE_favorable"] = (
        df[
            "Delta_MAE_Personal_minus_Population"
        ] < 0
    )

    df["RMSE_favorable"] = (
        df[
            "Delta_RMSE_Personal_minus_Population"
        ] < 0
    )

    df = df[
        df["Model"].isin(PRIMARY_MODELS)
    ].copy()

    if df.empty:
        return

    x = np.arange(len(df))

    mae_values = (
        df["MAE_favorable"]
        .astype(int)
        .values
    )

    rmse_values = (
        df["RMSE_favorable"]
        .astype(int)
        .values
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    width = 0.35

    ax.bar(
        x - width / 2,
        mae_values,
        width,
        label="MAE favorable",
    )

    ax.bar(
        x + width / 2,
        rmse_values,
        width,
        label="RMSE favorable",
    )

    ax.set_ylim(
        0,
        1.15,
    )

    ax.set_yticks(
        [0, 1]
    )

    ax.set_yticklabels(
        [
            "No",
            "Yes",
        ]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["Model"],
        rotation=20,
        ha="right",
    )

    ax.set_title(
        "Direction of Personalization Effect by Model"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        FIGURE_DIR
        / "Figure_model_consistency.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    log(f"Saved figure: {path}")


# ============================================================
# SAVE TABLES
# ============================================================

def save_table(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(
        path,
        index=False,
    )

    log(f"Saved table: {path}")


# ============================================================
# SAVE TEXT
# ============================================================

def save_text(text, filename):

    path = OUTPUT_DIR / filename

    path.write_text(
        text,
        encoding="utf-8",
    )

    log(f"Saved text: {path}")


# ============================================================
# BUILD PATIENT-LEVEL SUPPLEMENT
# ============================================================

def build_patient_level_supplement(data):

    df = data["step16_patient"].copy()

    if df.empty:
        df = data["step11_paired"].copy()

    if df.empty:
        return pd.DataFrame()

    return df.copy()


# ============================================================
# PACKAGE SUMMARY
# ============================================================

def build_summary_text(
    cohort_stats,
    effect_table,
    statistical_table,
    evidence_table,
):

    n_models = len(effect_table)

    mae_favorable = int(
        (
            effect_table[
                "Delta_MAE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    rmse_favorable = int(
        (
            effect_table[
                "Delta_RMSE_Personal_minus_Population"
            ] < 0
        ).sum()
    )

    statistical_count = 0

    if not statistical_table.empty:

        for _, row in statistical_table.iterrows():

            pvals = []

            for col in [
                "Adjusted_p",
                "Permutation_p",
                "Wilcoxon_p",
            ]:

                if col in statistical_table.columns:
                    value = row[col]

                    if pd.notna(value):
                        pvals.append(float(value))

            if pvals and min(pvals) < 0.05:
                statistical_count += 1

    text = f"""
STEP 18 FINAL MANUSCRIPT EVIDENCE PACKAGE
=========================================

Status
------
COMPLETED

Overall evidence class
----------------------
FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED

Strict evaluation
-----------------
Patients: {int(cohort_stats["n_patients"])}
OOF rows: {int(cohort_stats["n_oof_rows"])}
Paired observations: {int(cohort_stats["n_paired_observations"])}

Primary models
--------------
{", ".join(PRIMARY_MODELS)}

Personalization direction
-------------------------
Lower MAE in {mae_favorable}/{n_models} primary models.
Lower RMSE in {rmse_favorable}/{n_models} primary models.

Statistical confirmation
------------------------
Statistically supported primary models:
{statistical_count}/{n_models}

Interpretation
--------------
The Personal reference shows a favorable directional signal, but
statistical superiority over the Population reference is not established.

Clinical interpretation
-----------------------
The target is future microbiome trajectory shift/anomaly behavior.

The current analysis does NOT establish:
- clinical IBD flare prediction
- clinical remission prediction
- treatment response prediction
- clinical validation
- universal superiority of personalization

Recommended publication wording
--------------------------------
"Across strict patient-held-out evaluation, the patient-specific
microbiome reference showed a favorable but not statistically confirmed
performance signal relative to the population reference."

Generated outputs
-----------------
See:
- FINAL_MANUSCRIPT_EVIDENCE_PACKAGE.md
- Methods_Statistical_Analysis.md
- Results.md
- Discussion_and_Limitations.md
- Final_Evidence_Statement.md
- Claim_Safety_Guide.md
- publication CSV tables
- publication figures
"""

    return text


# ============================================================
# MAIN
# ============================================================

def main():

    data = load_all_inputs()

    # --------------------------------------------------------
    # Cohort
    # --------------------------------------------------------

    cohort_stats = derive_cohort_statistics(data)

    log("\n" + "=" * 72)
    log("COHORT SUMMARY")
    log("=" * 72)

    log(
        f"Patients: "
        f"{cohort_stats['n_patients']}"
    )

    log(
        f"OOF rows: "
        f"{cohort_stats['n_oof_rows']}"
    )

    log(
        f"Paired observations: "
        f"{cohort_stats['n_paired_observations']}"
    )

    # --------------------------------------------------------
    # Tables
    # --------------------------------------------------------

    log("\n" + "=" * 72)
    log("BUILDING PUBLICATION TABLES")
    log("=" * 72)

    primary_table = build_primary_model_table(
        data
    )

    effect_table = build_effect_size_table(
        data
    )

    statistical_table = build_statistical_table(
        data
    )

    consistency_table = build_consistency_table(
        data
    )

    claim_table = build_claim_safety_table(
        data
    )

    evidence_table = build_evidence_classification(
        primary_table,
        effect_table,
        statistical_table,
        cohort_stats,
    )

    patient_table = build_patient_level_supplement(
        data
    )

    # --------------------------------------------------------
    # Save tables
    # --------------------------------------------------------

    save_table(
        primary_table,
        "Table_1_primary_model_comparison.csv",
    )

    save_table(
        effect_table,
        "Table_2_patient_level_effects.csv",
    )

    save_table(
        statistical_table,
        "Table_3_statistical_tests.csv",
    )

    save_table(
        consistency_table,
        "Table_4_model_consistency.csv",
    )

    save_table(
        evidence_table,
        "Table_5_evidence_classification.csv",
    )

    save_table(
        patient_table,
        "Supplementary_Table_patient_level_metrics.csv",
    )

    save_table(
        claim_table,
        "Claim_Safety_Audit.csv",
    )

    # --------------------------------------------------------
    # Manuscript text
    # --------------------------------------------------------

    log("\n" + "=" * 72)
    log("BUILDING MANUSCRIPT TEXT")
    log("=" * 72)

    methods_text = build_methods_text(
        cohort_stats
    )

    results_text = build_results_text(
        primary_table,
        effect_table,
        statistical_table,
        cohort_stats,
    )

    discussion_text = build_discussion_text(
        effect_table,
        cohort_stats,
    )

    evidence_text = build_final_evidence_statement(
        effect_table,
        statistical_table,
        cohort_stats,
    )

    claims_text = build_claim_safety_guide()

    master_package = build_master_package(
        methods_text,
        results_text,
        discussion_text,
        evidence_text,
        claims_text,
        cohort_stats,
    )

    save_text(
        methods_text,
        "Methods_Statistical_Analysis.md",
    )

    save_text(
        results_text,
        "Results.md",
    )

    save_text(
        discussion_text,
        "Discussion_and_Limitations.md",
    )

    save_text(
        evidence_text,
        "Final_Evidence_Statement.md",
    )

    save_text(
        claims_text,
        "Claim_Safety_Guide.md",
    )

    save_text(
        master_package,
        "FINAL_MANUSCRIPT_EVIDENCE_PACKAGE.md",
    )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    log("\n" + "=" * 72)
    log("CREATING PUBLICATION FIGURES")
    log("=" * 72)

    create_effect_size_figure(
        effect_table
    )

    create_consistency_figure(
        effect_table
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_text = build_summary_text(
        cohort_stats,
        effect_table,
        statistical_table,
        evidence_table,
    )

    save_text(
        summary_text,
        "step18_package_summary.txt",
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    log("\n" + "=" * 72)
    log("STEP 18 COMPLETED")
    log("=" * 72)

    log(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    log(
        f"\nFigure directory:\n{FIGURE_DIR}"
    )

    log("\nFinal evidence class:")
    log(
        "FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED"
    )

    log("\nPrimary interpretation:")
    log(
        "Personalization shows a favorable directional signal, "
        "but statistical superiority is not established."
    )

    log("\nImportant:")
    log(
        "Do NOT describe this as validated clinical IBD flare prediction."
    )


if __name__ == "__main__":
    main()