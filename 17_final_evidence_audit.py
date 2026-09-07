"""
STEP 17 - FINAL EVIDENCE / MODEL AUDIT

Purpose
-------
Final audit of the personalization hypothesis using outputs from:

    Step 11 - strict patient-held-out validation
    Step 14 - sensitivity / robustness analysis
    Step 16 - publication-ready statistical analysis

Primary hypothesis
------------------
A patient-specific microbiome reference improves prediction of
future trajectory shift compared with a population reference.

Primary inferential unit
------------------------
Patient.

Primary comparison
------------------
Personal vs Population.

Primary models
--------------
Random Forest
Gradient Boosting
SVR
KNN

Important
---------
This step DOES NOT train new models.

It audits previously generated results and produces:
    - consistency checks
    - model ranking
    - evidence classification
    - primary evidence recommendation
    - publication-ready summary
    - final audit tables
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

BASE_DIR = Path(
    r"C:\Endava\EndevLocal\PersonalizedMicrobiome"
)

STEP11_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "patient_held_out_validation"
)

STEP14_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "sensitivity_robustness"
)

STEP16_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "final_publication_statistics"
)

OUTPUT_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "final_evidence_audit"
)

EDA_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "final_evidence_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EDA_DIR.mkdir(parents=True, exist_ok=True)


PRIMARY_MODELS = [
    "Random Forest",
    "Gradient Boosting",
    "SVR",
    "KNN",
]


# ================================================================
# HELPERS
# ================================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def find_column(df, candidates):
    """
    Return first matching column from candidates.
    """
    for c in candidates:
        if c in df.columns:
            return c
    return None


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan


def classify_direction(delta):
    if pd.isna(delta):
        return "UNKNOWN"

    if delta < 0:
        return "PERSONAL_BETTER"

    if delta > 0:
        return "POPULATION_BETTER"

    return "TIE"


def classify_statistical_support(p):
    if pd.isna(p):
        return "NOT_AVAILABLE"

    if p < 0.05:
        return "STATISTICALLY_SUPPORTED"

    return "NOT_STATISTICALLY_SUPPORTED"


# ================================================================
# LOAD STEP 16
# ================================================================

print_header("STEP 17 - FINAL EVIDENCE / MODEL AUDIT")

print("Base directory:")
print(BASE_DIR)

print("\nStep 11 directory:")
print(STEP11_DIR)

print("\nStep 14 directory:")
print(STEP14_DIR)

print("\nStep 16 directory:")
print(STEP16_DIR)

print("\nOutput directory:")
print(OUTPUT_DIR)


# ================================================================
# LOAD PRIMARY STATISTICS
# ================================================================

print_header("LOADING STEP 16 PRIMARY STATISTICS")

primary_file = (
    STEP16_DIR
    / "publication_primary_statistics.csv"
)

effect_file = (
    STEP16_DIR
    / "publication_effect_sizes.csv"
)

consistency_file = (
    STEP16_DIR
    / "publication_model_consistency.csv"
)

summary_file = (
    STEP16_DIR
    / "publication_final_summary.csv"
)


if not primary_file.exists():
    raise FileNotFoundError(
        f"Missing Step 16 file:\n{primary_file}"
    )

primary = pd.read_csv(primary_file)

print("Loaded:")
print(primary_file)

print("Shape:", primary.shape)

print("\nColumns:")
print(primary.columns.tolist())


# ================================================================
# NORMALIZE PRIMARY STATISTICS
# ================================================================

print_header("NORMALIZING PRIMARY STATISTICS")

model_col = find_column(
    primary,
    ["model", "Model"]
)

if model_col is None:
    raise ValueError(
        "Could not identify model column in Step 16 statistics."
    )

primary = primary.rename(
    columns={model_col: "model"}
)

primary = primary[
    primary["model"].isin(PRIMARY_MODELS)
].copy()

print("Primary models found:")
print(primary["model"].tolist())


# ------------------------------------------------
# Detect important statistical columns
# ------------------------------------------------

mae_delta_col = find_column(
    primary,
    [
        "mean_mae_difference_personal_minus_population",
        "delta_mae",
        "mae_difference",
        "mean_delta_mae",
    ],
)

rmse_delta_col = find_column(
    primary,
    [
        "mean_rmse_difference_personal_minus_population",
        "delta_rmse",
        "rmse_difference",
        "mean_delta_rmse",
    ],
)

mae_p_col = find_column(
    primary,
    [
        "mae_wilcoxon_p_adj",
        "mae_wilcoxon_p",
        "adjusted_mae_p",
        "mae_p_adjusted",
        "mae_p",
    ],
)

rmse_p_col = find_column(
    primary,
    [
        "rmse_wilcoxon_p_adj",
        "rmse_wilcoxon_p",
        "adjusted_rmse_p",
        "rmse_p_adjusted",
        "rmse_p",
    ],
)

if mae_delta_col is None:
    raise ValueError(
        "Could not identify MAE difference column."
    )

if rmse_delta_col is None:
    raise ValueError(
        "Could not identify RMSE difference column."
    )


primary["delta_mae"] = primary[mae_delta_col].apply(
    safe_float
)

primary["delta_rmse"] = primary[rmse_delta_col].apply(
    safe_float
)

if mae_p_col is not None:
    primary["mae_p"] = primary[mae_p_col].apply(
        safe_float
    )
else:
    primary["mae_p"] = np.nan

if rmse_p_col is not None:
    primary["rmse_p"] = primary[rmse_p_col].apply(
        safe_float
    )
else:
    primary["rmse_p"] = np.nan


# ================================================================
# LOAD STEP 14 ROBUSTNESS
# ================================================================

print_header("LOADING STEP 14 ROBUSTNESS")

robustness_file = (
    STEP14_DIR
    / "step14_final_robustness_summary.csv"
)

if not robustness_file.exists():
    raise FileNotFoundError(
        f"Missing Step 14 robustness file:\n"
        f"{robustness_file}"
    )

robustness = pd.read_csv(robustness_file)

print("Loaded:")
print(robustness_file)

print("Shape:", robustness.shape)

print("\nColumns:")
print(robustness.columns.tolist())


# ================================================================
# MERGE STEP 14 WITH STEP 16
# ================================================================

print_header("MERGING PUBLICATION AND ROBUSTNESS EVIDENCE")

robustness_model_col = find_column(
    robustness,
    ["model", "Model"]
)

if robustness_model_col is None:
    raise ValueError(
        "Could not identify model column in Step 14."
    )

robustness = robustness.rename(
    columns={robustness_model_col: "model"}
)

robustness = robustness[
    robustness["model"].isin(PRIMARY_MODELS)
].copy()

audit = primary.merge(
    robustness,
    on="model",
    how="left",
    suffixes=("_publication", "_robustness"),
)

print("Merged shape:", audit.shape)


# ================================================================
# MODEL-LEVEL EVIDENCE CLASSIFICATION
# ================================================================

print_header("CLASSIFYING MODEL-LEVEL EVIDENCE")


audit["mae_direction"] = audit["delta_mae"].apply(
    classify_direction
)

audit["rmse_direction"] = audit["delta_rmse"].apply(
    classify_direction
)

audit["mae_statistical_status"] = audit["mae_p"].apply(
    classify_statistical_support
)

audit["rmse_statistical_status"] = audit["rmse_p"].apply(
    classify_statistical_support
)


# ------------------------------------------------
# Robustness indicators
# ------------------------------------------------

if "personal_mae_win_rate" in audit.columns:
    audit["personal_mae_win_rate"] = pd.to_numeric(
        audit["personal_mae_win_rate"],
        errors="coerce"
    )

if "personal_rmse_win_rate" in audit.columns:
    audit["personal_rmse_win_rate"] = pd.to_numeric(
        audit["personal_rmse_win_rate"],
        errors="coerce"
    )


def evidence_class(row):

    mae_favorable = (
        row["delta_mae"] < 0
        if not pd.isna(row["delta_mae"])
        else False
    )

    rmse_favorable = (
        row["delta_rmse"] < 0
        if not pd.isna(row["delta_rmse"])
        else False
    )

    mae_sig = (
        row["mae_p"] < 0.05
        if not pd.isna(row["mae_p"])
        else False
    )

    rmse_sig = (
        row["rmse_p"] < 0.05
        if not pd.isna(row["rmse_p"])
        else False
    )

    if mae_sig or rmse_sig:
        return "STATISTICALLY_SUPPORTED"

    if mae_favorable and rmse_favorable:
        return "FAVORABLE_DIRECTION"

    if mae_favorable or rmse_favorable:
        return "MIXED_DIRECTION"

    return "NO_PERSONAL_ADVANTAGE"


audit["evidence_class"] = audit.apply(
    evidence_class,
    axis=1
)


# ================================================================
# MODEL RANKING
# ================================================================

print_header("MODEL RANKING")

ranking = audit.copy()

ranking["mae_rank"] = ranking[
    "delta_mae"
].rank(
    method="min",
    ascending=True
)

ranking["rmse_rank"] = ranking[
    "delta_rmse"
].rank(
    method="min",
    ascending=True
)

ranking["combined_rank"] = (
    ranking["mae_rank"]
    + ranking["rmse_rank"]
)

ranking = ranking.sort_values(
    "combined_rank"
)

print(
    ranking[
        [
            "model",
            "delta_mae",
            "delta_rmse",
            "mae_rank",
            "rmse_rank",
            "combined_rank",
            "evidence_class",
        ]
    ].to_string(index=False)
)


# ================================================================
# PRIMARY MODEL SELECTION
# ================================================================

print_header("PRIMARY MODEL SELECTION")

best_row = ranking.iloc[0]

primary_model = best_row["model"]

print("Best overall model by combined Personal-vs-Population")
print("effect ranking:")
print("  ", primary_model)

print(
    "\nImportant: this is a descriptive/model-selection result."
)

print(
    "It is NOT treated as evidence of statistical superiority."
)


# ================================================================
# CONSISTENCY ACROSS MODELS
# ================================================================

print_header("MODEL CONSISTENCY")

personal_better_mae = int(
    (audit["delta_mae"] < 0).sum()
)

personal_better_rmse = int(
    (audit["delta_rmse"] < 0).sum()
)

stat_mae = int(
    (audit["mae_p"] < 0.05).sum()
)

stat_rmse = int(
    (audit["rmse_p"] < 0.05).sum()
)

n_models = len(audit)

print(
    f"Personal lower MAE: "
    f"{personal_better_mae}/{n_models}"
)

print(
    f"Personal lower RMSE: "
    f"{personal_better_rmse}/{n_models}"
)

print(
    f"Statistically supported MAE advantage: "
    f"{stat_mae}/{n_models}"
)

print(
    f"Statistically supported RMSE advantage: "
    f"{stat_rmse}/{n_models}"
)


# ================================================================
# ROBUSTNESS CONSISTENCY
# ================================================================

print_header("ROBUSTNESS CONSISTENCY")

robust_mae_col = "personal_mae_win_rate"
robust_rmse_col = "personal_rmse_win_rate"

if robust_mae_col in audit.columns:

    robustness_mae_above_chance = int(
        (
            audit[robust_mae_col] > 0.5
        ).sum()
    )

else:
    robustness_mae_above_chance = 0


if robust_rmse_col in audit.columns:

    robustness_rmse_above_chance = int(
        (
            audit[robust_rmse_col] > 0.5
        ).sum()
    )

else:
    robustness_rmse_above_chance = 0


print(
    "Models with Personal MAE win rate > 50%:",
    f"{robustness_mae_above_chance}/{n_models}"
)

print(
    "Models with Personal RMSE win rate > 50%:",
    f"{robustness_rmse_above_chance}/{n_models}"
)


# ================================================================
# OVERALL EVIDENCE CLASS
# ================================================================

print_header("OVERALL EVIDENCE CLASSIFICATION")


if stat_mae > 0 or stat_rmse > 0:

    overall_class = (
        "STATISTICALLY_SUPPORTED_PERSONALIZATION_SIGNAL"
    )

elif (
    personal_better_mae >= 3
    and personal_better_rmse >= 3
):

    overall_class = (
        "FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED"
    )

elif (
    personal_better_mae >= 2
    or personal_better_rmse >= 2
):

    overall_class = (
        "MIXED_PERSONALIZATION_SIGNAL"
    )

else:

    overall_class = (
        "NO_ROBUST_PERSONALIZATION_ADVANTAGE"
    )


print(overall_class)


# ================================================================
# FINAL CLAIM SAFETY CHECK
# ================================================================

print_header("FINAL CLAIM SAFETY CHECK")

claim_checks = []

claim_checks.append({
    "claim": "Personal improves prediction",
    "allowed": stat_mae > 0 or stat_rmse > 0,
})

claim_checks.append({
    "claim": "Personal shows favorable direction",
    "allowed": (
        personal_better_mae >= 2
        or personal_better_rmse >= 2
    ),
})

claim_checks.append({
    "claim": "Personal is statistically superior",
    "allowed": (
        stat_mae > 0 or stat_rmse > 0
    ),
})

claim_checks.append({
    "claim": "Personalization is consistently better",
    "allowed": (
        personal_better_mae == n_models
        and personal_better_rmse == n_models
    ),
})


claim_df = pd.DataFrame(claim_checks)

print(claim_df.to_string(index=False))


# ================================================================
# PUBLICATION LANGUAGE
# ================================================================

print_header("GENERATING PUBLICATION LANGUAGE")


if overall_class == (
    "STATISTICALLY_SUPPORTED_PERSONALIZATION_SIGNAL"
):

    publication_conclusion = (
        "Across strict patient-held-out evaluation, "
        "the patient-specific microbiome reference demonstrated "
        "a statistically supported improvement over the "
        "population reference."
    )

elif overall_class == (
    "FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED"
):

    publication_conclusion = (
        "Across strict patient-held-out evaluation, "
        "the patient-specific microbiome reference showed a "
        "favorable but not statistically confirmed performance "
        "signal relative to the population reference. "
        "Personalization yielded lower prediction error for "
        f"{personal_better_mae} of {n_models} primary models "
        "for MAE and "
        f"{personal_better_rmse} of {n_models} models for RMSE; "
        "however, none of the primary model comparisons "
        "provided statistically supported evidence of superiority."
    )

elif overall_class == (
    "MIXED_PERSONALIZATION_SIGNAL"
):

    publication_conclusion = (
        "The patient-specific reference produced mixed "
        "performance relative to the population reference "
        "across primary models. The results do not provide "
        "consistent evidence of personalization superiority."
    )

else:

    publication_conclusion = (
        "The strict patient-held-out analysis did not provide "
        "robust evidence that the patient-specific reference "
        "outperformed the population reference."
    )


# ================================================================
# IMPORTANT TARGET DISCLAIMER
# ================================================================

target_statement = (
    "The prediction target was future microbiome trajectory "
    "shift / anomaly behavior. These analyses do not establish "
    "clinical IBD flare prediction."
)


# ================================================================
# SAVE MODEL AUDIT
# ================================================================

audit_file = (
    OUTPUT_DIR
    / "step17_model_evidence_audit.csv"
)

audit.to_csv(
    audit_file,
    index=False
)

print("\nSaved:")
print(audit_file)


# ================================================================
# SAVE MODEL RANKING
# ================================================================

ranking_file = (
    OUTPUT_DIR
    / "step17_model_ranking.csv"
)

ranking[
    [
        "model",
        "delta_mae",
        "delta_rmse",
        "mae_p",
        "rmse_p",
        "mae_rank",
        "rmse_rank",
        "combined_rank",
        "evidence_class",
    ]
].to_csv(
    ranking_file,
    index=False
)

print("Saved:")
print(ranking_file)


# ================================================================
# SAVE CLAIM AUDIT
# ================================================================

claim_file = (
    OUTPUT_DIR
    / "step17_claim_safety_audit.csv"
)

claim_df.to_csv(
    claim_file,
    index=False
)

print("Saved:")
print(claim_file)


# ================================================================
# SAVE FINAL EVIDENCE SUMMARY
# ================================================================

summary = pd.DataFrame(
    [
        {
            "overall_evidence_class": overall_class,
            "models_evaluated": n_models,
            "personal_lower_mae_models": personal_better_mae,
            "personal_lower_rmse_models": personal_better_rmse,
            "statistically_supported_mae_models": stat_mae,
            "statistically_supported_rmse_models": stat_rmse,
            "primary_model_by_effect_ranking": primary_model,
            "personal_mae_win_rate_models_above_50pct":
                robustness_mae_above_chance,
            "personal_rmse_win_rate_models_above_50pct":
                robustness_rmse_above_chance,
            "primary_inferential_unit": "patient",
            "primary_comparison": "Personal vs Population",
            "evaluation": "strict patient-held-out OOF",
            "prediction_target":
                "future microbiome trajectory shift / anomaly behavior",
        }
    ]
)

summary_file_out = (
    OUTPUT_DIR
    / "step17_final_evidence_summary.csv"
)

summary.to_csv(
    summary_file_out,
    index=False
)

print("Saved:")
print(summary_file_out)


# ================================================================
# SAVE PUBLICATION TEXT
# ================================================================

report_file = (
    OUTPUT_DIR
    / "step17_publication_evidence_statement.txt"
)

report_lines = []

report_lines.append(
    "STEP 17 - FINAL EVIDENCE / MODEL AUDIT"
)

report_lines.append("=" * 70)

report_lines.append(
    "\nPRIMARY HYPOTHESIS"
)

report_lines.append(
    "A patient-specific microbiome reference improves prediction "
    "of future trajectory shift compared with a population reference."
)

report_lines.append(
    "\nPRIMARY INFERENTIAL UNIT"
)

report_lines.append(
    "Patient."
)

report_lines.append(
    "\nPRIMARY COMPARISON"
)

report_lines.append(
    "Personal vs Population."
)

report_lines.append(
    "\nPRIMARY EVALUATION"
)

report_lines.append(
    "Strict patient-held-out out-of-fold predictions."
)

report_lines.append(
    "\nPRIMARY MODELS"
)

report_lines.append(
    ", ".join(PRIMARY_MODELS)
)

report_lines.append(
    "\nOVERALL EVIDENCE CLASS"
)

report_lines.append(
    overall_class
)

report_lines.append(
    "\nMODEL CONSISTENCY"
)

report_lines.append(
    f"Personal lower MAE in "
    f"{personal_better_mae}/{n_models} models."
)

report_lines.append(
    f"Personal lower RMSE in "
    f"{personal_better_rmse}/{n_models} models."
)

report_lines.append(
    f"Statistically supported MAE advantage in "
    f"{stat_mae}/{n_models} models."
)

report_lines.append(
    f"Statistically supported RMSE advantage in "
    f"{stat_rmse}/{n_models} models."
)

report_lines.append(
    "\nPRIMARY MODEL BY DESCRIPTIVE EFFECT RANKING"
)

report_lines.append(
    primary_model
)

report_lines.append(
    "\nPUBLICATION-READY CONCLUSION"
)

report_lines.append(
    publication_conclusion
)

report_lines.append(
    "\nTARGET DISCLAIMER"
)

report_lines.append(
    target_statement
)

report_lines.append(
    "\nIMPORTANT INTERPRETATION RULE"
)

report_lines.append(
    "A lower prediction error in several models is interpreted "
    "as a favorable personalization signal, but not as proof "
    "of superiority unless the inferential analysis supports "
    "the difference."
)

report_lines.append(
    "\nFINAL RECOMMENDATION"
)

if (
    stat_mae == 0
    and stat_rmse == 0
):

    report_lines.append(
        "Do NOT claim that personalization is statistically "
        "superior to the population reference."
    )

    report_lines.append(
        "Use language such as 'favorable signal', "
        "'suggestive improvement', or 'trend toward improved "
        "performance', while explicitly reporting that the "
        "difference was not statistically confirmed."
    )

else:

    report_lines.append(
        "Statistical evidence supports a personalization "
        "advantage for at least one primary metric/model."
    )


with open(
    report_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(report_lines)
    )

print("Saved:")
print(report_file)


# ================================================================
# OPTIONAL FIGURE
# ================================================================

print_header("CREATING FINAL EVIDENCE FIGURE")

try:

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    plot_df = ranking.copy()

    plot_df = plot_df.sort_values(
        "delta_mae"
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.barh(
        plot_df["model"],
        plot_df["delta_mae"]
    )

    ax.set_xlabel(
        "Personal − Population mean patient MAE"
    )

    ax.set_ylabel(
        "Model"
    )

    ax.set_title(
        "Final Personalization Evidence Audit"
    )

    fig.tight_layout()

    figure_file = (
        EDA_DIR
        / "step17_final_evidence_audit.png"
    )

    fig.savefig(
        figure_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:")
    print(figure_file)

except Exception as exc:

    print(
        "Figure creation skipped:",
        exc
    )


# ================================================================
# FINAL CONSOLE SUMMARY
# ================================================================

print_header("FINAL STEP 17 SUMMARY")

print(
    "Overall evidence class:"
)
print(
    f"  {overall_class}"
)

print(
    "\nModels evaluated:",
    n_models
)

print(
    "Personal lower MAE:",
    f"{personal_better_mae}/{n_models}"
)

print(
    "Personal lower RMSE:",
    f"{personal_better_rmse}/{n_models}"
)

print(
    "Statistically supported MAE advantage:",
    f"{stat_mae}/{n_models}"
)

print(
    "Statistically supported RMSE advantage:",
    f"{stat_rmse}/{n_models}"
)

print(
    "\nPrimary model by descriptive effect ranking:"
)

print(
    f"  {primary_model}"
)

print(
    "\nPublication conclusion:"
)

print(
    publication_conclusion
)

print(
    "\nTarget:"
)

print(
    target_statement
)

print(
    "\n" + "=" * 70
)

print(
    "STEP 17 COMPLETE."
)

print(
    "=" * 70
)