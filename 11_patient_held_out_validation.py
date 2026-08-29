"""
11_patient_held_out_validation.py

STRICT PATIENT-HELD-OUT VALIDATION
----------------------------------

Purpose
-------
Provide a strict validation of population-level versus
patient-specific reference strategies.

This step is intentionally stricter than Step 10.

Main research question
----------------------
Does a temporally causal personal reference provide better
future microbiome trajectory prediction than a population
reference when the model is evaluated on completely unseen
patients?

Important
---------
The current endpoint is NOT clinical IBD flare prediction.

The prediction target is:

    FUTURE_MICROBIOME_SHIFT

defined as the Bray-Curtis distance between the current
microbiome observation and the patient's next available
observation.

Strict validation principles
-----------------------------

1. Patient-held-out evaluation:
   A patient is entirely assigned to either TRAIN or TEST.

2. No patient identity leakage:
   No observation from a test patient is used for model fitting.

3. Fold-local feature selection:
   The top variable microbiome features are selected using
   TRAINING observations only.

4. Fold-local population reference:
   The population reference is calculated using TRAINING
   patients only.

5. Temporally causal personal reference:
   For every observation, the personal reference uses only
   observations from the same patient occurring BEFORE the
   current observation.

6. Test-time personalization:
   For an unseen test patient, the personal reference may use
   that patient's earlier observations because these would be
   available at prediction time.

7. Future information is never used as an input feature.

Compared models
---------------

BASELINE
    microbiome features only

POPULATION
    microbiome features + population distance

PERSONAL
    microbiome features + personal distance

HYBRID
    microbiome features + population distance
    + personal distance

Models
------

- Random Forest
- Gradient Boosting
- SVR
- KNN
- MLP

Optional:
- XGBoost, if installed

Evaluation
----------

GroupKFold is used so that entire patients remain in one fold.

Metrics:

- MAE
- RMSE
- R2
- Spearman correlation

The script also reports:

- fold-level metrics
- out-of-fold predictions
- patient-level performance
- personal vs population paired comparison
- bootstrap confidence intervals for MAE difference
- bootstrap confidence intervals for RMSE difference

Output
------

longitudinal_output/
    patient_held_out_validation/
        strict_regression_results.csv
        strict_fold_results.csv
        strict_oof_predictions.csv
        strict_patient_summary.csv
        strict_paired_comparison.csv
        strict_summary.csv

longitudinal_eda_output/
    patient_held_out_validation/
        strict_model_comparison.png
        strict_reference_comparison.png
        strict_oof_predictions.png
"""

from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import braycurtis
from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "longitudinal_output"
    / "ibdmdb_longitudinal_mgx.csv"
)

STEP09_FILE = (
    BASE_DIR
    / "longitudinal_output"
    / "population_vs_personal"
    / "population_vs_personal_observations.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "longitudinal_output"
    / "patient_held_out_validation"
)

PLOT_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "patient_held_out_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# Number of microbiome features.
TOP_N_FEATURES = 100

# Number of patient-held-out folds.
N_SPLITS = 5

# Reproducibility.
RANDOM_STATE = 42

# Bootstrap iterations for paired differences.
N_BOOTSTRAP = 2000


# ============================================================
# WARNINGS
# ============================================================

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# ============================================================
# HELPERS
# ============================================================

def safe_bray_curtis(a, b):
    """
    Bray-Curtis distance with protection against zero vectors.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = np.nan_to_num(
        a,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    b = np.nan_to_num(
        b,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if np.all(a == 0) and np.all(b == 0):
        return 0.0

    return float(braycurtis(a, b))


def normalize_profile(x):
    """
    Convert abundance profile into relative abundance.
    """

    x = np.asarray(x, dtype=float)

    x = np.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    total = x.sum()

    if total <= 0:
        return x

    return x / total


def prepare_profiles(df, feature_columns):
    """
    Create normalized microbiome profiles.

    Missing values are replaced by zero before normalization.
    """

    raw = (
        df[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )

    profiles = np.vstack(
        [
            normalize_profile(row)
            for row in raw
        ]
    )

    return profiles


def compute_metrics(y_true, y_pred):
    """
    Calculate regression metrics.
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    if len(y_true) >= 3:
        rho, p_value = spearmanr(
            y_true,
            y_pred,
        )
    else:
        rho = np.nan
        p_value = np.nan

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
    }


def build_model_dictionary():
    """
    Models used in strict patient-held-out evaluation.
    """

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
        ),

        "SVR": Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "svr",
                    SVR(
                        C=1.0,
                        epsilon=0.05,
                        kernel="rbf",
                    ),
                ),
            ]
        ),

        "KNN": Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "knn",
                    KNeighborsRegressor(
                        n_neighbors=5,
                        weights="distance",
                    ),
                ),
            ]
        ),

        "MLP": Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(32,),
                        activation="relu",
                        solver="adam",
                        alpha=0.01,
                        learning_rate_init=0.001,
                        max_iter=2000,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    # --------------------------------------------------------
    # OPTIONAL XGBOOST
    # --------------------------------------------------------

    try:

        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        print(
            "\nXGBoost available: included."
        )

    except ImportError:

        print(
            "\nXGBoost not installed: skipped."
        )

    return models


def build_personal_reference(
    profiles,
    df,
    indices,
):
    """
    Build temporally causal personal references.

    For every observation, only observations occurring
    earlier for the same patient are allowed.

    IMPORTANT:
    This function does NOT use future observations.
    """

    personal_references = {}

    grouped = df.loc[
        indices
    ].groupby(
        "participant_id",
        sort=False,
    )

    for patient_id, group in grouped:

        patient_indices = (
            group.sort_values(
                "week_num"
            ).index.tolist()
        )

        history = []

        for idx in patient_indices:

            if len(history) == 0:

                personal_references[idx] = None

            else:

                reference = profiles[
                    history
                ].mean(axis=0)

                reference = normalize_profile(
                    reference
                )

                personal_references[idx] = (
                    reference
                )

            history.append(idx)

    return personal_references


def calculate_future_targets(
    profiles,
    df,
    indices,
):
    """
    Calculate future microbiome shift.

    Target =
        Bray-Curtis(current, next observation)

    Only the NEXT observation is used to construct the
    ground-truth target.
    """

    future_shift = {}

    grouped = df.loc[
        indices
    ].groupby(
        "participant_id",
        sort=False,
    )

    for patient_id, group in grouped:

        patient_indices = (
            group.sort_values(
                "week_num"
            ).index.tolist()
        )

        for position, idx in enumerate(
            patient_indices
        ):

            if position == len(patient_indices) - 1:

                future_shift[idx] = np.nan

            else:

                next_idx = patient_indices[
                    position + 1
                ]

                future_shift[idx] = (
                    safe_bray_curtis(
                        profiles[idx],
                        profiles[next_idx],
                    )
                )

    return future_shift


def create_fold_features(
    df,
    train_indices,
    test_indices,
):
    """
    Construct fold-specific features.

    VERY IMPORTANT:

    - Feature selection uses TRAIN only.
    - Population reference uses TRAIN only.
    - Personal reference is temporally causal.
    """

    # --------------------------------------------------------
    # IDENTIFY MICROBIOME FEATURES
    # --------------------------------------------------------

    metadata_columns = {
        "participant_id",
        "sample_id",
        "week_num",
        "diagnosis",
        "site",
        "subject",
        "timepoint",
        "date",
        "visit_num",
    }

    numeric_columns = (
        df.select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    candidate_features = [
        c
        for c in numeric_columns
        if c not in metadata_columns
    ]

    if not candidate_features:
        raise ValueError(
            "No microbiome numeric features found."
        )

    # --------------------------------------------------------
    # FOLD-LOCAL FEATURE SELECTION
    # --------------------------------------------------------

    train_variances = (
        df.loc[
            train_indices,
            candidate_features,
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .fillna(0.0)
        .var(
            axis=0
        )
    )

    top_features = (
        train_variances
        .sort_values(
            ascending=False
        )
        .head(TOP_N_FEATURES)
        .index
        .tolist()
    )

    # --------------------------------------------------------
    # PROFILES
    # --------------------------------------------------------

    train_profiles = prepare_profiles(
        df.loc[
            train_indices
        ],
        top_features,
    )

    test_profiles = prepare_profiles(
        df.loc[
            test_indices
        ],
        top_features,
    )

    # Map global dataframe index -> local profile index.
    train_position = {
        idx: pos
        for pos, idx in enumerate(
            train_indices
        )
    }

    test_position = {
        idx: pos
        for pos, idx in enumerate(
            test_indices
        )
    }

    # --------------------------------------------------------
    # POPULATION REFERENCE
    # --------------------------------------------------------
    #
    # CRITICAL:
    # Only TRAIN patients contribute.
    # --------------------------------------------------------

    population_reference = (
        train_profiles.mean(
            axis=0
        )
    )

    population_reference = normalize_profile(
        population_reference
    )

    # --------------------------------------------------------
    # PERSONAL REFERENCES
    # --------------------------------------------------------
    #
    # Build from complete dataframe history, but only
    # previous observations are allowed.
    #
    # For test patients, earlier test observations are
    # allowed because they represent historical information
    # available at prediction time.
    # --------------------------------------------------------

    all_indices = sorted(
        list(train_indices)
        + list(test_indices)
    )

    all_profiles = prepare_profiles(
        df.loc[
            all_indices
        ],
        top_features,
    )

    global_position = {
        idx: pos
        for pos, idx in enumerate(
            all_indices
        )
    }

    all_reference = {}

    grouped = df.loc[
        all_indices
    ].groupby(
        "participant_id",
        sort=False,
    )

    for patient_id, group in grouped:

        patient_indices = (
            group.sort_values(
                "week_num"
            ).index.tolist()
        )

        history = []

        for idx in patient_indices:

            if len(history) == 0:

                all_reference[idx] = None

            else:

                history_profiles = np.vstack(
                    [
                        all_profiles[
                            global_position[h]
                        ]
                        for h in history
                    ]
                )

                reference = (
                    history_profiles.mean(
                        axis=0
                    )
                )

                reference = normalize_profile(
                    reference
                )

                all_reference[idx] = (
                    reference
                )

            history.append(idx)

    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    all_targets = {}

    grouped = df.loc[
        all_indices
    ].groupby(
        "participant_id",
        sort=False,
    )

    for patient_id, group in grouped:

        patient_indices = (
            group.sort_values(
                "week_num"
            ).index.tolist()
        )

        for position, idx in enumerate(
            patient_indices
        ):

            if position == len(
                patient_indices
            ) - 1:

                all_targets[idx] = np.nan

            else:

                next_idx = patient_indices[
                    position + 1
                ]

                all_targets[idx] = (
                    safe_bray_curtis(
                        all_profiles[
                            global_position[idx]
                        ],
                        all_profiles[
                            global_position[next_idx]
                        ],
                    )
                )

    # --------------------------------------------------------
    # BUILD DISTANCES
    # --------------------------------------------------------

    def build_matrix(
        indices,
        profile_matrix,
    ):

        rows = []

        for local_pos, idx in enumerate(
            indices
        ):

            current = profile_matrix[
                local_pos
            ]

            population_distance = (
                safe_bray_curtis(
                    current,
                    population_reference,
                )
            )

            personal_reference = (
                all_reference.get(idx)
            )

            if personal_reference is None:

                personal_distance = np.nan

            else:

                personal_distance = (
                    safe_bray_curtis(
                        current,
                        personal_reference,
                    )
                )

            row = {
                "index": idx,
                "population_distance":
                    population_distance,
                "personal_distance":
                    personal_distance,
                "future_microbiome_shift":
                    all_targets.get(idx, np.nan),
            }

            for feature_pos, feature in enumerate(
                top_features
            ):

                row[
                    feature
                ] = current[feature_pos]

            rows.append(row)

        return pd.DataFrame(
            rows
        ).set_index(
            "index"
        )

    train_frame = build_matrix(
        train_indices,
        train_profiles,
    )

    test_frame = build_matrix(
        test_indices,
        test_profiles,
    )

    return (
        train_frame,
        test_frame,
        top_features,
    )


def add_reference_features(
    frame,
    reference_type,
    top_features,
):
    """
    Construct model matrix for a reference strategy.
    """

    feature_columns = list(
        top_features
    )

    if reference_type == "baseline":

        columns = feature_columns

    elif reference_type == "population":

        columns = (
            feature_columns
            + [
                "population_distance"
            ]
        )

    elif reference_type == "personal":

        columns = (
            feature_columns
            + [
                "personal_distance"
            ]
        )

    elif reference_type == "hybrid":

        columns = (
            feature_columns
            + [
                "population_distance",
                "personal_distance",
            ]
        )

    else:

        raise ValueError(
            f"Unknown reference type: "
            f"{reference_type}"
        )

    return frame[
        columns
    ].copy()


def bootstrap_difference(
    patient_table,
    metric_column,
    n_bootstrap=N_BOOTSTRAP,
):
    """
    Bootstrap paired patient-level difference:

        personal - population

    Negative MAE/RMSE difference favors personal.
    """

    if len(patient_table) < 2:
        return (
            np.nan,
            np.nan,
            np.nan,
        )

    values = (
        patient_table[
            metric_column
        ]
        .dropna()
        .values
    )

    if len(values) < 2:
        return (
            np.nan,
            np.nan,
            np.nan,
        )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    bootstrap_means = []

    for _ in range(
        n_bootstrap
    ):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )

        bootstrap_means.append(
            np.mean(sample)
        )

    bootstrap_means = np.asarray(
        bootstrap_means
    )

    lower = np.percentile(
        bootstrap_means,
        2.5,
    )

    upper = np.percentile(
        bootstrap_means,
        97.5,
    )

    return (
        float(np.mean(values)),
        float(lower),
        float(upper),
    )


# ============================================================
# START
# ============================================================

print(
    "=" * 70
)

print(
    "STEP 11 - STRICT PATIENT-HELD-OUT VALIDATION"
)

print(
    "=" * 70
)

print(
    f"\nOriginal longitudinal file:\n"
    f"{INPUT_FILE}"
)

print(
    f"\nStep 09 file:\n"
    f"{STEP09_FILE}"
)


# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Original longitudinal dataset not found:\n"
        f"{INPUT_FILE}"
    )

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"\nOriginal shape: {df.shape}"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "participant_id",
    "sample_id",
    "week_num",
    "diagnosis",
]

missing = [
    c
    for c in required_columns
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
    [
        "participant_id",
        "week_num",
        "sample_id",
    ]
).reset_index(
    drop=True
)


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
    "visit_num",
}

numeric_columns = (
    df.select_dtypes(
        include=[np.number]
    )
    .columns
    .tolist()
)

candidate_features = [
    c
    for c in numeric_columns
    if c not in metadata_columns
]

print(
    f"\nNumeric microbiome features available: "
    f"{len(candidate_features)}"
)

if not candidate_features:

    raise ValueError(
        "No microbiome numeric features available."
    )


# ============================================================
# PATIENT COVERAGE
# ============================================================

patient_counts = (
    df.groupby(
        "participant_id"
    )
    .size()
)

eligible_patients = (
    patient_counts[
        patient_counts >= 2
    ]
    .index
    .tolist()
)

df = df[
    df["participant_id"].isin(
        eligible_patients
    )
].copy()

df = df.reset_index(
    drop=True
)

print(
    f"\nPatients with >=2 observations: "
    f"{df['participant_id'].nunique()}"
)

print(
    f"Observations after eligibility filtering: "
    f"{len(df)}"
)


# ============================================================
# PATIENTS WITH PERSONAL REFERENCE
# ============================================================

#
# Every observation except a patient's first observation
# has a temporally valid personal reference.
#

personal_counts = (
    df.groupby(
        "participant_id"
    )
    .size()
)

eligible_patient_ids = (
    personal_counts[
        personal_counts >= 2
    ]
    .index
    .tolist()
)

df = df[
    df["participant_id"].isin(
        eligible_patient_ids
    )
].copy()

df = df.reset_index(
    drop=True
)


# ============================================================
# PATIENT-HELD-OUT SPLITS
# ============================================================

patient_ids = (
    df[
        "participant_id"
    ]
    .drop_duplicates()
    .values
)

if len(patient_ids) < N_SPLITS:

    raise ValueError(
        f"Only {len(patient_ids)} patients available "
        f"for {N_SPLITS}-fold validation."
    )

group_kfold = GroupKFold(
    n_splits=N_SPLITS
)


# ============================================================
# MODELS
# ============================================================

models = build_model_dictionary()

reference_types = [
    "baseline",
    "population",
    "personal",
    "hybrid",
]


# ============================================================
# STORAGE
# ============================================================

all_fold_results = []

all_oof_predictions = []

all_model_results = []


# ============================================================
# OUTER PATIENT-HELD-OUT LOOP
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PATIENT-HELD-OUT CROSS-VALIDATION"
)

print(
    "=" * 70
)


for fold_number, (
    train_positions,
    test_positions,
) in enumerate(
    group_kfold.split(
        df,
        groups=df[
            "participant_id"
        ],
    ),
    start=1,
):

    train_indices = (
        df.index[
            train_positions
        ]
        .tolist()
    )

    test_indices = (
        df.index[
            test_positions
        ]
        .tolist()
    )

    train_patients = (
        df.loc[
            train_indices,
            "participant_id",
        ]
        .unique()
    )

    test_patients = (
        df.loc[
            test_indices,
            "participant_id",
        ]
        .unique()
    )

    print(
        "\n" + "-" * 70
    )

    print(
        f"FOLD {fold_number}"
    )

    print(
        f"Training patients: "
        f"{len(train_patients)}"
    )

    print(
        f"Test patients: "
        f"{len(test_patients)}"
    )

    print(
        f"Training observations: "
        f"{len(train_indices)}"
    )

    print(
        f"Test observations: "
        f"{len(test_indices)}"
    )

    # --------------------------------------------------------
    # SANITY CHECK:
    # TRAIN AND TEST PATIENTS MUST NOT OVERLAP
    # --------------------------------------------------------

    overlap = set(
        train_patients
    ).intersection(
        set(test_patients)
    )

    if overlap:

        raise RuntimeError(
            f"Patient leakage detected in fold "
            f"{fold_number}: {overlap}"
        )

    # --------------------------------------------------------
    # BUILD FOLD-LOCAL DATA
    # --------------------------------------------------------

    (
        train_frame,
        test_frame,
        top_features,
    ) = create_fold_features(
        df,
        train_indices,
        test_indices,
    )

    print(
        f"Fold-local features: "
        f"{len(top_features)}"
    )

    # --------------------------------------------------------
    # VALID TARGET OBSERVATIONS
    # --------------------------------------------------------

    train_valid = train_frame[
        train_frame[
            "future_microbiome_shift"
        ].notna()
    ].copy()

    test_valid = test_frame[
        test_frame[
            "future_microbiome_shift"
        ].notna()
    ].copy()

    print(
        f"Training target observations: "
        f"{len(train_valid)}"
    )

    print(
        f"Test target observations: "
        f"{len(test_valid)}"
    )

    if len(train_valid) < 10:

        print(
            "WARNING: very small training fold."
        )

    # --------------------------------------------------------
    # REFERENCE STRATEGIES
    # --------------------------------------------------------

    for reference_type in reference_types:

        print(
            "\n" + "-" * 50
        )

        print(
            f"REFERENCE: "
            f"{reference_type.upper()}"
        )

        print(
            "-" * 50
        )

        X_train_full = add_reference_features(
            train_valid,
            reference_type,
            top_features,
        )

        X_test_full = add_reference_features(
            test_valid,
            reference_type,
            top_features,
        )

        y_train = train_valid[
            "future_microbiome_shift"
        ].values

        y_test = test_valid[
            "future_microbiome_shift"
        ].values

        # ----------------------------------------------------
        # REMOVE INVALID PERSONAL REFERENCE ROWS
        # ----------------------------------------------------

        train_valid_mask = (
            np.isfinite(
                X_train_full.values
            ).all(
                axis=1
            )
        )

        test_valid_mask = (
            np.isfinite(
                X_test_full.values
            ).all(
                axis=1
            )
        )

        X_train = (
            X_train_full
            .iloc[
                train_valid_mask
            ]
            .values
        )

        y_train_model = (
            y_train[
                train_valid_mask
            ]
        )

        X_test = (
            X_test_full
            .iloc[
                test_valid_mask
            ]
            .values
        )

        y_test_model = (
            y_test[
                test_valid_mask
            ]
        )

        test_indices_valid = (
            test_valid[
                test_valid_mask
            ]
            .index
            .tolist()
        )

        if len(X_train) == 0:
            continue

        if len(X_test) == 0:
            continue

        # ----------------------------------------------------
        # MODELS
        # ----------------------------------------------------

        for model_name, model_template in (
            models.items()
        ):

            print(
                f"\nModel: {model_name}"
            )

            model = clone(
                model_template
            )

            try:

                model.fit(
                    X_train,
                    y_train_model,
                )

                predictions = model.predict(
                    X_test
                )

                metrics = compute_metrics(
                    y_test_model,
                    predictions,
                )

                print(
                    f"  RMSE = "
                    f"{metrics['rmse']:.4f}"
                )

                print(
                    f"  R2   = "
                    f"{metrics['r2']:.4f}"
                )

                print(
                    f"  MAE  = "
                    f"{metrics['mae']:.4f}"
                )

                print(
                    f"  rho  = "
                    f"{metrics['spearman_rho']:.4f}"
                )

                # ------------------------------------------------
                # FOLD RESULTS
                # ------------------------------------------------

                fold_result = {
                    "fold": fold_number,
                    "reference_type":
                        reference_type,
                    "model":
                        model_name,
                    "n_train":
                        len(X_train),
                    "n_test":
                        len(X_test),
                    "train_patients":
                        len(train_patients),
                    "test_patients":
                        len(test_patients),
                    **metrics,
                }

                all_fold_results.append(
                    fold_result
                )

                # ------------------------------------------------
                # OOF PREDICTIONS
                # ------------------------------------------------

                for (
                    row_idx,
                    true_value,
                    predicted_value,
                ) in zip(
                    test_indices_valid,
                    y_test_model,
                    predictions,
                ):

                    all_oof_predictions.append(
                        {
                            "fold":
                                fold_number,
                            "participant_id":
                                df.loc[
                                    row_idx,
                                    "participant_id",
                                ],
                            "sample_id":
                                df.loc[
                                    row_idx,
                                    "sample_id",
                                ],
                            "week_num":
                                df.loc[
                                    row_idx,
                                    "week_num",
                                ],
                            "reference_type":
                                reference_type,
                            "model":
                                model_name,
                            "y_true":
                                true_value,
                            "y_pred":
                                predicted_value,
                        }
                    )

            except Exception as exc:

                print(
                    f"  ERROR: {exc}"
                )


# ============================================================
# DATAFRAMES
# ============================================================

fold_results_df = pd.DataFrame(
    all_fold_results
)

oof_df = pd.DataFrame(
    all_oof_predictions
)


# ============================================================
# OOF MODEL-LEVEL SUMMARY
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "OUT-OF-FOLD SUMMARY"
)

print(
    "=" * 70
)


if oof_df.empty:

    raise RuntimeError(
        "No out-of-fold predictions were generated."
    )


summary_rows = []

for (
    reference_type,
    model_name,
), group in oof_df.groupby(
    [
        "reference_type",
        "model",
    ]
):

    metrics = compute_metrics(
        group["y_true"].values,
        group["y_pred"].values,
    )

    summary_rows.append(
        {
            "reference_type":
                reference_type,
            "model":
                model_name,
            "n_oof":
                len(group),
            **metrics,
        }
    )

results_df = (
    pd.DataFrame(
        summary_rows
    )
    .sort_values(
        [
            "mae",
            "rmse",
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\n" + results_df.to_string(
        index=False
    )
)


# ============================================================
# PATIENT-LEVEL OOF PERFORMANCE
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PATIENT-LEVEL OOF PERFORMANCE"
)

print(
    "=" * 70
)


patient_rows = []

for (
    reference_type,
    model_name,
    patient_id,
), group in oof_df.groupby(
    [
        "reference_type",
        "model",
        "participant_id",
    ]
):

    if len(group) < 1:
        continue

    metrics = compute_metrics(
        group["y_true"].values,
        group["y_pred"].values,
    )

    patient_rows.append(
        {
            "reference_type":
                reference_type,
            "model":
                model_name,
            "participant_id":
                patient_id,
            "n_observations":
                len(group),
            **metrics,
        }
    )


patient_results_df = pd.DataFrame(
    patient_rows
)


# ============================================================
# PATIENT-LEVEL AGGREGATED RESULTS
# ============================================================

patient_summary_rows = []

for (
    reference_type,
    model_name,
), group in patient_results_df.groupby(
    [
        "reference_type",
        "model",
    ]
):

    patient_summary_rows.append(
        {
            "reference_type":
                reference_type,
            "model":
                model_name,
            "patients":
                group[
                    "participant_id"
                ].nunique(),
            "mean_patient_mae":
                group["mae"].mean(),
            "median_patient_mae":
                group["mae"].median(),
            "mean_patient_rmse":
                group["rmse"].mean(),
            "median_patient_rmse":
                group["rmse"].median(),
            "mean_patient_r2":
                group["r2"].mean(),
            "mean_patient_spearman":
                group[
                    "spearman_rho"
                ].mean(),
        }
    )

patient_summary_df = pd.DataFrame(
    patient_summary_rows
)


print(
    "\n"
    + patient_summary_df.to_string(
        index=False
    )
)


# ============================================================
# PAIRED PERSONAL VS POPULATION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PAIRED PATIENT COMPARISON"
)

print(
    "=" * 70
)


paired_rows = []

for model_name in sorted(
    oof_df["model"].unique()
):

    model_oof = oof_df[
        oof_df["model"]
        == model_name
    ]

    population = (
        model_oof[
            model_oof[
                "reference_type"
            ]
            == "population"
        ]
        .groupby(
            "participant_id"
        )
        .agg(
            population_mae=(
                "y_true",
                lambda x: np.nan,
            )
        )
    )

    # --------------------------------------------------------
    # Calculate patient-level MAE explicitly.
    # --------------------------------------------------------

    patient_metrics = []

    for (
        reference_type,
        patient_id,
    ), group in model_oof.groupby(
        [
            "reference_type",
            "participant_id",
        ]
    ):

        mae = mean_absolute_error(
            group["y_true"],
            group["y_pred"],
        )

        rmse = np.sqrt(
            mean_squared_error(
                group["y_true"],
                group["y_pred"],
            )
        )

        patient_metrics.append(
            {
                "reference_type":
                    reference_type,
                "participant_id":
                    patient_id,
                "mae":
                    mae,
                "rmse":
                    rmse,
            }
        )

    pm = pd.DataFrame(
        patient_metrics
    )

    personal_pm = pm[
        pm[
            "reference_type"
        ]
        == "personal"
    ][
        [
            "participant_id",
            "mae",
            "rmse",
        ]
    ].rename(
        columns={
            "mae":
                "personal_mae",
            "rmse":
                "personal_rmse",
        }
    )

    population_pm = pm[
        pm[
            "reference_type"
        ]
        == "population"
    ][
        [
            "participant_id",
            "mae",
            "rmse",
        ]
    ].rename(
        columns={
            "mae":
                "population_mae",
            "rmse":
                "population_rmse",
        }
    )

    paired = personal_pm.merge(
        population_pm,
        on="participant_id",
        how="inner",
    )

    if paired.empty:
        continue

    paired[
        "mae_difference_personal_minus_population"
    ] = (
        paired["personal_mae"]
        -
        paired["population_mae"]
    )

    paired[
        "rmse_difference_personal_minus_population"
    ] = (
        paired["personal_rmse"]
        -
        paired["population_rmse"]
    )

    mae_mean, mae_low, mae_high = (
        bootstrap_difference(
            paired[
                [
                    "mae_difference_personal_minus_population"
                ]
            ].rename(
                columns={
                    "mae_difference_personal_minus_population":
                        "difference"
                }
            ),
            "difference",
        )
    )

    rmse_mean, rmse_low, rmse_high = (
        bootstrap_difference(
            paired[
                [
                    "rmse_difference_personal_minus_population"
                ]
            ].rename(
                columns={
                    "rmse_difference_personal_minus_population":
                        "difference"
                }
            ),
            "difference",
        )
    )

    paired_rows.append(
        {
            "model":
                model_name,
            "paired_patients":
                len(paired),

            "mean_mae_difference_personal_minus_population":
                mae_mean,

            "mae_ci_lower":
                mae_low,

            "mae_ci_upper":
                mae_high,

            "mean_rmse_difference_personal_minus_population":
                rmse_mean,

            "rmse_ci_lower":
                rmse_low,

            "rmse_ci_upper":
                rmse_high,

            "personal_better_mae_patients":
                int(
                    (
                        paired[
                            "personal_mae"
                        ]
                        <
                        paired[
                            "population_mae"
                        ]
                    ).sum()
                ),

            "population_better_mae_patients":
                int(
                    (
                        paired[
                            "population_mae"
                        ]
                        <
                        paired[
                            "personal_mae"
                        ]
                    ).sum()
                ),
        }
    )


paired_summary_df = pd.DataFrame(
    paired_rows
)


print(
    "\n"
    + paired_summary_df.to_string(
        index=False
    )
)


# ============================================================
# REFERENCE-LEVEL OVERALL COMPARISON
# ============================================================

reference_summary_rows = []

for reference_type in [
    "baseline",
    "population",
    "personal",
    "hybrid",
]:

    subset = results_df[
        results_df[
            "reference_type"
        ]
        == reference_type
    ]

    if subset.empty:
        continue

    reference_summary_rows.append(
        {
            "reference_type":
                reference_type,
            "mean_model_mae":
                subset["mae"].mean(),
            "best_mae":
                subset["mae"].min(),
            "mean_model_rmse":
                subset["rmse"].mean(),
            "best_rmse":
                subset["rmse"].min(),
            "mean_model_r2":
                subset["r2"].mean(),
            "best_r2":
                subset["r2"].max(),
            "mean_model_spearman":
                subset[
                    "spearman_rho"
                ].mean(),
            "best_spearman":
                subset[
                    "spearman_rho"
                ].max(),
        }
    )


reference_summary_df = pd.DataFrame(
    reference_summary_rows
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_DIR
    / "strict_regression_results.csv",
    index=False,
)

fold_results_df.to_csv(
    OUTPUT_DIR
    / "strict_fold_results.csv",
    index=False,
)

oof_df.to_csv(
    OUTPUT_DIR
    / "strict_oof_predictions.csv",
    index=False,
)

patient_results_df.to_csv(
    OUTPUT_DIR
    / "strict_patient_results.csv",
    index=False,
)

patient_summary_df.to_csv(
    OUTPUT_DIR
    / "strict_patient_summary.csv",
    index=False,
)

paired_summary_df.to_csv(
    OUTPUT_DIR
    / "strict_paired_comparison.csv",
    index=False,
)

reference_summary_df.to_csv(
    OUTPUT_DIR
    / "strict_reference_summary.csv",
    index=False,
)


# ============================================================
# PLOT 1
# MODEL COMPARISON
# ============================================================

plt.figure(
    figsize=(11, 7)
)

plot_df = results_df.copy()

labels = (
    plot_df[
        "reference_type"
    ]
    + " - "
    + plot_df[
        "model"
    ]
)

plt.bar(
    labels,
    plot_df["mae"],
)

plt.ylabel(
    "Out-of-fold MAE"
)

plt.xlabel(
    "Reference / Model"
)

plt.title(
    "Strict Patient-Held-Out Model Comparison"
)

plt.xticks(
    rotation=75,
    ha="right",
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "strict_model_comparison.png",
    dpi=200,
)

plt.close()


# ============================================================
# PLOT 2
# POPULATION VS PERSONAL
# ============================================================

comparison_plot = (
    results_df[
        results_df[
            "reference_type"
        ].isin(
            [
                "population",
                "personal",
                "hybrid",
            ]
        )
    ]
    .copy()
)

if not comparison_plot.empty:

    pivot = comparison_plot.pivot(
        index="model",
        columns="reference_type",
        values="mae",
    )

    plt.figure(
        figsize=(10, 7)
    )

    for column in pivot.columns:

        plt.plot(
            pivot.index,
            pivot[column],
            marker="o",
            label=column,
        )

    plt.ylabel(
        "Out-of-fold MAE"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Strict Patient-Held-Out Reference Comparison"
    )

    plt.legend()

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "strict_reference_comparison.png",
        dpi=200,
    )

    plt.close()


# ============================================================
# PLOT 3
# OOF PREDICTIONS FOR BEST MODEL
# ============================================================

best_row = results_df.iloc[
    results_df["mae"].argmin()
]

best_reference = (
    best_row[
        "reference_type"
    ]
)

best_model = (
    best_row[
        "model"
    ]
)

best_oof = oof_df[
    (
        oof_df[
            "reference_type"
        ]
        == best_reference
    )
    &
    (
        oof_df[
            "model"
        ]
        == best_model
    )
].copy()

if not best_oof.empty:

    plt.figure(
        figsize=(9, 7)
    )

    plt.scatter(
        best_oof[
            "y_true"
        ],
        best_oof[
            "y_pred"
        ],
        alpha=0.7,
    )

    min_value = min(
        best_oof[
            "y_true"
        ].min(),
        best_oof[
            "y_pred"
        ].min(),
    )

    max_value = max(
        best_oof[
            "y_true"
        ].max(),
        best_oof[
            "y_pred"
        ].max(),
    )

    plt.plot(
        [
            min_value,
            max_value,
        ],
        [
            min_value,
            max_value,
        ],
        linestyle="--",
    )

    plt.xlabel(
        "Observed future microbiome shift"
    )

    plt.ylabel(
        "Predicted future microbiome shift"
    )

    plt.title(
        "Strict Patient-Held-Out "
        f"OOF Predictions: "
        f"{best_reference} / {best_model}"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR
        / "strict_oof_predictions.png",
        dpi=200,
    )

    plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FINAL STRICT VALIDATION SUMMARY"
)

print(
    "=" * 70
)

print(
    f"\nPatients evaluated: "
    f"{df['participant_id'].nunique()}"
)

print(
    f"Observations evaluated: "
    f"{len(df)}"
)

print(
    f"Patient-held-out folds: "
    f"{N_SPLITS}"
)

print(
    "\nBest models by reference:"
)

for reference_type in [
    "baseline",
    "population",
    "personal",
    "hybrid",
]:

    subset = results_df[
        results_df[
            "reference_type"
        ]
        == reference_type
    ]

    if subset.empty:
        continue

    best = subset.iloc[
        subset["mae"].argmin()
    ]

    print(
        f"\n{reference_type.upper()}:"
    )

    print(
        f"  Model = "
        f"{best['model']}"
    )

    print(
        f"  MAE = "
        f"{best['mae']:.4f}"
    )

    print(
        f"  RMSE = "
        f"{best['rmse']:.4f}"
    )

    print(
        f"  R2 = "
        f"{best['r2']:.4f}"
    )

    print(
        f"  Spearman rho = "
        f"{best['spearman_rho']:.4f}"
    )


# ============================================================
# INTERPRETATION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "INTERPRETATION"
)

print(
    "=" * 70
)

print(
    """
This validation is intentionally stricter than Step 10.

A favorable personalization result should satisfy more than
simply having a lower MAE on the pooled observations.

The strongest evidence would be:

1. Personal reference improves OOF MAE/RMSE over population.

2. The improvement persists across several models.

3. The improvement is also visible at the patient level.

4. The paired patient-level difference
   (personal - population) is consistently negative.

5. The bootstrap confidence interval for that paired
   difference does not strongly support zero.

6. The result remains present when completely unseen patients
   are used as test subjects.

If these conditions are satisfied, the evidence for the
patient-specific reference hypothesis becomes substantially
stronger.

This script still evaluates future microbiome trajectory
shift, not clinical IBD flare.
"""
)


# ============================================================
# SAVED FILES
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "SAVED FILES"
)

print(
    "=" * 70
)

print(
    OUTPUT_DIR
    / "strict_regression_results.csv"
)

print(
    OUTPUT_DIR
    / "strict_fold_results.csv"
)

print(
    OUTPUT_DIR
    / "strict_oof_predictions.csv"
)

print(
    OUTPUT_DIR
    / "strict_patient_results.csv"
)

print(
    OUTPUT_DIR
    / "strict_patient_summary.csv"
)

print(
    OUTPUT_DIR
    / "strict_paired_comparison.csv"
)

print(
    OUTPUT_DIR
    / "strict_reference_summary.csv"
)

print(
    PLOT_DIR
    / "strict_model_comparison.png"
)

print(
    PLOT_DIR
    / "strict_reference_comparison.png"
)

print(
    PLOT_DIR
    / "strict_oof_predictions.png"
)

print(
    "\nSTEP 11 COMPLETE."
)