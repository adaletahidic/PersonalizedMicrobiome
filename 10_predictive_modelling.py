"""
STEP 10 - ACTUAL ML PREDICTIVE MODELLING

Goal
----
Predict FUTURE MICROBIOME SHIFT from the current microbiome state.

Main hypothesis
---------------
A patient-specific microbiome reference provides better predictive
information about future microbiome shifts than a population reference.

Fair comparison
---------------
Only the 93 observations for which BOTH population and personal
references are available are used.

Three feature configurations are compared:

1. Population:
       microbiome features + population distance

2. Personal:
       microbiome features + personal distance

3. Hybrid:
       microbiome features + population distance + personal distance

Models
------
Regression:
1. Random Forest
2. Gradient Boosting
3. Support Vector Regression (SVR)
4. KNN Regression
5. XGBoost
6. MLP
7. GNN
8. GAT

Classification:
9. Logistic Regression

Validation
----------
Patient-held-out GroupKFold.

No patient can occur in both train and test in the same fold.

Feature selection is performed ONLY on the training fold.
Scaling is fitted ONLY on the training fold.

The target is already temporally causal from Step 09:

    future_microbiome_shift(t)
        =
    Bray-Curtis(current_sample_t, next_available_sample)

Outputs
-------
longitudinal_output/
    predictive_modeling/
        regression_results.csv
        classification_results.csv
        model_predictions.csv
        feature_importance.csv
        fold_results.csv
        ml_summary.csv

longitudinal_eda_output/
    predictive_modeling/
        model_comparison.png
        reference_comparison.png
        best_model_predictions.png
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

LONGITUDINAL_DIR = (
    BASE_DIR / "longitudinal_output"
)

INPUT_FILE = (
    LONGITUDINAL_DIR
    / "ibdmdb_longitudinal_mgx.csv"
)

STEP09_FILE = (
    LONGITUDINAL_DIR
    / "population_vs_personal"
    / "population_vs_personal_observations.csv"
)

OUTPUT_DIR = (
    LONGITUDINAL_DIR
    / "predictive_modeling"
)

EDA_OUTPUT_DIR = (
    BASE_DIR
    / "longitudinal_eda_output"
    / "predictive_modeling"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EDA_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TOP_N_FEATURES = 100

N_SPLITS = 5

RANDOM_STATE = 42

TARGET_COLUMN = "future_microbiome_shift"

GROUP_COLUMN = "participant_id"

SAMPLE_COLUMN = "sample_id"

POPULATION_DISTANCE = "population_distance"

PERSONAL_DISTANCE = "personal_distance"


# ============================================================
# OPTIONAL LIBRARIES
# ============================================================

XGBOOST_AVAILABLE = False

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True

except ImportError:
    XGBOOST_AVAILABLE = False


TORCH_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True

except ImportError:
    TORCH_AVAILABLE = False


# ============================================================
# PRINT HELPERS
# ============================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# METRICS
# ============================================================

def calculate_regression_metrics(
    y_true,
    y_pred,
):
    """
    Calculate out-of-fold regression metrics.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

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

    if len(np.unique(y_pred)) > 1:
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
        "spearman_rho": float(rho)
        if not np.isnan(rho)
        else np.nan,
        "spearman_p": float(p_value)
        if not np.isnan(p_value)
        else np.nan,
    }


# ============================================================
# MICROBIOME FEATURE IDENTIFICATION
# ============================================================

def get_microbiome_columns(df):
    """
    Microbiome columns are taxonomy columns beginning with k__.

    This avoids accidentally using:
        week_num
        distances
        target
        other metadata
    as microbiome predictors.
    """

    columns = []

    for column in df.columns:

        if not isinstance(column, str):
            continue

        if not column.startswith("k__"):
            continue

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):
            columns.append(column)

    return columns


# ============================================================
# TRAINING-ONLY FEATURE SELECTION
# ============================================================

def select_top_features(
    X_train,
    n_features=TOP_N_FEATURES,
):
    """
    Select high-variance microbiome features.

    IMPORTANT:
    This is performed independently inside every training fold.

    Therefore the held-out patients do not influence feature selection.
    """

    variances = X_train.var(
        axis=0
    )

    selected = (
        variances
        .sort_values(
            ascending=False
        )
        .head(
            min(
                n_features,
                len(variances),
            )
        )
        .index
        .tolist()
    )

    return selected


# ============================================================
# FEATURE CONFIGURATIONS
# ============================================================

REFERENCE_CONFIGURATIONS = {
    "population": [
        POPULATION_DISTANCE
    ],
    "personal": [
        PERSONAL_DISTANCE
    ],
    "hybrid": [
        POPULATION_DISTANCE,
        PERSONAL_DISTANCE,
    ],
}


# ============================================================
# CLASSICAL REGRESSION MODELS
# ============================================================

def create_regression_models():

    models = {}

    models["Random Forest"] = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    models["Gradient Boosting"] = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=3,
        random_state=RANDOM_STATE,
    )

    models["SVR"] = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            SVR(
                kernel="rbf",
                C=10.0,
                epsilon=0.02,
            )
        ),
    ])

    models["KNN"] = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            KNeighborsRegressor(
                n_neighbors=7,
                weights="distance",
            )
        ),
    ])

    models["MLP"] = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            MLPRegressor(
                hidden_layer_sizes=(
                    64,
                    32,
                ),
                activation="relu",
                solver="adam",
                alpha=0.001,
                learning_rate_init=0.001,
                max_iter=1500,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            )
        ),
    ])

    if XGBOOST_AVAILABLE:

        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return models


# ============================================================
# GRAPH UTILITIES
# ============================================================

def build_feature_graph(
    X_train,
    n_neighbors=5,
):
    """
    Build a microbiome feature graph.

    Nodes:
        selected microbiome features

    Edges:
        strongest absolute correlations between features.

    IMPORTANT:
    The graph is constructed ONLY from training data.

    This graph is NOT a temporal graph.

    It represents relationships among microbiome features.
    """

    correlation = X_train.corr().abs()

    n_features = correlation.shape[0]

    adjacency = np.zeros(
        (
            n_features,
            n_features,
        ),
        dtype=np.float32,
    )

    values = correlation.values

    for i in range(n_features):

        row = values[i].copy()

        row[i] = 0.0

        neighbor_indices = np.argsort(
            row
        )[
            -min(
                n_neighbors,
                n_features - 1,
            ):
        ]

        for j in neighbor_indices:

            if row[j] > 0:

                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0

    # Self connections
    np.fill_diagonal(
        adjacency,
        1.0,
    )

    return adjacency


# ============================================================
# SIMPLE GCN
# ============================================================

if TORCH_AVAILABLE:

    class GraphConvolution(
        nn.Module
    ):
        """
        Simple graph convolution layer.
        """

        def __init__(
            self,
            in_features,
            out_features,
        ):

            super().__init__()

            self.linear = nn.Linear(
                in_features,
                out_features,
            )

        def forward(
            self,
            x,
            adjacency,
        ):

            h = self.linear(x)

            h = torch.bmm(
                adjacency,
                h,
            )

            return h


    class SimpleGNNRegressor(
        nn.Module
    ):
        """
        Graph-level regression model.

        No temporal attention.
        """

        def __init__(
            self,
            input_dim=2,
            hidden_dim=32,
        ):

            super().__init__()

            self.conv1 = GraphConvolution(
                input_dim,
                hidden_dim,
            )

            self.conv2 = GraphConvolution(
                hidden_dim,
                hidden_dim,
            )

            self.fc1 = nn.Linear(
                hidden_dim,
                32,
            )

            self.fc2 = nn.Linear(
                32,
                1,
            )

        def forward(
            self,
            x,
            adjacency,
        ):

            h = self.conv1(
                x,
                adjacency,
            )

            h = F.relu(h)

            h = self.conv2(
                h,
                adjacency,
            )

            h = F.relu(h)

            # Global mean pooling
            h = h.mean(
                dim=1
            )

            h = F.relu(
                self.fc1(h)
            )

            output = self.fc2(
                h
            )

            return output.squeeze(
                -1
            )


# ============================================================
# SIMPLE GRAPH ATTENTION NETWORK
# ============================================================

if TORCH_AVAILABLE:

    class SimpleGATLayer(
        nn.Module
    ):
        """
        Simple single-head graph attention layer.

        This is intentionally a non-temporal GAT.

        Temporal attention will be addressed in a later step.
        """

        def __init__(
            self,
            in_features,
            out_features,
        ):

            super().__init__()

            self.linear = nn.Linear(
                in_features,
                out_features,
                bias=False,
            )

            self.attention = nn.Parameter(
                torch.randn(
                    out_features * 2
                )
            )

            self.leaky_relu = nn.LeakyReLU(
                0.2
            )

        def forward(
            self,
            x,
            adjacency,
        ):

            h = self.linear(
                x
            )

            batch_size = h.shape[0]
            n_nodes = h.shape[1]

            h_i = h.unsqueeze(2).expand(
                -1,
                -1,
                n_nodes,
                -1,
            )

            h_j = h.unsqueeze(1).expand(
                -1,
                n_nodes,
                -1,
                -1,
            )

            combined = torch.cat(
                [
                    h_i,
                    h_j,
                ],
                dim=-1,
            )

            scores = torch.matmul(
                combined,
                self.attention,
            )

            scores = self.leaky_relu(
                scores
            )

            mask = (
                adjacency
                .unsqueeze(0)
                .expand(
                    batch_size,
                    -1,
                    -1,
                )
                > 0
            )

            scores = scores.masked_fill(
                ~mask,
                -9e15,
            )

            attention = torch.softmax(
                scores,
                dim=-1,
            )

            output = torch.bmm(
                attention,
                h,
            )

            return output


    class SimpleGATRegressor(
        nn.Module
    ):
        """
        Graph-level GAT regression.

        No temporal attention.
        """

        def __init__(
            self,
            input_dim=2,
            hidden_dim=32,
        ):

            super().__init__()

            self.gat1 = SimpleGATLayer(
                input_dim,
                hidden_dim,
            )

            self.gat2 = SimpleGATLayer(
                hidden_dim,
                hidden_dim,
            )

            self.fc1 = nn.Linear(
                hidden_dim,
                32,
            )

            self.fc2 = nn.Linear(
                32,
                1,
            )

        def forward(
            self,
            x,
            adjacency,
        ):

            h = self.gat1(
                x,
                adjacency,
            )

            h = F.elu(h)

            h = self.gat2(
                h,
                adjacency,
            )

            h = F.elu(h)

            h = h.mean(
                dim=1
            )

            h = F.relu(
                self.fc1(h)
            )

            output = self.fc2(
                h
            )

            return output.squeeze(
                -1
            )


# ============================================================
# GRAPH NORMALIZATION
# ============================================================

def normalize_adjacency(
    adjacency
):
    """
    GCN normalization:

        D^(-1/2) A D^(-1/2)
    """

    degree = adjacency.sum(
        axis=1
    )

    degree[
        degree == 0
    ] = 1.0

    d_inv_sqrt = (
        1.0
        / np.sqrt(degree)
    )

    normalized = (
        d_inv_sqrt[:, None]
        * adjacency
        * d_inv_sqrt[None, :]
    )

    return normalized.astype(
        np.float32
    )


# ============================================================
# GRAPH DATA PREPARATION
# ============================================================

def create_graph_tensor(
    X,
):
    """
    Convert feature matrix into graph node features.

    Every microbiome feature becomes one node.

    Node features:
        1. abundance
        2. normalized feature index

    Shape:

        observations x nodes x 2
    """

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    n_samples, n_features = X.shape

    index_feature = (
        np.arange(
            n_features,
            dtype=np.float32,
        )
        / max(
            1,
            n_features - 1,
        )
    )

    index_feature = np.tile(
        index_feature,
        (
            n_samples,
            1,
        )
    )

    graph_features = np.stack(
        [
            X,
            index_feature,
        ],
        axis=-1,
    )

    return graph_features.astype(
        np.float32
    )


# ============================================================
# TRAIN GRAPH MODEL
# ============================================================

def train_graph_model(
    model_type,
    X_train,
    y_train,
    X_test,
    adjacency,
    epochs=150,
):
    """
    Train a GNN or GAT.

    Training happens only on the training patients.
    """

    if not TORCH_AVAILABLE:
        return None

    device = torch.device(
        "cpu"
    )

    train_graph = create_graph_tensor(
        X_train
    )

    test_graph = create_graph_tensor(
        X_test
    )

    train_graph = torch.tensor(
        train_graph,
        dtype=torch.float32,
        device=device,
    )

    test_graph = torch.tensor(
        test_graph,
        dtype=torch.float32,
        device=device,
    )

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.float32,
        device=device,
    )

    adjacency_tensor = torch.tensor(
        adjacency,
        dtype=torch.float32,
        device=device,
    )

    if model_type == "GNN":

        adjacency_tensor = torch.tensor(
            normalize_adjacency(
                adjacency
            ),
            dtype=torch.float32,
            device=device,
        )

        model = SimpleGNNRegressor(
            input_dim=2,
            hidden_dim=32,
        ).to(device)

    elif model_type == "GAT":

        model = SimpleGATRegressor(
            input_dim=2,
            hidden_dim=32,
        ).to(device)

    else:

        raise ValueError(
            f"Unknown graph model: {model_type}"
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003,
        weight_decay=1e-4,
    )

    loss_function = nn.MSELoss()

    model.train()

    for _ in range(epochs):

        optimizer.zero_grad()

        predictions = model(
            train_graph,
            adjacency_tensor,
        )

        loss = loss_function(
            predictions,
            y_train_tensor,
        )

        loss.backward()

        optimizer.step()

    model.eval()

    with torch.no_grad():

        predictions = model(
            test_graph,
            adjacency_tensor,
        )

    return predictions.cpu().numpy()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def extract_feature_importance(
    model,
    feature_names,
):
    """
    Extract feature importance where available.
    """

    importances = None

    if hasattr(
        model,
        "feature_importances_"
    ):

        importances = (
            model.feature_importances_
        )

    elif hasattr(
        model,
        "named_steps"
    ):

        inner_model = model.named_steps.get(
            "model"
        )

        if inner_model is not None and hasattr(
            inner_model,
            "feature_importances_",
        ):

            importances = (
                inner_model
                .feature_importances_
            )

    if importances is None:
        return []

    return [
        {
            "feature": feature,
            "importance": float(
                importance
            ),
        }
        for feature, importance
        in zip(
            feature_names,
            importances,
        )
    ]


# ============================================================
# MAIN REGRESSION EXPERIMENT
# ============================================================

def run_regression_experiment(
    merged_df,
    microbiome_columns,
):
    """
    Main regression experiment.

    Patient-held-out GroupKFold.

    Three reference configurations:

        population
        personal
        hybrid

    Multiple ML models are tested.
    """

    print_header(
        "REGRESSION EXPERIMENT"
    )

    X_microbiome = merged_df[
        microbiome_columns
    ].copy()

    y = merged_df[
        TARGET_COLUMN
    ].values.astype(
        float
    )

    groups = merged_df[
        GROUP_COLUMN
    ].values

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    all_predictions = []

    fold_results = []

    feature_importance_rows = []

    models = create_regression_models()

    graph_models = []

    if TORCH_AVAILABLE:

        graph_models = [
            "GNN",
            "GAT",
        ]

        print(
            "\nPyTorch available."
        )

        print(
            "GNN and GAT will be evaluated."
        )

    else:

        print(
            "\nPyTorch not available."
        )

        print(
            "GNN and GAT will be skipped."
        )

    for reference_type, reference_columns in (
        REFERENCE_CONFIGURATIONS.items()
    ):

        print()
        print(
            "-" * 70
        )

        print(
            f"REFERENCE: {reference_type.upper()}"
        )

        print(
            "-" * 70
        )

        reference_matrix = merged_df[
            reference_columns
        ].values.astype(
            float
        )

        for model_name, model_template in models.items():

            print(
                f"\nModel: {model_name}"
            )

            y_true_all = []
            y_pred_all = []

            for fold_number, (
                train_idx,
                test_idx,
            ) in enumerate(
                group_kfold.split(
                    X_microbiome,
                    y,
                    groups,
                ),
                start=1,
            ):

                X_train_raw = (
                    X_microbiome.iloc[
                        train_idx
                    ]
                )

                X_test_raw = (
                    X_microbiome.iloc[
                        test_idx
                    ]
                )

                # --------------------------------------------
                # TRAINING-ONLY FEATURE SELECTION
                # --------------------------------------------

                selected_features = (
                    select_top_features(
                        X_train_raw
                    )
                )

                X_train_micro = (
                    X_train_raw[
                        selected_features
                    ]
                    .values
                )

                X_test_micro = (
                    X_test_raw[
                        selected_features
                    ]
                    .values
                )

                # --------------------------------------------
                # TRAINING-ONLY SCALING
                # --------------------------------------------

                scaler = StandardScaler()

                X_train_micro = (
                    scaler.fit_transform(
                        X_train_micro
                    )
                )

                X_test_micro = (
                    scaler.transform(
                        X_test_micro
                    )
                )

                # --------------------------------------------
                # REFERENCE DISTANCES
                # --------------------------------------------

                ref_train = (
                    reference_matrix[
                        train_idx
                    ]
                )

                ref_test = (
                    reference_matrix[
                        test_idx
                    ]
                )

                # --------------------------------------------
                # FINAL MODEL MATRIX
                # --------------------------------------------

                X_train = np.column_stack(
                    [
                        X_train_micro,
                        ref_train,
                    ]
                )

                X_test = np.column_stack(
                    [
                        X_test_micro,
                        ref_test,
                    ]
                )

                y_train = y[
                    train_idx
                ]

                y_test = y[
                    test_idx
                ]

                # --------------------------------------------
                # FIT MODEL
                # --------------------------------------------

                model = model_template

                model = (
                    model
                )

                model.fit(
                    X_train,
                    y_train,
                )

                prediction = model.predict(
                    X_test
                )

                # --------------------------------------------
                # SAVE PREDICTIONS
                # --------------------------------------------

                test_rows = merged_df.iloc[
                    test_idx
                ]

                for (
                    row_index,
                    (_, row),
                    actual,
                    predicted,
                ) in zip(
                    test_idx,
                    test_rows.iterrows(),
                    y_test,
                    prediction,
                ):

                    all_predictions.append({
                        "reference_type": reference_type,
                        "model": model_name,
                        "fold": fold_number,
                        "sample_id": row[
                            SAMPLE_COLUMN
                        ],
                        "participant_id": row[
                            GROUP_COLUMN
                        ],
                        "week_num": row[
                            "week_num"
                        ],
                        "actual": float(
                            actual
                        ),
                        "predicted": float(
                            predicted
                        ),
                    })

                y_true_all.extend(
                    y_test.tolist()
                )

                y_pred_all.extend(
                    prediction.tolist()
                )

                # --------------------------------------------
                # FOLD METRICS
                # --------------------------------------------

                fold_metric = (
                    calculate_regression_metrics(
                        y_test,
                        prediction,
                    )
                )

                fold_results.append({
                    "analysis": "regression",
                    "reference_type": reference_type,
                    "model": model_name,
                    "fold": fold_number,
                    "n_test": len(
                        y_test
                    ),
                    **fold_metric,
                })

                # --------------------------------------------
                # FEATURE IMPORTANCE
                # --------------------------------------------

                importance_rows = (
                    extract_feature_importance(
                        model,
                        selected_features
                        + reference_columns,
                    )
                )

                for item in importance_rows:

                    feature_importance_rows.append({
                        "reference_type": reference_type,
                        "model": model_name,
                        "fold": fold_number,
                        **item,
                    })

                print(
                    f"  Fold {fold_number}: "
                    f"RMSE={fold_metric['rmse']:.4f} "
                    f"R2={fold_metric['r2']:.4f}"
                )

            # --------------------------------------------
            # OUT-OF-FOLD PERFORMANCE
            # --------------------------------------------

            overall_metric = (
                calculate_regression_metrics(
                    y_true_all,
                    y_pred_all,
                )
            )

            fold_results.append({
                "analysis": "regression_overall",
                "reference_type": reference_type,
                "model": model_name,
                "fold": "OOF",
                "n_test": len(
                    y_true_all
                ),
                **overall_metric,
            })

            print(
                f"  OOF MAE  = "
                f"{overall_metric['mae']:.4f}"
            )

            print(
                f"  OOF RMSE = "
                f"{overall_metric['rmse']:.4f}"
            )

            print(
                f"  OOF R2   = "
                f"{overall_metric['r2']:.4f}"
            )

            print(
                f"  OOF rho  = "
                f"{overall_metric['spearman_rho']:.4f}"
            )

    # ========================================================
    # GRAPH MODELS
    # ========================================================

    for reference_type, reference_columns in (
        REFERENCE_CONFIGURATIONS.items()
    ):

        if not TORCH_AVAILABLE:
            break

        print()
        print(
            "-" * 70
        )

        print(
            f"GRAPH MODELS - {reference_type.upper()}"
        )

        print(
            "-" * 70
        )

        reference_matrix = merged_df[
            reference_columns
        ].values.astype(
            float
        )

        for graph_model_name in graph_models:

            print(
                f"\nModel: {graph_model_name}"
            )

            y_true_all = []
            y_pred_all = []

            for fold_number, (
                train_idx,
                test_idx,
            ) in enumerate(
                group_kfold.split(
                    X_microbiome,
                    y,
                    groups,
                ),
                start=1,
            ):

                X_train_raw = (
                    X_microbiome.iloc[
                        train_idx
                    ]
                )

                X_test_raw = (
                    X_microbiome.iloc[
                        test_idx
                    ]
                )

                selected_features = (
                    select_top_features(
                        X_train_raw
                    )
                )

                X_train = (
                    X_train_raw[
                        selected_features
                    ]
                    .values
                )

                X_test = (
                    X_test_raw[
                        selected_features
                    ]
                    .values
                )

                # Training-only scaling
                scaler = StandardScaler()

                X_train = (
                    scaler.fit_transform(
                        X_train
                    )
                )

                X_test = (
                    scaler.transform(
                        X_test
                    )
                )

                adjacency = build_feature_graph(
                    pd.DataFrame(
                        X_train,
                        columns=selected_features,
                    )
                )

                prediction = train_graph_model(
                    graph_model_name,
                    X_train,
                    y[
                        train_idx
                    ],
                    X_test,
                    adjacency,
                    epochs=150,
                )

                y_test = y[
                    test_idx
                ]

                y_true_all.extend(
                    y_test.tolist()
                )

                y_pred_all.extend(
                    prediction.tolist()
                )

                test_rows = merged_df.iloc[
                    test_idx
                ]

                for (
                    (_, row),
                    actual,
                    predicted,
                ) in zip(
                    test_rows.iterrows(),
                    y_test,
                    prediction,
                ):

                    all_predictions.append({
                        "reference_type": reference_type,
                        "model": graph_model_name,
                        "fold": fold_number,
                        "sample_id": row[
                            SAMPLE_COLUMN
                        ],
                        "participant_id": row[
                            GROUP_COLUMN
                        ],
                        "week_num": row[
                            "week_num"
                        ],
                        "actual": float(
                            actual
                        ),
                        "predicted": float(
                            predicted
                        ),
                    })

                fold_metric = (
                    calculate_regression_metrics(
                        y_test,
                        prediction,
                    )
                )

                fold_results.append({
                    "analysis": "regression",
                    "reference_type": reference_type,
                    "model": graph_model_name,
                    "fold": fold_number,
                    "n_test": len(
                        y_test
                    ),
                    **fold_metric,
                })

                print(
                    f"  Fold {fold_number}: "
                    f"RMSE={fold_metric['rmse']:.4f} "
                    f"R2={fold_metric['r2']:.4f}"
                )

            overall_metric = (
                calculate_regression_metrics(
                    y_true_all,
                    y_pred_all,
                )
            )

            fold_results.append({
                "analysis": "regression_overall",
                "reference_type": reference_type,
                "model": graph_model_name,
                "fold": "OOF",
                "n_test": len(
                    y_true_all
                ),
                **overall_metric,
            })

            print(
                f"  OOF MAE  = "
                f"{overall_metric['mae']:.4f}"
            )

            print(
                f"  OOF RMSE = "
                f"{overall_metric['rmse']:.4f}"
            )

            print(
                f"  OOF R2   = "
                f"{overall_metric['r2']:.4f}"
            )

            print(
                f"  OOF rho  = "
                f"{overall_metric['spearman_rho']:.4f}"
            )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    predictions_df = pd.DataFrame(
        all_predictions
    )

    predictions_file = (
        OUTPUT_DIR
        / "model_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False,
    )

    # ========================================================
    # SAVE FOLD RESULTS
    # ========================================================

    fold_results_df = pd.DataFrame(
        fold_results
    )

    fold_results_file = (
        OUTPUT_DIR
        / "fold_results.csv"
    )

    fold_results_df.to_csv(
        fold_results_file,
        index=False,
    )

    # ========================================================
    # OVERALL REGRESSION RESULTS
    # ========================================================

    regression_results = []

    overall_rows = fold_results_df[
        fold_results_df["analysis"]
        == "regression_overall"
    ]

    for _, row in overall_rows.iterrows():

        regression_results.append({
            "reference_type": row[
                "reference_type"
            ],
            "model": row[
                "model"
            ],
            "n": row[
                "n_test"
            ],
            "mae": row[
                "mae"
            ],
            "rmse": row[
                "rmse"
            ],
            "r2": row[
                "r2"
            ],
            "spearman_rho": row[
                "spearman_rho"
            ],
            "spearman_p": row[
                "spearman_p"
            ],
        })

    regression_results_df = pd.DataFrame(
        regression_results
    )

    regression_results_file = (
        OUTPUT_DIR
        / "regression_results.csv"
    )

    regression_results_df.to_csv(
        regression_results_file,
        index=False,
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    feature_importance_df = (
        pd.DataFrame(
            feature_importance_rows
        )
    )

    feature_importance_file = (
        OUTPUT_DIR
        / "feature_importance.csv"
    )

    feature_importance_df.to_csv(
        feature_importance_file,
        index=False,
    )

    return (
        regression_results_df,
        predictions_df,
        fold_results_df,
    )


# ============================================================
# CLASSIFICATION
# ============================================================

def run_classification_experiment(
    merged_df,
    microbiome_columns,
):
    """
    Logistic Regression classification.

    The binary target is defined separately within each training
    fold using the training-fold median future shift.

    Therefore the test fold is never used to determine the threshold.
    """

    print_header(
        "CLASSIFICATION EXPERIMENT"
    )

    X_microbiome = merged_df[
        microbiome_columns
    ].copy()

    y = merged_df[
        TARGET_COLUMN
    ].values.astype(
        float
    )

    groups = merged_df[
        GROUP_COLUMN
    ].values

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    classification_results = []

    classification_predictions = []

    for reference_type, reference_columns in (
        REFERENCE_CONFIGURATIONS.items()
    ):

        print()
        print(
            f"Reference: {reference_type.upper()}"
        )

        reference_matrix = merged_df[
            reference_columns
        ].values.astype(
            float
        )

        y_true_all = []
        y_prob_all = []
        y_pred_all = []

        for fold_number, (
            train_idx,
            test_idx,
        ) in enumerate(
            group_kfold.split(
                X_microbiome,
                y,
                groups,
            ),
            start=1,
        ):

            X_train_raw = (
                X_microbiome.iloc[
                    train_idx
                ]
            )

            X_test_raw = (
                X_microbiome.iloc[
                    test_idx
                ]
            )

            selected_features = (
                select_top_features(
                    X_train_raw
                )
            )

            X_train_micro = (
                X_train_raw[
                    selected_features
                ]
                .values
            )

            X_test_micro = (
                X_test_raw[
                    selected_features
                ]
                .values
            )

            scaler = StandardScaler()

            X_train_micro = (
                scaler.fit_transform(
                    X_train_micro
                )
            )

            X_test_micro = (
                scaler.transform(
                    X_test_micro
                )
            )

            X_train = np.column_stack(
                [
                    X_train_micro,
                    reference_matrix[
                        train_idx
                    ],
                ]
            )

            X_test = np.column_stack(
                [
                    X_test_micro,
                    reference_matrix[
                        test_idx
                    ],
                ]
            )

            # --------------------------------------------
            # TRAINING-ONLY TARGET THRESHOLD
            # --------------------------------------------

            threshold = np.median(
                y[
                    train_idx
                ]
            )

            y_train_binary = (
                y[
                    train_idx
                ]
                >= threshold
            ).astype(
                int
            )

            y_test_binary = (
                y[
                    test_idx
                ]
                >= threshold
            ).astype(
                int
            )

            # --------------------------------------------
            # LOGISTIC REGRESSION
            # --------------------------------------------

            model = Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    )
                ),
            ])

            model.fit(
                X_train,
                y_train_binary,
            )

            probabilities = (
                model.predict_proba(
                    X_test
                )[:, 1]
            )

            predictions = (
                probabilities
                >= 0.5
            ).astype(
                int
            )

            y_true_all.extend(
                y_test_binary.tolist()
            )

            y_prob_all.extend(
                probabilities.tolist()
            )

            y_pred_all.extend(
                predictions.tolist()
            )

            test_rows = merged_df.iloc[
                test_idx
            ]

            for (
                (_, row),
                actual,
                predicted,
                probability,
            ) in zip(
                test_rows.iterrows(),
                y_test_binary,
                predictions,
                probabilities,
            ):

                classification_predictions.append({
                    "reference_type": reference_type,
                    "model": "Logistic Regression",
                    "fold": fold_number,
                    "sample_id": row[
                        SAMPLE_COLUMN
                    ],
                    "participant_id": row[
                        GROUP_COLUMN
                    ],
                    "week_num": row[
                        "week_num"
                    ],
                    "actual_class": int(
                        actual
                    ),
                    "predicted_class": int(
                        predicted
                    ),
                    "probability_high_shift": float(
                        probability
                    ),
                    "training_threshold": float(
                        threshold
                    ),
                })

        y_true_all = np.asarray(
            y_true_all
        )

        y_prob_all = np.asarray(
            y_prob_all
        )

        y_pred_all = np.asarray(
            y_pred_all
        )

        # --------------------------------------------
        # METRICS
        # --------------------------------------------

        try:

            auc = roc_auc_score(
                y_true_all,
                y_prob_all,
            )

        except ValueError:

            auc = np.nan

        accuracy = accuracy_score(
            y_true_all,
            y_pred_all,
        )

        precision = precision_score(
            y_true_all,
            y_pred_all,
            zero_division=0,
        )

        recall = recall_score(
            y_true_all,
            y_pred_all,
            zero_division=0,
        )

        f1 = f1_score(
            y_true_all,
            y_pred_all,
            zero_division=0,
        )

        result = {
            "reference_type": reference_type,
            "model": "Logistic Regression",
            "n": len(
                y_true_all
            ),
            "roc_auc": auc,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        classification_results.append(
            result
        )

        print(
            f"  ROC-AUC  = {auc:.4f}"
        )

        print(
            f"  Accuracy = {accuracy:.4f}"
        )

        print(
            f"  F1       = {f1:.4f}"
        )

    classification_results_df = (
        pd.DataFrame(
            classification_results
        )
    )

    classification_predictions_df = (
        pd.DataFrame(
            classification_predictions
        )
    )

    classification_results_file = (
        OUTPUT_DIR
        / "classification_results.csv"
    )

    classification_results_df.to_csv(
        classification_results_file,
        index=False,
    )

    classification_predictions_df.to_csv(
        OUTPUT_DIR
        / "classification_predictions.csv",
        index=False,
    )

    return classification_results_df


# ============================================================
# PLOT MODEL COMPARISON
# ============================================================

def create_model_comparison_plot(
    regression_results_df,
):

    plt.figure(
        figsize=(
            14,
            8,
        )
    )

    plot_df = (
        regression_results_df
        .copy()
    )

    plot_df["label"] = (
        plot_df["model"]
        + " / "
        + plot_df["reference_type"]
    )

    plt.bar(
        np.arange(
            len(plot_df)
        ),
        plot_df["rmse"],
    )

    plt.xticks(
        np.arange(
            len(plot_df)
        ),
        plot_df["label"],
        rotation=75,
        ha="right",
    )

    plt.ylabel(
        "Out-of-fold RMSE"
    )

    plt.title(
        "Patient-Held-Out ML Model Comparison"
    )

    plt.tight_layout()

    output_file = (
        EDA_OUTPUT_DIR
        / "model_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
    )

    plt.close()

    return output_file


# ============================================================
# PLOT REFERENCE COMPARISON
# ============================================================

def create_reference_comparison_plot(
    regression_results_df,
):

    plt.figure(
        figsize=(
            12,
            7,
        )
    )

    for reference_type in [
        "population",
        "personal",
        "hybrid",
    ]:

        subset = (
            regression_results_df[
                regression_results_df[
                    "reference_type"
                ]
                == reference_type
            ]
        )

        if len(subset) == 0:
            continue

        x = np.arange(
            len(
                subset
            )
        )

        plt.plot(
            x,
            subset["rmse"].values,
            marker="o",
            label=reference_type,
        )

        plt.xticks(
            x,
            subset["model"].values,
            rotation=60,
            ha="right",
        )

    plt.ylabel(
        "Out-of-fold RMSE"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Population vs Personal vs Hybrid Reference"
    )

    plt.legend()

    plt.tight_layout()

    output_file = (
        EDA_OUTPUT_DIR
        / "reference_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
    )

    plt.close()

    return output_file


# ============================================================
# BEST MODEL PREDICTION PLOT
# ============================================================

def create_best_model_plot(
    regression_results_df,
    predictions_df,
):

    if len(
        regression_results_df
    ) == 0:

        return None

    best_index = (
        regression_results_df[
            "rmse"
        ]
        .idxmin()
    )

    best_row = (
        regression_results_df.loc[
            best_index
        ]
    )

    reference_type = (
        best_row[
            "reference_type"
        ]
    )

    model_name = (
        best_row[
            "model"
        ]
    )

    subset = predictions_df[
        (
            predictions_df[
                "reference_type"
            ]
            == reference_type
        )
        &
        (
            predictions_df[
                "model"
            ]
            == model_name
        )
    ]

    if len(subset) == 0:

        return None

    plt.figure(
        figsize=(
            9,
            8,
        )
    )

    plt.scatter(
        subset["actual"],
        subset["predicted"],
        alpha=0.7,
    )

    min_value = min(
        subset["actual"].min(),
        subset["predicted"].min(),
    )

    max_value = max(
        subset["actual"].max(),
        subset["predicted"].max(),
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
        "Actual future microbiome shift"
    )

    plt.ylabel(
        "Predicted future microbiome shift"
    )

    plt.title(
        f"Best Model: {model_name} / "
        f"{reference_type}"
    )

    plt.tight_layout()

    output_file = (
        EDA_OUTPUT_DIR
        / "best_model_predictions.png"
    )

    plt.savefig(
        output_file,
        dpi=200,
    )

    plt.close()

    return output_file


# ============================================================
# FINAL SUMMARY
# ============================================================

def create_ml_summary(
    regression_results_df,
    classification_results_df,
):

    summary_rows = []

    for _, row in (
        regression_results_df.iterrows()
    ):

        summary_rows.append({
            "analysis": "regression",
            "reference_type": row[
                "reference_type"
            ],
            "model": row[
                "model"
            ],
            "n": row[
                "n"
            ],
            "mae": row[
                "mae"
            ],
            "rmse": row[
                "rmse"
            ],
            "r2": row[
                "r2"
            ],
            "spearman_rho": row[
                "spearman_rho"
            ],
            "spearman_p": row[
                "spearman_p"
            ],
        })

    for _, row in (
        classification_results_df.iterrows()
    ):

        summary_rows.append({
            "analysis": "classification",
            "reference_type": row[
                "reference_type"
            ],
            "model": row[
                "model"
            ],
            "n": row[
                "n"
            ],
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "roc_auc": row[
                "roc_auc"
            ],
            "accuracy": row[
                "accuracy"
            ],
            "precision": row[
                "precision"
            ],
            "recall": row[
                "recall"
            ],
            "f1": row[
                "f1"
            ],
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_file = (
        OUTPUT_DIR
        / "ml_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    return summary_df


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        "STEP 10 - ACTUAL ML PREDICTIVE MODELLING"
    )

    print(
        f"Input file:\n{INPUT_FILE}"
    )

    print(
        f"Step 09 file:\n{STEP09_FILE}"
    )

    print()

    # ========================================================
    # CHECK INPUTS
    # ========================================================

    if not INPUT_FILE.exists():

        print(
            "ERROR: longitudinal input file not found."
        )

        return

    if not STEP09_FILE.exists():

        print(
            "ERROR: Step 09 output file not found:"
        )

        print(
            STEP09_FILE
        )

        print()

        print(
            "Please run:"
        )

        print(
            "python 09_population_vs_personal_comparison.py"
        )

        return

    # ========================================================
    # LOAD MAIN LONGITUDINAL DATA
    # ========================================================

    longitudinal_df = pd.read_csv(
        INPUT_FILE
    )

    print(
        f"Longitudinal shape: "
        f"{longitudinal_df.shape}"
    )

    # ========================================================
    # LOAD STEP 09
    # ========================================================

    step09_df = pd.read_csv(
        STEP09_FILE
    )

    print(
        f"Step 09 shape: "
        f"{step09_df.shape}"
    )

    required_columns = [
        GROUP_COLUMN,
        SAMPLE_COLUMN,
        "week_num",
        TARGET_COLUMN,
        POPULATION_DISTANCE,
        PERSONAL_DISTANCE,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in step09_df.columns
    ]

    if missing_columns:

        print(
            "\nERROR: Step 09 output is missing:"
        )

        for column in missing_columns:
            print(
                f"  - {column}"
            )

        return

    # ========================================================
    # FAIR PAIRED DATASET
    # ========================================================

    paired_df = (
        step09_df[
            required_columns
        ]
        .dropna()
        .copy()
    )

    # Both references must exist
    paired_df = paired_df[
        paired_df[
            POPULATION_DISTANCE
        ].notna()
        &
        paired_df[
            PERSONAL_DISTANCE
        ].notna()
        &
        paired_df[
            TARGET_COLUMN
        ].notna()
    ].copy()

    print()
    print(
        "=" * 70
    )

    print(
        "FAIR PAIRED DATASET"
    )

    print(
        "=" * 70
    )

    print(
        f"Observations: "
        f"{len(paired_df)}"
    )

    print(
        f"Patients: "
        f"{paired_df[GROUP_COLUMN].nunique()}"
    )

    # ========================================================
    # MERGE WITH MICROBIOME FEATURES
    # ========================================================

    microbiome_columns = (
        get_microbiome_columns(
            longitudinal_df
        )
    )

    print(
        f"\nMicrobiome features available: "
        f"{len(microbiome_columns)}"
    )

    feature_columns = [
        SAMPLE_COLUMN
    ] + microbiome_columns

    microbiome_df = (
        longitudinal_df[
            feature_columns
        ]
        .drop_duplicates(
            subset=[
                SAMPLE_COLUMN
            ]
        )
    )

    merged_df = paired_df.merge(
        microbiome_df,
        on=SAMPLE_COLUMN,
        how="inner",
    )

    print(
        f"Merged ML dataset: "
        f"{merged_df.shape}"
    )

    # ========================================================
    # FINAL CLEANUP
    # ========================================================

    merged_df = merged_df.dropna(
        subset=microbiome_columns
    ).copy()

    print(
        f"After microbiome completeness check: "
        f"{merged_df.shape}"
    )

    print()

    if (
        merged_df[
            GROUP_COLUMN
        ].nunique()
        < N_SPLITS
    ):

        print(
            "ERROR: Not enough patients for GroupKFold."
        )

        return

    # ========================================================
    # RUN REGRESSION
    # ========================================================

    (
        regression_results_df,
        predictions_df,
        fold_results_df,
    ) = run_regression_experiment(
        merged_df,
        microbiome_columns,
    )

    # ========================================================
    # RUN CLASSIFICATION
    # ========================================================

    classification_results_df = (
        run_classification_experiment(
            merged_df,
            microbiome_columns,
        )
    )

    # ========================================================
    # CREATE SUMMARY
    # ========================================================

    summary_df = create_ml_summary(
        regression_results_df,
        classification_results_df,
    )

    # ========================================================
    # CREATE PLOTS
    # ========================================================

    print_header(
        "CREATING PLOTS"
    )

    model_plot = (
        create_model_comparison_plot(
            regression_results_df
        )
    )

    reference_plot = (
        create_reference_comparison_plot(
            regression_results_df
        )
    )

    best_plot = (
        create_best_model_plot(
            regression_results_df,
            predictions_df,
        )
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print_header(
        "FINAL ML SUMMARY"
    )

    print(
        regression_results_df[
            [
                "reference_type",
                "model",
                "mae",
                "rmse",
                "r2",
                "spearman_rho",
                "spearman_p",
            ]
        ]
        .sort_values(
            "rmse"
        )
        .to_string(
            index=False
        )
    )

    # ========================================================
    # BEST MODELS
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "BEST MODEL PER REFERENCE"
    )

    print(
        "=" * 70
    )

    for reference_type in [
        "population",
        "personal",
        "hybrid",
    ]:

        subset = (
            regression_results_df[
                regression_results_df[
                    "reference_type"
                ]
                == reference_type
            ]
        )

        if len(subset) == 0:
            continue

        best = subset.loc[
            subset[
                "rmse"
            ].idxmin()
        ]

        print()
        print(
            f"{reference_type.upper()}:"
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
            f"  R² = "
            f"{best['r2']:.4f}"
        )

        print(
            f"  Spearman rho = "
            f"{best['spearman_rho']:.4f}"
        )

    # ========================================================
    # FILES
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "SAVED FILES"
    )

    print(
        "=" * 70
    )

    print(
        OUTPUT_DIR
        / "regression_results.csv"
    )

    print(
        OUTPUT_DIR
        / "classification_results.csv"
    )

    print(
        OUTPUT_DIR
        / "classification_predictions.csv"
    )

    print(
        OUTPUT_DIR
        / "model_predictions.csv"
    )

    print(
        OUTPUT_DIR
        / "feature_importance.csv"
    )

    print(
        OUTPUT_DIR
        / "fold_results.csv"
    )

    print(
        OUTPUT_DIR
        / "ml_summary.csv"
    )

    print()

    print(
        model_plot
    )

    print(
        reference_plot
    )

    if best_plot is not None:
        print(
            best_plot
        )

    print()

    print(
        "STEP 10 COMPLETE."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()