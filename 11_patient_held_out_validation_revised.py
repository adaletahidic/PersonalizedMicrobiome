#!/usr/bin/env python3
"""Revised Step 11: matched patient-held-out trajectory evaluation.

Run in the original project folder:
    python 11_patient_held_out_validation_revised.py

Input: longitudinal_output/ibdmdb_longitudinal_mgx.csv
Outputs: longitudinal_output/patient_held_out_validation_revised/<run-id>/

This is a revised analysis, not a reproduction of the old numerical results.
The default fixed panel contains species-level taxonomy columns only. Genus
can be selected explicitly. No fallback to mixed taxonomy or numeric metadata.
The panel defines both the target and reference distances before CV; training
variance selection changes only the composition predictors. The target is
Bray-Curtis(current, next distinct-week visit). Same-week samples are averaged
as normalized profiles after identical repeated sample records are deduplicated.

All representations use exactly the same eligible training/test visits. Test
patients' strictly earlier profiles are available for references/history only;
their future targets are never input features. Future sampling gaps are used
only in a labelled retrospective correlation sensitivity analysis.

Four primary models use fixed hyperparameters, not nested tuning. Primary
Personal-Population inference is adjusted across four models within each error
metric. All additional contrasts are exploratory and adjusted together within
each error metric. Bootstrap intervals condition on the fitted OOF predictions;
they do not refit the learning pipeline. No result is forced to be favorable.

The revised output directory must not be passed to old Steps 12-18 without
checking their matching, paths, aggregation and manuscript-number logic.
Requires Python 3.9+, numpy, pandas, scipy, scikit-learn and matplotlib.
"""

import argparse
import hashlib
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial.distance import braycurtis
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


PRIMARY_MODELS = ("Random Forest", "Gradient Boosting", "SVR", "KNN")
REFERENCE_EXTRAS = {
    "baseline": [],
    "population": ["population_distance"],
    "personal": ["personal_distance"],
    "hybrid": ["population_distance", "personal_distance"],
    "last_sample": ["last_shift"],
    "history": ["last_shift", "historical_mean_shift", "previous_gap_weeks"],
}
NAIVE_REFERENCES = ("naive_last_shift", "naive_historical_mean", "naive_training_mean")
METADATA_COLUMNS = {
    "participant_id", "sample_id", "week_num", "visit_num", "diagnosis",
    "site", "subject", "timepoint", "date", "metadata_row", "metadata_column",
    "mgx_column", "mgx_column_x", "mgx_column_y", "unit_id", "fold",
    "future_microbiome_shift", "population_distance", "personal_distance",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent
    parser.add_argument("--input", type=Path,
                        default=root / "longitudinal_output" / "ibdmdb_longitudinal_mgx.csv")
    parser.add_argument("--output", type=Path,
                        default=root / "longitudinal_output" / "patient_held_out_validation_revised")
    parser.add_argument("--taxon-level", choices=("species", "genus"), default="species")
    parser.add_argument("--feature-list", type=Path, help="Optional text file: one fixed-panel column name per line.")
    parser.add_argument("--features", type=int, default=100)
    parser.add_argument("--min-history", type=int, default=1,
                        help="Required number of strictly earlier distinct-week visits.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--same-week", choices=("aggregate", "error"), default="aggregate")
    parser.add_argument("--include-mlp", action="store_true", help="Exploratory only; no internal random early-stopping split.")
    parser.add_argument("--include-xgboost", action="store_true", help="Exploratory only; requires xgboost.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if min(args.features, args.min_history, args.bootstrap, args.permutations, args.trees) < 1:
        parser.error("Feature/history/resampling/tree counts must be positive.")
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    return args


def fixed_panel_columns(df, level, feature_list=None):
    if feature_list is not None:
        columns = [s.strip() for s in feature_list.read_text(encoding="utf-8-sig").splitlines()
                   if s.strip() and not s.lstrip().startswith("#")]
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column names in --feature-list.")
        missing = sorted(set(columns) - set(df.columns))
        if missing:
            raise ValueError("Fixed-panel columns missing from input: " + ", ".join(missing[:10]))
        if set(columns) & METADATA_COLUMNS:
            raise ValueError("Metadata/derived columns cannot define a microbiome panel.")
    else:
        rank = "s__" if level == "species" else "g__"
        columns = [str(c) for c in df.columns
                   if str(c).split("|")[-1].startswith(rank)]
    if not columns:
        example = [str(c) for c in df.columns if "__" in str(c)][:5]
        raise ValueError(
            f"No {level}-level terminal taxonomy columns found. Example taxonomy names: {example}. "
            "Check the input/header; choose --taxon-level genus only if scientifically intended, "
            "or provide an explicitly defined --feature-list. There is no numeric-column fallback.")
    return columns


def load_visits(input_path, level, feature_list=None, same_week="aggregate"):
    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    required = {"participant_id", "sample_id", "week_num"}
    if not required <= set(df.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(df.columns))}")
    qc = {"input_rows": len(df), "input_patients": int(df.participant_id.nunique()),
          "input_columns": len(df.columns), "same_week_policy": same_week}
    for column in ("participant_id", "sample_id"):
        if df[column].isna().any():
            raise ValueError(f"Missing {column}; resolve the sample mapping first.")
        df[column] = df[column].astype(str).str.strip()
        if df[column].eq("").any():
            raise ValueError(f"Empty {column}.")
    df["week_num"] = pd.to_numeric(df.week_num, errors="raise")
    if not np.isfinite(df.week_num.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite week_num; resolve visit timing first.")
    if "diagnosis" not in df:
        df["diagnosis"] = "unknown"
    if df.groupby("sample_id").participant_id.nunique().gt(1).any():
        raise ValueError("A sample_id maps to multiple patients; resolve mapping first.")
    columns = fixed_panel_columns(df, level, feature_list)
    numeric = df[columns].apply(pd.to_numeric, errors="raise")
    qc["missing_abundances_replaced_by_zero"] = int(numeric.isna().sum().sum())
    df[columns] = numeric.fillna(0.0)
    values = df[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Abundances must be finite and nonnegative; do not use CLR values here.")
    duplicated = df.duplicated(["participant_id", "sample_id"], keep=False)
    for _, group in df[duplicated].groupby(["participant_id", "sample_id"], sort=False):
        if (group.week_num.nunique() != 1 or group.diagnosis.dropna().nunique() > 1
                or not np.allclose(group[columns].to_numpy(), group[columns].iloc[0].to_numpy(),
                                   rtol=1e-12, atol=1e-12)):
            raise ValueError("Conflicting repeated records for a sample_id; resolve mapping first.")
    before = len(df)
    df = df.drop_duplicates(["participant_id", "sample_id"]).copy()
    qc["identical_repeated_sample_records_removed"] = before - len(df)
    totals = df[columns].sum(axis=1)
    qc["zero_abundance_samples_removed"] = int(totals.le(0).sum())
    df = df.loc[totals.gt(0)].copy()
    if df.empty:
        raise ValueError("No nonzero profiles remain on the fixed taxonomy panel.")
    df[columns] = df[columns].div(df[columns].sum(axis=1), axis=0)
    same_week_counts = df.groupby(["participant_id", "week_num"]).size()
    qc["same_week_groups_with_multiple_samples"] = int(same_week_counts.gt(1).sum())
    if same_week == "error" and qc["same_week_groups_with_multiple_samples"]:
        raise ValueError("Multiple samples in the same patient/week. Inspect these or explicitly choose --same-week aggregate.")
    rows = []
    mapping = []
    for (patient, week), group in df.groupby(["participant_id", "week_num"], sort=True):
        if group.diagnosis.dropna().nunique() > 1:
            raise ValueError(f"Conflicting diagnosis within patient/week: {patient}, {week}")
        unit = f"visit_{len(rows):06d}"
        samples = sorted(group.sample_id.unique().tolist())
        row = {"unit_id": unit, "participant_id": patient, "week_num": float(week),
               "sample_id": ";".join(samples), "diagnosis": str(group.diagnosis.iloc[0]),
               "source_sample_count": len(samples)}
        row.update(group[columns].mean(axis=0).to_dict())
        rows.append(row)
        mapping.extend({"unit_id": unit, "participant_id": patient, "week_num": float(week),
                        "source_sample_id": sample} for sample in samples)
    visits = pd.DataFrame(rows).reset_index(drop=True)
    qc.update({"distinct_week_visits": len(visits),
               "patients_after_profile_qc": int(visits.participant_id.nunique()),
               "fixed_panel_features": len(columns),
               "panel_definition": str(feature_list) if feature_list else level,
               "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()})
    return visits, columns, qc, pd.DataFrame(mapping)


def trajectory_records(visits, panel):
    """One record per distinct-week visit; targets are independent of CV/features."""
    profiles = visits[panel].to_numpy(dtype=float)
    records = []
    for patient, group in visits.groupby("participant_id", sort=False):
        indices = group.sort_values("week_num", kind="stable").index.to_numpy()
        weeks = visits.loc[indices, "week_num"].to_numpy(dtype=float)
        if np.any(np.diff(weeks) <= 0):
            raise ValueError(f"Non-strict timing after visit aggregation for patient {patient}.")
        steps = [float(braycurtis(profiles[a], profiles[b])) for a, b in zip(indices[:-1], indices[1:])]
        for position, idx in enumerate(indices):
            row = visits.loc[idx, ["unit_id", "participant_id", "sample_id", "week_num", "diagnosis"]].to_dict()
            row.update({"visit_index": int(idx), "n_history": position,
                        "future_microbiome_shift": steps[position] if position < len(steps) else np.nan,
                        "next_week": weeks[position + 1] if position + 1 < len(weeks) else np.nan,
                        "future_gap_weeks": weeks[position + 1] - weeks[position] if position + 1 < len(weeks) else np.nan,
                        "previous_gap_weeks": weeks[position] - weeks[position - 1] if position else np.nan,
                        "last_shift": steps[position - 1] if position else np.nan,
                        "historical_mean_shift": float(np.mean(steps[:position])) if position else np.nan,
                        "prior_history_volatility": float(np.mean(steps[:position - 1])) if position >= 2 else np.nan,
                        "personal_distance": float(braycurtis(profiles[idx], profiles[indices[:position]].mean(axis=0)))
                        if position else np.nan})
            records.append(row)
    return pd.DataFrame(records).sort_values("visit_index").reset_index(drop=True)


def model_dictionary(args, n_train):
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=args.trees, min_samples_leaf=2,
                                                 random_state=args.seed, n_jobs=args.jobs),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.03,
                                                        max_depth=2, min_samples_leaf=3, random_state=args.seed),
        "SVR": make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.05, kernel="rbf")),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=min(5, n_train), weights="distance")),
    }
    if args.include_mlp:
        from sklearn.neural_network import MLPRegressor
        models["MLP"] = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(32,), alpha=0.01, max_iter=2000,
            early_stopping=False, random_state=args.seed))
    if args.include_xgboost:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.03,
                                         subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
                                         random_state=args.seed, n_jobs=args.jobs)
    return models


def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    valid = np.isfinite(y) & np.isfinite(pred)
    if not valid.all() or len(y) == 0:
        raise ValueError("Invalid/empty targets or predictions; no silent row dropping.")
    rho = float(spearmanr(y, pred).statistic) if len(y) >= 3 and np.ptp(y) and np.ptp(pred) else np.nan
    r2 = float(r2_score(y, pred)) if len(y) >= 2 and np.ptp(y) else np.nan
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": r2, "spearman_rho": rho}


def cross_validate(visits, panel, records, args):
    eligible = records.loc[(records.n_history >= args.min_history)
                           & records.future_microbiome_shift.notna()].copy().reset_index(drop=True)
    patients = eligible.participant_id.nunique()
    if patients < args.folds:
        raise ValueError(f"Only {patients} eligible patients for {args.folds} folds. Inspect cohort counts; "
                         "reduce --folds explicitly if justified.")
    profiles = visits[panel].to_numpy(dtype=float)
    splitter = GroupKFold(n_splits=args.folds)
    predictions, fold_results, selected_rows, assignment_rows, feature_rows, warning_rows = [], [], [], [], [], []
    for fold, (train_pos, test_pos) in enumerate(splitter.split(eligible, groups=eligible.participant_id), 1):
        train, test = eligible.iloc[train_pos].copy(), eligible.iloc[test_pos].copy()
        train_patients, test_patients = set(train.participant_id), set(test.participant_id)
        if train_patients & test_patients:
            raise RuntimeError("Patient overlap between training and test fold.")
        train_visit_indices = visits.index[visits.participant_id.isin(train_patients)].to_numpy()
        population = profiles[train_visit_indices].mean(axis=0)
        training_variance = pd.Series(np.var(profiles[train_visit_indices], axis=0, ddof=1), index=panel)
        selected = training_variance.sort_values(ascending=False, kind="stable").head(args.features).index.tolist()
        selected_indices = [panel.index(c) for c in selected]
        for rank, column in enumerate(selected, 1):
            selected_rows.append({"fold": fold, "rank": rank, "feature": column,
                                  "training_variance": float(training_variance[column])})
        for frame in (train, test):
            frame["population_distance"] = [float(braycurtis(profiles[i], population)) for i in frame.visit_index]
        print(f"Fold {fold}/{args.folds}: {len(train_patients)} train patients, {len(test_patients)} test patients; "
              f"{len(train)} train / {len(test)} test matched visits; {len(selected)} predictors", flush=True)
        for role, frame in (("train", train), ("test", test)):
            for patient in sorted(frame.participant_id.unique()):
                assignment_rows.append({"fold": fold, "role": role, "participant_id": patient})
        for _, row in test.iterrows():
            feature_rows.append({**row.to_dict(), "fold": fold})

        def record_prediction(frame, reference, model_name, predicted):
            prediction_metrics = metrics(frame.future_microbiome_shift, predicted)
            for (_, row), value in zip(frame.iterrows(), predicted):
                predictions.append({"fold": fold, "participant_id": row.participant_id,
                                    "sample_id": row.sample_id, "unit_id": row.unit_id,
                                    "week_num": row.week_num, "n_history": row.n_history,
                                    "reference_type": reference, "model": model_name,
                                    "y_true": row.future_microbiome_shift, "y_pred": float(value)})
            fold_results.append({"fold": fold, "reference_type": reference, "model": model_name,
                                 "n_train": len(train), "n_test": len(test),
                                 "train_patients": len(train_patients), "test_patients": len(test_patients),
                                 **prediction_metrics})

        for reference, extras in REFERENCE_EXTRAS.items():
            X_train = profiles[train.visit_index.to_numpy()][:, selected_indices]
            X_test = profiles[test.visit_index.to_numpy()][:, selected_indices]
            if extras:
                X_train = np.column_stack((X_train, train[extras].to_numpy(dtype=float)))
                X_test = np.column_stack((X_test, test[extras].to_numpy(dtype=float)))
            for model_name, model in model_dictionary(args, len(train)).items():
                print(f"  {reference}: {model_name}", flush=True)
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model.fit(X_train, train.future_microbiome_shift.to_numpy())
                        predicted = model.predict(X_test)
                    for warning in caught:
                        warning_rows.append({"fold": fold, "reference_type": reference, "model": model_name,
                                             "message": str(warning.message)})
                    record_prediction(test, reference, model_name, predicted)
                except Exception as exc:
                    if model_name in PRIMARY_MODELS:
                        raise RuntimeError(f"Primary model failed: fold={fold}, reference={reference}, model={model_name}") from exc
                    warning_rows.append({"fold": fold, "reference_type": reference, "model": model_name,
                                         "message": f"Exploratory model failed: {exc}"})
        naive = {"naive_last_shift": test.last_shift.to_numpy(),
                 "naive_historical_mean": test.historical_mean_shift.to_numpy(),
                 "naive_training_mean": np.full(len(test), train.future_microbiome_shift.mean())}
        for reference, predicted in naive.items():
            record_prediction(test, reference, "Naive", predicted)
    oof = pd.DataFrame(predictions)
    key = ["model", "reference_type", "unit_id"]
    if oof.duplicated(key).any():
        raise RuntimeError("Duplicate out-of-fold prediction units.")
    expected = set(eligible.unit_id)
    for model in PRIMARY_MODELS:
        for reference in REFERENCE_EXTRAS:
            subset = oof[(oof.model == model) & (oof.reference_type == reference)]
            if set(subset.unit_id) != expected:
                raise RuntimeError(f"Incomplete primary OOF prediction set: {model}/{reference}")
    return (oof, pd.DataFrame(fold_results), pd.DataFrame(selected_rows), pd.DataFrame(assignment_rows),
            pd.DataFrame(feature_rows), pd.DataFrame(warning_rows), eligible)


def bh_adjust(values):
    values = np.asarray(values, float)
    result = np.full(len(values), np.nan)
    indices = np.flatnonzero(np.isfinite(values))
    if not len(indices):
        return result
    order = indices[np.argsort(values[indices], kind="stable")]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    result[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def difference_statistics(differences, args, seed):
    d = np.asarray(differences, float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Invalid patient-level differences.")
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(d[rng.integers(0, len(d), size=(args.bootstrap, len(d)))], axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    simulated = np.abs(np.mean(rng.choice([-1.0, 1.0], size=(args.permutations, len(d))) * d, axis=1))
    p = float((1 + np.sum(simulated >= abs(np.mean(d)) - 1e-14)) / (args.permutations + 1))
    if len(d) < 2:
        wp = np.nan
    elif np.allclose(d, 0, rtol=0, atol=1e-14):
        wp = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wp = float(wilcoxon(d, alternative="two-sided").pvalue)
    nonzero = d[np.abs(d) > 1e-14]
    ranks = rankdata(np.abs(nonzero))
    rbc = float(np.sum(ranks * np.sign(nonzero)) / ranks.sum()) if len(nonzero) else 0.0
    sd = np.std(d, ddof=1) if len(d) > 1 else np.nan
    return {"mean_difference": float(d.mean()), "median_difference": float(np.median(d)),
            "ci_lower": float(low), "ci_upper": float(high), "permutation_p": p, "wilcoxon_p": wp,
            "cohens_dz": float(d.mean() / sd) if np.isfinite(sd) and sd > 0 else np.nan,
            "rank_biserial": rbc, "left_win_rate": float(np.mean(d < 0)),
            "left_wins": int(np.sum(d < 0)), "right_wins": int(np.sum(d > 0)),
            "ties": int(np.sum(d == 0))}


def pair_visit_errors(oof, left_model, left_reference, right_model, right_reference):
    keys = ["fold", "participant_id", "unit_id", "sample_id", "week_num"]
    left = oof[(oof.model == left_model) & (oof.reference_type == left_reference)]
    right = oof[(oof.model == right_model) & (oof.reference_type == right_reference)]
    paired = left[keys + ["y_true", "y_pred"]].merge(
        right[keys + ["y_true", "y_pred"]], on=keys, how="inner",
        suffixes=("_left", "_right"), validate="one_to_one")
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("Compared representations do not contain identical OOF visits.")
    if not np.allclose(paired.y_true_left, paired.y_true_right, rtol=0, atol=1e-12):
        raise ValueError("Targets differ between compared representations.")
    rows = []
    for patient, group in paired.groupby("participant_id", sort=True):
        a = metrics(group.y_true_left, group.y_pred_left)
        b = metrics(group.y_true_right, group.y_pred_right)
        rows.append({"participant_id": patient, "n_observations": len(group),
                     "mae_left": a["mae"], "mae_right": b["mae"],
                     "rmse_left": a["rmse"], "rmse_right": b["rmse"]})
    return pd.DataFrame(rows), len(paired)


def paired_inference(oof, args):
    rows = []
    for model in PRIMARY_MODELS:
        contrasts = [("primary", "personal", "population", model)]
        contrasts += [("exploratory", a, b, model) for a, b in (
            ("hybrid", "population"), ("hybrid", "personal"), ("personal", "baseline"),
            ("personal", "last_sample"), ("personal", "history"))]
        contrasts += [("exploratory", "personal", ref, "Naive") for ref in NAIVE_REFERENCES]
        for family, left, right, right_model in contrasts:
            paired, n_visits = pair_visit_errors(oof, model, left, right_model, right)
            for metric in ("mae", "rmse"):
                d = paired[f"{metric}_left"] - paired[f"{metric}_right"]
                stats = difference_statistics(d, args, args.seed + len(rows))
                rows.append({"family": family, "model": model, "reference_a": left,
                             "reference_b": right, "right_model": right_model, "metric": metric,
                             "paired_patients": len(paired), "paired_observations": n_visits,
                             "mean_patient_error_left": float(paired[f"{metric}_left"].mean()),
                             "mean_patient_error_right": float(paired[f"{metric}_right"].mean()), **stats})
    results = pd.DataFrame(rows)
    for _, indices in results.groupby(["family", "metric"]).groups.items():
        results.loc[indices, "permutation_q"] = bh_adjust(results.loc[indices, "permutation_p"])
        results.loc[indices, "wilcoxon_q"] = bh_adjust(results.loc[indices, "wilcoxon_p"])
    return results


def summarize_predictions(oof):
    pooled, patients = [], []
    for (reference, model), group in oof.groupby(["reference_type", "model"], sort=True):
        pooled.append({"reference_type": reference, "model": model, "n_observations": len(group),
                       "n_patients": group.participant_id.nunique(), **metrics(group.y_true, group.y_pred)})
        for patient, subset in group.groupby("participant_id", sort=True):
            patients.append({"reference_type": reference, "model": model, "participant_id": patient,
                             "n_observations": len(subset), **metrics(subset.y_true, subset.y_pred)})
    patient = pd.DataFrame(patients)
    summary = patient.groupby(["reference_type", "model"], as_index=False).agg(
        patients=("participant_id", "nunique"), mean_patient_mae=("mae", "mean"),
        median_patient_mae=("mae", "median"), mean_patient_rmse=("rmse", "mean"),
        median_patient_rmse=("rmse", "median"))
    return pd.DataFrame(pooled), patient, summary


def partial_rank_correlation(data, x, y, controls):
    if len(data) <= len(controls) + 3:
        return np.nan
    xr, yr = rankdata(data[x]), rankdata(data[y])
    # Fold indicators account for the fold-specific population reference.
    fold_controls = pd.get_dummies(data["fold"].astype(str), drop_first=True).to_numpy(dtype=float)
    Z = np.column_stack([np.ones(len(data))] + [rankdata(data[c]) for c in controls] + [fold_controls])
    rx = xr - Z @ np.linalg.lstsq(Z, xr, rcond=None)[0]
    ry = yr - Z @ np.linalg.lstsq(Z, yr, rcond=None)[0]
    if np.linalg.norm(rx) <= 1e-10 or np.linalg.norm(ry) <= 1e-10:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def correlation_sensitivity(features, args):
    analyses = [
        ("pooled_descriptive", []),
        ("past_gap_and_history_sensitivity", ["previous_gap_weeks", "n_history"]),
        ("retrospective_future_gap_sensitivity", ["previous_gap_weeks", "future_gap_weeks", "n_history"]),
        ("retrospective_prior_volatility_sensitivity", ["previous_gap_weeks", "future_gap_weeks",
                                                        "n_history", "prior_history_volatility"]),
    ]
    rows = []
    for analysis, controls in analyses:
        print(f"  Correlation analysis: {analysis}; {args.bootstrap} patient-bootstrap replicates", flush=True)
        required = ["personal_distance", "population_distance", "future_microbiome_shift"] + controls
        data = features.dropna(subset=required).copy().reset_index(drop=True)
        groups = [g.index.to_numpy() for _, g in data.groupby("participant_id", sort=True)]
        if len(groups) < 3:
            for name in ("population", "personal", "personal_minus_population"):
                rows.append({"analysis": analysis, "reference": name, "n_observations": len(data),
                             "n_patients": len(groups), "estimate": np.nan, "ci_lower": np.nan,
                             "ci_upper": np.nan, "valid_bootstrap_replicates": 0,
                             "note": "Too few patient clusters for this sensitivity analysis."})
            continue

        def estimate(frame):
            values = []
            for name in ("population_distance", "personal_distance"):
                if controls:
                    value = partial_rank_correlation(frame, name, "future_microbiome_shift", controls)
                elif np.ptp(frame[name]) and np.ptp(frame.future_microbiome_shift):
                    value = float(spearmanr(frame[name], frame.future_microbiome_shift).statistic)
                else:
                    value = np.nan
                values.append(value)
            return np.array([values[0], values[1], values[1] - values[0]])

        point = estimate(data)
        rng = np.random.default_rng(args.seed + len(rows))
        samples = []
        for _ in range(args.bootstrap):
            chosen = rng.integers(0, len(groups), size=len(groups))
            sample = data.iloc[np.concatenate([groups[i] for i in chosen])].reset_index(drop=True)
            samples.append(estimate(sample))
        samples = np.asarray(samples)
        for column, name in enumerate(("population", "personal", "personal_minus_population")):
            valid = samples[:, column][np.isfinite(samples[:, column])]
            interval = np.quantile(valid, [0.025, 0.975]) if len(valid) >= args.bootstrap / 2 else [np.nan, np.nan]
            rows.append({"analysis": analysis, "reference": name, "n_observations": len(data),
                         "n_patients": len(groups), "estimate": float(point[column]),
                         "ci_lower": float(interval[0]), "ci_upper": float(interval[1]),
                         "valid_bootstrap_replicates": len(valid),
                         "note": "Patient-cluster percentile interval; conditional on fixed OOF references. "
                         + ("Rank-residual sensitivity, not prospective prediction or causal adjustment." if controls
                            else "Pooled correlation is descriptive; no independent-observation p-value.")})
    return pd.DataFrame(rows)


def legacy_primary_summary(stats):
    rows = []
    primary = stats[stats.family == "primary"]
    for model, group in primary.groupby("model", sort=True):
        row = {"model": model, "paired_patients": int(group.paired_patients.iloc[0]),
               "paired_observations": int(group.paired_observations.iloc[0])}
        for _, result in group.iterrows():
            metric = result.metric
            row.update({f"mean_{metric}_difference_personal_minus_population": result.mean_difference,
                        f"{metric}_ci_lower": result.ci_lower, f"{metric}_ci_upper": result.ci_upper,
                        f"{metric}_permutation_p": result.permutation_p,
                        f"{metric}_permutation_q": result.permutation_q,
                        f"personal_better_{metric}_patients": int(result.left_wins),
                        f"population_better_{metric}_patients": int(result.right_wins),
                        f"personal_{metric}_win_rate": result.left_win_rate})
        rows.append(row)
    return pd.DataFrame(rows)


def make_plots(pooled, primary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric in ("mae", "rmse"):
        subset = pooled[pooled.model.isin(PRIMARY_MODELS)]
        table = subset.pivot(index="model", columns="reference_type", values=metric)
        ax = table.plot.bar(figsize=(11, 5), width=0.85)
        ax.set_ylabel(f"Pooled OOF {metric.upper()}")
        ax.set_title("Matched visits and fixed trajectory target")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Representation", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.figure.tight_layout()
        ax.figure.savefig(output / f"matched_{metric}_comparison.png", dpi=160)
        plt.close(ax.figure)
        subset = primary[primary.metric == metric].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        x = subset.mean_difference.to_numpy()
        # Percentile intervals need not contain the point estimate; draw segments directly.
        ax.hlines(np.arange(len(subset)), subset.ci_lower, subset.ci_upper, color="#2a6091")
        ax.scatter(x, np.arange(len(subset)), color="#2a6091")
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(np.arange(len(subset)), subset.model)
        ax.set_xlabel(f"Mean patient {metric.upper()} difference: Personal minus Population")
        ax.set_title("Patient bootstrap 95% intervals; negative favors Personal")
        fig.tight_layout()
        fig.savefig(output / f"paired_{metric}_intervals.png", dpi=160)
        plt.close(fig)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main(argv=None):
    args = parse_args(argv)
    visits, panel, qc, mapping = load_visits(args.input, args.taxon_level, args.feature_list, args.same_week)
    records = trajectory_records(visits, panel)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    output = args.output / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    print(f"Fixed panel: {len(panel)} {args.taxon_level if args.feature_list is None else 'explicit-list'} features", flush=True)
    if qc["same_week_groups_with_multiple_samples"]:
        print(f"NOTE: averaged normalized profiles in {qc['same_week_groups_with_multiple_samples']} same-week groups.", flush=True)
    pd.DataFrame({"feature": panel}).to_csv(output / "fixed_target_feature_panel.csv", index=False)
    mapping.to_csv(output / "visit_sample_mapping.csv", index=False)
    records.to_csv(output / "all_trajectory_visits.csv", index=False)
    initial_config = {"arguments": vars(args), "qc": qc,
                      "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                   "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
                      "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "run_configuration.json").write_text(json.dumps(initial_config, indent=2, default=json_default), encoding="utf-8")
    oof, folds, selected, assignment, features, warning_rows, eligible = cross_validate(visits, panel, records, args)
    # Save predictions before the more expensive bootstrap stage.
    oof.to_csv(output / "strict_oof_predictions.csv", index=False)
    folds.to_csv(output / "strict_fold_results.csv", index=False)
    selected.to_csv(output / "selected_features_by_fold.csv", index=False)
    assignment.to_csv(output / "fold_patient_assignment.csv", index=False)
    features.to_csv(output / "matched_observation_features.csv", index=False)
    warning_rows.to_csv(output / "model_warnings.csv", index=False)
    eligible.to_csv(output / "eligible_target_visits.csv", index=False)
    pooled, patient, patient_summary = summarize_predictions(oof)
    pooled.to_csv(output / "strict_regression_results.csv", index=False)
    patient.to_csv(output / "strict_patient_results.csv", index=False)
    patient_summary.to_csv(output / "strict_patient_summary.csv", index=False)
    print("Calculating paired patient inference...", flush=True)
    stats = paired_inference(oof, args)
    stats.to_csv(output / "paired_statistics_all.csv", index=False)
    primary = stats[stats.family == "primary"].copy()
    legacy_primary_summary(stats).to_csv(output / "strict_paired_comparison.csv", index=False)
    stats[(stats.reference_a == "hybrid")].to_csv(output / "hybrid_paired_statistics.csv", index=False)
    print("Calculating correlations and retrospective time/history sensitivity...", flush=True)
    correlations = correlation_sensitivity(features, args)
    correlations.to_csv(output / "correlation_sensitivity.csv", index=False)
    cohort = [
        {"stage": "input_sample_records", "observations": qc["input_rows"], "patients": qc["input_patients"]},
        {"stage": "distinct_week_visits_after_qc", "observations": len(visits), "patients": visits.participant_id.nunique()},
        {"stage": "visits_with_next_visit", "observations": int(records.future_microbiome_shift.notna().sum()),
         "patients": records.loc[records.future_microbiome_shift.notna(), "participant_id"].nunique()},
        {"stage": "matched_primary_target_visits", "observations": len(eligible), "patients": eligible.participant_id.nunique()},
    ]
    pd.DataFrame(cohort).to_csv(output / "cohort_flow.csv", index=False)
    interval_summary = []
    for name in ("previous_gap_weeks", "future_gap_weeks", "n_history"):
        interval_summary.append({"variable": name, **features[name].describe().to_dict()})
    pd.DataFrame(interval_summary).to_csv(output / "sampling_interval_summary.csv", index=False)
    if not args.no_plots:
        make_plots(pooled, primary, output)
    summary_lines = [
        "REVISED STEP 11 COMPLETED", f"Output: {output}",
        f"Matched target visits: {len(eligible)}; patients: {eligible.participant_id.nunique()}.",
        f"Fixed taxonomy panel: {len(panel)} features. Requested predictors per fold: {args.features}.",
        "All primary representations have identical train/test eligible visits and targets.",
        "Primary models: RF, GB, SVR, KNN; fixed hyperparameters, no nested tuning.",
        "Negative paired error difference favors the left representation.",
        "FDR: primary Personal-Population across four models per metric; other contrasts exploratory.",
        "Patient-bootstrap intervals condition on fitted OOF predictions and do not refit models.",
        "Pooled correlation is descriptive. Future-gap adjustment is retrospective only.",
        "History baseline includes transitions observed up to the current visit.",
        "Prior-history volatility excludes the current visit and needs at least two earlier visits.",
        "Missing abundances replaced by zero; zero-total profiles removed; mapping/QC recorded.",
        "Same-week samples aggregated as mean normalized profiles unless --same-week error.",
        "These are revised results; do not mix with old Step 11 or automatically run old Steps 12-18.",
        "No claim of superiority follows from a negative point estimate alone.", "",
        "PRIMARY PAIRED RESULTS:",
        primary[["model", "metric", "paired_patients", "mean_difference", "ci_lower", "ci_upper", "permutation_q"]].to_string(index=False),
    ]
    (output / "RUN_SUMMARY.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    initial_config.update({"completed": True, "matched_observations": len(eligible),
                           "matched_patients": int(eligible.participant_id.nunique())})
    (output / "run_configuration.json").write_text(json.dumps(initial_config, indent=2, default=json_default), encoding="utf-8")
    print("\n" + "\n".join(summary_lines[:8]), flush=True)
    print(primary[["model", "metric", "mean_difference", "ci_lower", "ci_upper", "permutation_q"]].to_string(index=False), flush=True)
    return output


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        raise
