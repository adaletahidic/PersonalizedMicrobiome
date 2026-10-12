# Methods – Statistical Analysis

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

The strict evaluation included approximately 35 patients,
2210 out-of-fold evaluation rows, and approximately
465 paired observations with both Personal and Population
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
