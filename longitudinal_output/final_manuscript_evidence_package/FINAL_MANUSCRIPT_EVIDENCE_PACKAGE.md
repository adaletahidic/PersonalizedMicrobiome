# Final Manuscript Evidence Package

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

- Patients: 35
- OOF rows: 2210
- Paired observations: 465
- Primary models: Random Forest, Gradient Boosting, SVR, KNN

The target is future microbiome trajectory shift/anomaly behavior and
should not be described as a clinical IBD flare prediction endpoint.

---

# 2. Methods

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


---

# 3. Results

# Results

## Strict patient-held-out evaluation

The strict patient-held-out evaluation included approximately
35 patients and
2210 out-of-fold evaluation rows.

The primary comparison was between a temporally causal Personal
microbiome reference and a Population reference.

Across the 4 primary models, the Personal reference produced
lower MAE in 3/4 models and lower RMSE in
3/4 models.

The model-specific paired effect directions were:

- **Random Forest:** MAE was lower by 0.0008; RMSE was lower by 0.0040.
- **Gradient Boosting:** MAE was higher by 0.0073; RMSE was higher by 0.0034.
- **SVR:** MAE was lower by 0.0065; RMSE was lower by 0.0104.
- **KNN:** MAE was lower by 0.0077; RMSE was lower by 0.0137.

## Descriptive model performance

Among the primary models, **KNN** showed the lowest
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


---

# 4. Discussion and Limitations

# Discussion and Limitations

## Main finding

The analysis provides a consistent but not statistically confirmed
signal in favor of using a patient-specific microbiome reference for
predicting future microbiome trajectory shift.

The Personal reference yielded lower MAE in several of the 4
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
35 patients.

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


---

# 5. Final Evidence Statement

# Final Evidence Statement

## Overall evidence class

**FAVORABLE_PERSONALIZATION_SIGNAL_BUT_NOT_CONFIRMED**

## Publication-ready statement

Across strict patient-held-out evaluation, the patient-specific
microbiome reference showed a favorable but not statistically confirmed
performance signal relative to the population reference.

Personalization yielded lower prediction error for 3 of
4 primary models for MAE and 3 of 4
models for RMSE; however, the primary patient-level inferential
analysis did not provide statistically supported evidence of
superiority.

The appropriate interpretation is therefore that patient-specific
microbiome references show a promising directional signal for prediction
of future microbiome trajectory shift, but superiority over a population
reference has not been established in the current cohort.

## What can be claimed

- The Personal reference showed a favorable directional signal.
- The Personal reference had lower MAE in 3/4
  primary models.
- The Personal reference had lower RMSE in 3/4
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
0/4.

The final conclusion should therefore remain conservative.


---

# 6. Claim Safety Guide

# Claim Safety Guide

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
