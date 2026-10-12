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
