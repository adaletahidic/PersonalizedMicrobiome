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
