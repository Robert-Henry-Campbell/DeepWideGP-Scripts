# Does the polygenic score's effect differ by sex or age? Methods

## Question

The study's linear comparators are combined with the covariates in a logistic regression with no
interaction terms. Does letting a polygenic score's effect differ by sex and by age improve that
model? These are gene × covariate effects at the level of the whole score: the kind WideDeepGP's
networks can represent, since they meet sex and birth year only after the SNPs are summed. The
answer says whether such effects could give a deep model a gain over the linear comparators.

## Data

- **Participants:** the 20,000 tuning participants of the main analyses: unrelated White British
  UK Biobank participants, with withdrawals excluded. The training participants are in the score's
  GWAS, so their scores are in-sample. The test set is locked and was not read.
- **Diseases:** the study's 30 diseases. A case is ever diagnosed in hospital inpatient, death or
  cancer registry records. Tuning cases range from 730 (acute myocardial infarction) to 6,255
  (essential hypertension).
- **Score:** LDpred2-auto at the largest training size, fitted on the GWAS of 215,872
  participants.
- **Covariates:** year of birth, sex and the first ten genetic principal components.

## Design

For each disease, two logistic regressions are fitted on the tuning set.
- **Baseline:** the study's combination model (PGI methods 6.1). It has the standardised score and
  the 12 covariates, each entered linearly.
- **With interactions:** the baseline plus score × male and score × age.
  - Age is year of birth, reversed and in decades, so a positive value is older.
  - Recruitment spanned four years and follow-up ended at about the same date for everyone, so a
    decade earlier birth is about a decade older at both.
- **Age as two halves:** a second version replaces score × age with score × older half. The older
  half is the people born before the median year.

## Outcome measures and statistics

- **Score × sex:** the ratio of the score's odds ratio per SD in men to that in women.
- **Score × age:** the factor by which that odds ratio changes per decade older.
- **Score × older half:** the ratio of that odds ratio in the older half to that in the younger
  half.
- **Tests:** both terms are estimated in the same model, each with a Wald 95% CI and P value.
  - Together, they are tested by a likelihood-ratio test on 2 degrees of freedom.
  - Benjamini–Hochberg q values are computed across the 30 diseases.
- **Prediction:** each model's AUROC is cross-fitted. Each person is scored by a model fitted
  without their tenth of the tuning set (10 folds stratified by case status, seed 1).
  - The difference has a 95% percentile interval from 2,000 bootstrap resamples of participants,
    stratified by case status (as in PGI methods 8.2).
  - The in-sample difference is also given. It is fitted and scored on the same people, so it
    flatters the terms and serves as an upper guide.
- **Means over the 30 diseases:**
  - The AUROC difference has an interval from one set of 2,000 unstratified resamples shared by
    all diseases.
  - Each interaction is summarised as the geometric mean of its 30 ratios. Its variance comes from
    each participant's summed influence on the 30 estimates (a robust sandwich variance), because
    the diseases share participants.

## Checks

- The baseline's in-sample AUROC reproduces the PGI arm's recorded tuning AUROC for every disease,
  to within the recorded rounding (largest difference 5 × 10⁻⁷).
- Sex is coded 1 = male: across diseases, the share of cases coded 1 tracks the male share of
  cases in the phenotype table (r = 0.996).
- On simulated data, the method recovers known interactions and finds none where there are none.
- On simulated data, the sandwich standard error matches the model's own.

## Decisions

- **One score at one size** (Robert, 1 Dec 2026): LDpred2-auto at the largest training size. A
  quick check of whether score-level gene × covariate effects exist at a size that matters.
- **AUROC is cross-fitted.** Two extra terms raise in-sample AUROC by about as much as the gain in
  question.
- **Age is year of birth,** the study's covariate. Cases have no onset age, so age, birth cohort
  and time at risk cannot be separated.
- **The two-halves version was chosen after the per-decade result was seen** (Robert, 2 Dec 2026),
  so its P value is not a fresh test.
  - Like the per-decade version, it gives the older half no step in risk of its own; age keeps its
    linear term.
  - Adding the step moves the per-disease log ratios by at most 0.027 (median 0.006), and the
    across-disease P from 0.085 to 0.071.
