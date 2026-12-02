# Does the polygenic score's effect differ by sex or age? Results

## Answer

Letting the LDpred2-auto score's effect differ by sex and age does not improve prediction. Across the
30 diseases, cross-fitted AUROC changes by −0.00026 (95% CI −0.00049 to −0.00005). The score is a
little weaker in men, and perhaps at older ages, but the differences are too small to matter.

## Findings

20,000 tuning participants; largest training size (215,872).

- **Per disease.** No disease's two terms survive false-discovery control (smallest q 0.35).
  - Nominal P < 0.05 for score × sex in 5 of 30 diseases, and for score × age in 3. Chance alone
    gives about 1.5 each.
  - Per-disease 95% intervals reach about 5% to 20% either side of each ratio.
- **Score × sex, across diseases.** The score's odds ratio per SD is on average 3.5% smaller in men
  than in women: geometric mean ratio 0.965 (95% CI 0.941 to 0.990), P = 0.007. It is below 1 in
  21 of 30 diseases.
  - The pattern does not follow which sex a disease is commoner in. Osteoporosis (0.84) and
    hypothyroidism (0.91), mostly women's diseases, show it as much as inguinal hernia (0.82) and
    acute myocardial infarction (0.91).
- **Score × age, across diseases.** The odds ratio per SD changes by a factor of 0.984 per decade
  older (0.967 to 1.002), P = 0.08. It is below 1 in 22 of 30 diseases.
  - Splitting at the median birth year gives the same answer. The older half's odds ratio per SD is
    2.3% smaller than the younger half's: 0.977 (0.952 to 1.003), P = 0.085, below 1 in 20 of 30
    diseases.
  - Three diseases reach nominal P < 0.05 with the halves: diverticular disease (0.88), obesity
    (0.88) and spondylosis (1.17, the other way).
  - The split was chosen after the per-decade result was seen, so its P value is not a fresh test.
- **Prediction.**
  - Cross-fitted, the two terms raise AUROC in 8 of 30 diseases. No interval lies above 0, and 4
    lie below it.
  - Even in-sample, which flatters the terms, they add +0.0003 on average. The largest in-sample
    gain is +0.0011, for back pain.
- **A side note.** The cross-fitted baseline averages 0.6825, against the 0.6873 the PGI arm
  records in-sample on the same people.

**Table 1. The score's effect by sex and age, per disease (tuning set, n = 20,000).**
- *Score OR per SD:* from the baseline model.
- *Men ÷ women:* the score's odds ratio per SD in men divided by that in women.
- *Per decade older:* the factor by which that odds ratio changes per decade earlier birth.
- Both ratios come from one model, with Wald 95% CIs and P values.
- *q, both terms:* Benjamini–Hochberg q of the likelihood-ratio test of the two terms together.
- *AUROC, baseline:* cross-fitted (10 folds).
- *ΔAUROC:* cross-fitted AUROC with the two terms minus without, with a 95% interval from 2,000
  case-stratified bootstrap resamples.
- *Mean of 30:* geometric mean ratios with robust intervals that allow for shared participants; the
  ΔAUROC interval comes from 2,000 resamples shared by all diseases.

| Disease (ICD-10) | Cases | Score OR per SD (95% CI) | Men ÷ women (95% CI) | P | Per decade older (95% CI) | P | q, both terms | AUROC, baseline | ΔAUROC (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| Hypertension (I10) | 6,255 | 1.63 (1.57 to 1.68) | 0.92 (0.86 to 0.99) | 0.018 | 0.97 (0.93 to 1.02) | 0.27 | 0.35 | 0.732 | +0.0001 (-0.0003 to +0.0004) |
| Lipid disorders (E78) | 3,153 | 1.40 (1.34 to 1.46) | 0.96 (0.89 to 1.04) | 0.35 | 1.00 (0.94 to 1.06) | 0.91 | 0.77 | 0.710 | -0.0002 (-0.0005 to +0.0000) |
| Diverticular disease (K57) | 2,784 | 1.44 (1.38 to 1.50) | 0.95 (0.87 to 1.03) | 0.23 | 0.94 (0.88 to 0.99) | 0.025 | 0.35 | 0.659 | -0.0003 (-0.0010 to +0.0006) |
| Reflux disease (K21) | 2,387 | 1.23 (1.17 to 1.28) | 1.09 (1.00 to 1.18) | 0.062 | 1.00 (0.94 to 1.06) | 0.96 | 0.41 | 0.605 | +0.0003 (-0.0010 to +0.0015) |
| Gastritis and duodenitis (K29) | 2,238 | 1.19 (1.14 to 1.24) | 1.01 (0.92 to 1.10) | 0.86 | 0.98 (0.93 to 1.04) | 0.56 | 0.86 | 0.611 | -0.0007 (-0.0012 to -0.0003) |
| Diaphragmatic hernia (K44) | 2,271 | 1.30 (1.24 to 1.36) | 0.90 (0.82 to 0.98) | 0.02 | 1.02 (0.96 to 1.08) | 0.54 | 0.35 | 0.635 | -0.0003 (-0.0016 to +0.0009) |
| Chronic ischaemic heart disease (I25) | 2,126 | 1.40 (1.34 to 1.47) | 1.00 (0.91 to 1.11) | 0.93 | 0.97 (0.90 to 1.05) | 0.46 | 0.81 | 0.746 | -0.0002 (-0.0004 to +0.0001) |
| Other arthrosis (M19) | 1,966 | 1.21 (1.15 to 1.27) | 1.05 (0.95 to 1.16) | 0.31 | 1.00 (0.93 to 1.07) | 0.97 | 0.74 | 0.667 | -0.0005 (-0.0011 to +0.0001) |
| Haemorrhoids (I84+K64) | 1,962 | 1.17 (1.11 to 1.22) | 1.03 (0.94 to 1.13) | 0.52 | 0.99 (0.93 to 1.05) | 0.65 | 0.81 | 0.554 | -0.0013 (-0.0023 to -0.0002) |
| Atrial fibrillation (I48) | 1,670 | 1.63 (1.54 to 1.71) | 1.14 (1.02 to 1.27) | 0.02 | 0.97 (0.89 to 1.06) | 0.56 | 0.35 | 0.771 | +0.0003 (-0.0004 to +0.0011) |
| Knee arthrosis (M17) | 1,675 | 1.35 (1.28 to 1.42) | 0.90 (0.81 to 1.00) | 0.045 | 0.99 (0.92 to 1.06) | 0.73 | 0.41 | 0.650 | +0.0000 (-0.0012 to +0.0012) |
| Other skin cancer (C44) | 1,676 | 1.67 (1.59 to 1.76) | 0.99 (0.90 to 1.10) | 0.91 | 0.93 (0.87 to 1.01) | 0.069 | 0.41 | 0.709 | +0.0000 (-0.0006 to +0.0007) |
| Type 2 diabetes (E11) | 1,663 | 1.76 (1.67 to 1.85) | 0.91 (0.82 to 1.02) | 0.11 | 0.99 (0.91 to 1.06) | 0.71 | 0.51 | 0.721 | -0.0000 (-0.0006 to +0.0006) |
| Obesity (E66) | 1,478 | 1.48 (1.41 to 1.57) | 1.00 (0.89 to 1.11) | 0.95 | 0.93 (0.87 to 1.00) | 0.042 | 0.41 | 0.619 | -0.0001 (-0.0013 to +0.0012) |
| Back pain (dorsalgia) (M54) | 1,310 | 1.24 (1.18 to 1.32) | 0.95 (0.85 to 1.06) | 0.35 | 0.96 (0.89 to 1.03) | 0.26 | 0.62 | 0.597 | +0.0006 (-0.0010 to +0.0024) |
| Benign neoplasm of colon (D12) | 1,309 | 1.39 (1.31 to 1.47) | 1.12 (1.00 to 1.25) | 0.056 | 0.98 (0.90 to 1.05) | 0.53 | 0.41 | 0.644 | -0.0003 (-0.0018 to +0.0012) |
| Angina (I20) | 1,284 | 1.38 (1.31 to 1.47) | 0.95 (0.84 to 1.07) | 0.43 | 1.05 (0.96 to 1.15) | 0.28 | 0.63 | 0.717 | -0.0000 (-0.0009 to +0.0007) |
| Hypothyroidism (E03) | 1,211 | 1.93 (1.81 to 2.05) | 0.91 (0.79 to 1.05) | 0.2 | 0.91 (0.83 to 0.98) | 0.02 | 0.35 | 0.744 | +0.0008 (-0.0004 to +0.0020) |
| Inguinal hernia (K40) | 1,140 | 1.44 (1.35 to 1.54) | 0.82 (0.67 to 1.01) | 0.056 | 1.01 (0.93 to 1.10) | 0.85 | 0.41 | 0.796 | -0.0004 (-0.0010 to +0.0002) |
| Hip arthrosis (M16) | 1,106 | 1.37 (1.29 to 1.45) | 1.10 (0.97 to 1.25) | 0.13 | 0.95 (0.87 to 1.04) | 0.28 | 0.41 | 0.678 | -0.0007 (-0.0018 to +0.0006) |
| Gallstones (K80) | 1,118 | 1.45 (1.36 to 1.53) | 0.92 (0.82 to 1.04) | 0.2 | 0.99 (0.92 to 1.07) | 0.84 | 0.63 | 0.647 | +0.0001 (-0.0010 to +0.0012) |
| Acute kidney failure (N17) | 1,007 | 1.15 (1.08 to 1.22) | 0.93 (0.82 to 1.06) | 0.3 | 1.03 (0.93 to 1.13) | 0.62 | 0.71 | 0.698 | -0.0005 (-0.0015 to +0.0005) |
| Chronic kidney disease (N18) | 943 | 1.25 (1.16 to 1.33) | 0.93 (0.82 to 1.07) | 0.32 | 0.94 (0.84 to 1.06) | 0.31 | 0.62 | 0.729 | -0.0005 (-0.0015 to +0.0004) |
| COPD (J44) | 986 | 1.30 (1.22 to 1.39) | 0.99 (0.87 to 1.13) | 0.92 | 0.98 (0.88 to 1.08) | 0.62 | 0.88 | 0.699 | -0.0004 (-0.0009 to -0.0000) |
| Knee derangement (M23) | 872 | 1.15 (1.08 to 1.23) | 0.87 (0.76 to 1.00) | 0.044 | 1.04 (0.96 to 1.13) | 0.38 | 0.41 | 0.571 | -0.0001 (-0.0037 to +0.0037) |
| Spondylosis (M47) | 797 | 1.15 (1.07 to 1.23) | 0.92 (0.79 to 1.06) | 0.26 | 1.05 (0.94 to 1.16) | 0.4 | 0.63 | 0.643 | -0.0009 (-0.0026 to +0.0009) |
| Hypotension (I95) | 834 | 1.12 (1.04 to 1.20) | 1.07 (0.93 to 1.24) | 0.32 | 1.02 (0.92 to 1.14) | 0.67 | 0.71 | 0.687 | -0.0007 (-0.0017 to +0.0003) |
| Heart failure (I50) | 814 | 1.30 (1.21 to 1.40) | 0.94 (0.81 to 1.09) | 0.43 | 0.98 (0.88 to 1.11) | 0.79 | 0.81 | 0.726 | -0.0002 (-0.0009 to +0.0005) |
| Osteoporosis (M81) | 840 | 1.30 (1.21 to 1.40) | 0.84 (0.70 to 1.01) | 0.064 | 1.01 (0.90 to 1.14) | 0.83 | 0.41 | 0.766 | -0.0007 (-0.0018 to +0.0004) |
| Acute myocardial infarction (I21) | 730 | 1.39 (1.29 to 1.50) | 0.91 (0.76 to 1.08) | 0.28 | 0.98 (0.87 to 1.10) | 0.72 | 0.71 | 0.744 | -0.0009 (-0.0018 to -0.0000) |
| **Mean of 30** | | | 0.97 (0.94 to 0.99) | 0.0071 | 0.98 (0.97 to 1.00) | 0.081 | | 0.682 | -0.00026 (-0.00049 to -0.00005) |

Unrounded values are in the two tables beside this document, one for each way of coding age.

## What the results do not show

- **Different SNPs by sex or age.** Only the whole score's effect was allowed to vary. Interactions
  in which different SNPs matter in men and women, or at different ages, were not tested.
- **Small interactions.** With 20,000 people, interactions under about 10% cannot be reliably
  detected in a single disease.
- **Other scores and sizes.** Only one score, at one training size, was tested.
- **Age versus scale.** Cases have no onset age, so "older" mixes age at onset, birth cohort and
  time at risk.
  - On the log-odds scale, a score's odds ratio shrinks where a disease is commoner. Part of the
    age pattern may therefore be scale rather than biology.
  - The sex pattern cannot come from scale alone, since it does not follow which sex has more
    cases.
- **Why the score is weaker in men.** This analysis cannot say. Candidates include sex
  differences in heritability, effects that differ by sex in a GWAS with more women than men, and
  differences in diagnosis.
- **The test set** was not used.
