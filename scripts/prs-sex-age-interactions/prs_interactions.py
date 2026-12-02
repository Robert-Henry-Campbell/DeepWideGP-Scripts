"""Does the LDpred2-auto score's effect differ by sex or age? The PGI arm's tuning-set model (the score plus the 12
covariates entered linearly, PGI/methods.md 6.1) with PRS x sex and PRS x age added, at the top UK Biobank rung
(215,872 training participants), for the 30 diseases. Only the 20,000 tuning participants are read; the test table
stays locked. Writes one aggregate table, prs_interactions.csv (age in decades) or prs_interactions_half.csv
(age as the older and younger halves); per-person values stay in memory.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, false_discovery_control, norm

ROOT = "/mnt/sdg/robert/deepwidegp"
PGI_CODE = os.environ.get("PGI_CODE", os.path.join(ROOT, "data", "pgi", "code_aaa4de5"))   # frozen: the arm's protocol
if PGI_CODE not in sys.path:
    sys.path.insert(0, PGI_CODE)
from pgi.combine import Basis, fit_logistic          # noqa: E402
from pgi.evaluate import auroc, bootstrap_indices    # noqa: E402
from pgi.spec import RunSpec                         # noqa: E402

DATASET = os.path.join(ROOT, "data", "datasets", "ard30", "hm3plus")
FINGERPRINT = "12f2be99bd509b85885b9855761b7dd444fd40235e8103c33e5fc8c0ee48c074"   # the top rung's PGI run
SCORES = os.path.join(DATASET, "scores", "pgi", FINGERPRINT, "ldpred2_auto", "val.npz")
TUNE_METRICS = os.path.join(ROOT, "PGI", "results", "hm3plus", "tune_metrics.csv")
TITLES = os.path.join(ROOT, "DeepWideGP-Scripts", "scripts", "find-ukb-ard-phenos", "results",
                      "ukb_ard_selected_phenos_overview.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prs_interactions.csv")
FOLDS, B, SEED = 10, 2000, 1
Z95 = norm.ppf(0.975)


AGE_TERMS = {"decades": "per_decade_older", "half": "older_vs_younger_half"}   # how age enters score x age


def designs(s, cov, age="decades"):
    """The protocol's design (standardised score, then the 12 linear covariates), and the same with score x male
    and score x age added. Age is decades before the mean birth year (older is positive), or, with age="half",
    1 for the older half (born before the median year) and 0 for the younger."""
    if age not in AGE_TERMS:
        raise ValueError(f"age must be one of {list(AGE_TERMS)}")
    z = (s - s.mean()) / s.std()
    male = (cov["sex"].to_numpy() == 1).astype(float)
    born = cov["birth_year"].to_numpy()
    older = (born.mean() - born) / 10 if age == "decades" else (born < np.median(born)).astype(float)
    x0 = np.column_stack([z, Basis("linear").fit(cov).transform(cov)])
    return x0, np.column_stack([x0, z * male, z * older])


def fit(x, y):
    r = fit_logistic(x, y)
    if not r["converged"] or r["separation"]:
        raise RuntimeError("a logistic fit did not converge, or separated")
    return r


def logit(r, x):
    return r["coef"][0] + x @ r["coef"][1:]


def stratified_folds(y, k=FOLDS, seed=SEED):
    """Each person's fold: cases and non-cases are each dealt round the folds in a random order."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    for level in (0.0, 1.0):
        members = np.flatnonzero(y == level)
        folds[rng.permutation(members)] = np.arange(len(members)) % k
    return folds


def cross_fitted(x, y, folds):
    """Each person's logit from the model fitted without their fold."""
    out = np.empty(len(y))
    for k in np.unique(folds):
        held = folds == k
        out[held] = logit(fit(x[~held], y[~held]), x[held])
    return out


def resample_counts(idx):
    """Bootstrap rows of person indices [B, n] -> how often each person is drawn, uint8 [B, n]."""
    counts = np.stack([np.bincount(r, minlength=idx.shape[1]) for r in idx])
    if counts.max() > 255:
        raise ValueError("a person drawn more than 255 times")
    return counts.astype(np.uint8)


def boot_auroc(score, y, counts):
    """AUROC in each bootstrap resample, from the resample counts and a single sort. Exact when no scores tie."""
    order = np.argsort(score)
    if (np.diff(score[order]) == 0).any():
        raise ValueError("tied scores: the count-based AUROC would be inexact")
    case = y[order] == 1
    out = []
    for c in np.array_split(counts, max(1, len(counts) // 200)):
        w = c[:, order].astype(np.float64)
        ctrl = np.where(case, 0.0, w)
        below = np.cumsum(ctrl, axis=1)          # weighted non-cases ranked below each case
        out.append((np.where(case, w, 0.0) * below).sum(1) / (w[:, case].sum(1) * ctrl.sum(1)))
    return np.concatenate(out)


def _ratio(name, r, j):
    """exp of coefficient j with its Wald 95% CI and two-sided P."""
    b, se = r["coef"][j], r["se"][j]
    return {name: np.exp(b), f"{name}_lo": np.exp(b - Z95 * se), f"{name}_hi": np.exp(b + Z95 * se),
            f"{name}_p": 2 * norm.sf(abs(b / se))}


def influence(r, x, y, j):
    """Each person's influence on coefficient j: row j of the inverse information times their score contribution.
    The sum of squares is the robust (sandwich) variance; averaging over diseases gives the mean's influence."""
    a = np.column_stack([np.ones(len(y)), x])
    mu = expit(a @ r["coef"])
    return (a * (y - mu)[:, None]) @ np.linalg.inv((a * (mu * (1 - mu))[:, None]).T @ a)[:, j]


def analyse(s, cov, y, counts, age="decades"):
    """One disease. Estimates and the likelihood-ratio test come from fits on all tuning people; AUROCs from
    10-fold cross-fitted logits, with a paired bootstrap interval of their difference over ``counts``.
    Returns (row, cross-fitted logits without and with the two terms, the two interaction coefficients and
    each person's influence on them [n, 2])."""
    x0, x1 = designs(s, cov, age)
    r0, r1 = fit(x0, y), fit(x1, y)
    folds = stratified_folds(y)
    cv0, cv1 = cross_fitted(x0, y, folds), cross_fitted(x1, y, folds)
    d = boot_auroc(cv1, y, counts) - boot_auroc(cv0, y, counts)
    a0, a1 = auroc(cv0, y), auroc(cv1, y)
    j = [x0.shape[1] + 1, x0.shape[1] + 2]
    row = {"n": len(y), "n_cases": int(y.sum()), "auroc_in_sample": auroc(logit(r0, x0), y),
           **_ratio("prs_or_per_sd", r0, 1),
           **_ratio("men_vs_women", r1, j[0]),
           **_ratio(AGE_TERMS[age], r1, j[1]),
           "p_joint": chi2.sf(2 * (r1["loglik"] - r0["loglik"]), 2),
           "auroc_base": a0, "auroc_with_terms": a1, "d_auroc": a1 - a0,
           "d_auroc_lo": np.percentile(d, 2.5), "d_auroc_hi": np.percentile(d, 97.5),
           "d_auroc_in_sample": auroc(logit(r1, x1), y) - auroc(logit(r0, x0), y)}
    return row, cv0, cv1, r1["coef"][j], np.column_stack([influence(r1, x1, y, k) for k in j])


def main(age="decades"):
    spec = RunSpec.load(DATASET)
    val = spec.table("val")                        # the 20,000 tuning participants
    with np.load(SCORES, allow_pickle=False) as f:
        if (f["iid"].astype(str).tolist() != val["IID"].astype(str).tolist()
                or f["labels"].astype(str).tolist() != spec.labels or set(f["status"].tolist()) != {"ok"}):
            raise RuntimeError("the score file does not match the tuning table")
        pgi = np.asarray(f["pgi"], dtype=np.float64)
    cov = val[spec.covariates].reset_index(drop=True)
    Y = val[spec.labels].to_numpy(dtype=np.float64)
    if np.isnan(Y).any() or Y.sum(axis=0).min() < 10:
        raise RuntimeError("a label is missing, or a disease has fewer than 10 tuning cases")

    shared = resample_counts(bootstrap_indices(len(val), B, seed=SEED))    # one set for the mean over diseases
    rows, d_shared, coefs, infl = [], [], [], []
    for j, t in enumerate(spec.labels):
        y = Y[:, j]
        row, cv0, cv1, b, inf = analyse(pgi[:, j], cov, y,
                                        resample_counts(bootstrap_indices(len(y), B, y=y, seed=SEED)), age)
        rows.append({"disease": t, **row})
        d_shared.append(boot_auroc(cv1, y, shared) - boot_auroc(cv0, y, shared))
        coefs.append(b)
        infl.append(inf)
        print(f"{t} done", flush=True)
    table = pd.DataFrame(rows)
    table["q_joint"] = false_discovery_control(table["p_joint"])

    # Checks: the baseline reproduces the arm's recorded tuning AUROC; sex 1 is male (cases' male share against
    # the phenotype table's female share, across the 30 diseases).
    tm = pd.read_csv(TUNE_METRICS).query("method == 'ldpred2_auto'").set_index("trait")["auroc_combined"]
    gap = float(np.max(np.abs(table.set_index("disease")["auroc_in_sample"] - tm.loc[spec.labels])))
    titles = pd.read_csv(TITLES).set_index("phenotype")
    male_share = [(cov["sex"].to_numpy()[Y[:, j] == 1] == 1).mean() for j in range(len(spec.labels))]
    r_sex = np.corrcoef(male_share, 1 - titles.loc[spec.labels, "female_share__ukb_all"])[0, 1]
    print(f"baseline in-sample AUROC vs tune_metrics: largest difference {gap:.1e}")
    print(f"sex coding: correlation of cases' sex-1 share with the male share of cases {r_sex:.3f}")
    if gap > 1e-6 or r_sex < 0.9:
        raise RuntimeError("a check failed; nothing written")

    # The mean over diseases: AUROC difference over the shared resamples; each interaction as the geometric mean
    # of the 30 ratios, its variance from the summed influences (the diseases share participants).
    d = np.mean(d_shared, axis=0)
    mean = {"disease": "mean of 30", "auroc_base": table["auroc_base"].mean(),
            "auroc_with_terms": table["auroc_with_terms"].mean(), "d_auroc": table["d_auroc"].mean(),
            "d_auroc_lo": np.percentile(d, 2.5), "d_auroc_hi": np.percentile(d, 97.5),
            "d_auroc_in_sample": table["d_auroc_in_sample"].mean()}
    b, se = np.mean(coefs, axis=0), np.sqrt((np.mean(infl, axis=0) ** 2).sum(axis=0))
    for k, name in enumerate(("men_vs_women", AGE_TERMS[age])):
        mean.update(_ratio(name, {"coef": b, "se": se}, k))
    table.insert(1, "title", [titles.loc[t, "icd10_title"].split(" (")[0] for t in spec.labels])
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)
    table = table.drop(columns=["auroc_in_sample", "prs_or_per_sd_p"])
    out = OUT if age == "decades" else OUT.replace(".csv", f"_{age}.csv")
    table.to_csv(out, index=False, float_format="%.6g")
    print(f"wrote {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--age", choices=list(AGE_TERMS), default="decades", help="how age enters score x age")
    main(ap.parse_args().age)
