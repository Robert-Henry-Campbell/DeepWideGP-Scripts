"""Tests of prs_interactions on simulated data: the bootstrap AUROC, the folds, leakage, and recovery of known
interactions (and of none)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import prs_interactions as P   # noqa: E402


def _simulate(n, by_sex, by_age, seed=1, half=False):
    """Score, covariates and labels with known log-OR changes per SD of score: by_sex in men, and by_age per decade
    older or, with half=True, in the older half (whose risk then also steps up, unlike the analysis model's)."""
    rng = np.random.default_rng(seed)
    cov = pd.DataFrame({"birth_year": rng.uniform(1937, 1971, n), "sex": rng.integers(0, 2, n).astype(float)})
    for i in range(1, 11):
        cov[f"pc{i}"] = rng.normal(size=n)
    s = rng.normal(size=n)
    born = cov["birth_year"].to_numpy()
    older = (born < np.median(born)).astype(float) if half else (born.mean() - born) / 10
    sex = cov["sex"].to_numpy()
    eta = -2.0 + 0.4 * s + 0.3 * sex + 0.2 * older + 0.1 * cov["pc1"].to_numpy() + by_sex * s * sex + by_age * s * older
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    return s, cov, y


def _counts(y, b=50):
    return P.resample_counts(P.bootstrap_indices(len(y), b, y=y, seed=1))


def test_boot_auroc_matches_auroc():
    rng = np.random.default_rng(2)
    score, y = rng.normal(size=3000), (rng.random(3000) < 0.2).astype(float)
    ones = np.ones((1, 3000), dtype=np.uint8)
    assert P.boot_auroc(score, y, ones)[0] == pytest.approx(P.auroc(score, y), abs=1e-12)
    idx = P.bootstrap_indices(3000, 5, seed=3)
    got = P.boot_auroc(score, y, P.resample_counts(idx))
    want = [P.auroc(score[r], y[r]) for r in idx]
    assert got == pytest.approx(want, abs=1e-12)


def test_boot_auroc_refuses_ties():
    score, y = np.array([0.1, 0.2, 0.2, 0.3]), np.array([0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="tied"):
        P.boot_auroc(score, y, np.ones((1, 4), dtype=np.uint8))


def test_folds_are_stratified_and_cover_everyone():
    y = (np.random.default_rng(4).random(1003) < 0.1).astype(float)
    folds = P.stratified_folds(y)
    assert set(folds) == set(range(P.FOLDS))
    cases = np.bincount(folds[y == 1], minlength=P.FOLDS)
    sizes = np.bincount(folds, minlength=P.FOLDS)
    assert cases.max() - cases.min() <= 1 and sizes.max() - sizes.min() <= 2


def test_cross_fitted_logits_ignore_their_own_labels():
    s, cov, y = _simulate(4000, 0.0, 0.0)
    x0, _ = P.designs(s, cov)
    folds = P.stratified_folds(y)
    before = P.cross_fitted(x0, y, folds)
    y2 = y.copy()
    held = folds == 0
    y2[held] = 1 - y2[held]                       # flip every label in fold 0: its own logits must not move
    after = P.cross_fitted(x0, y2, P.stratified_folds(y))
    assert np.allclose(before[held], after[held])
    assert np.isfinite(before).all()


def test_recovers_known_interactions():
    by_sex, by_age = 0.15, -0.10
    s, cov, y = _simulate(60_000, by_sex, by_age)
    row, *_ = P.analyse(s, cov, y, _counts(y))
    for name, truth in (("men_vs_women", by_sex), ("per_decade_older", by_age)):
        se = (np.log(row[f"{name}_hi"]) - np.log(row[f"{name}_lo"])) / (2 * P.Z95)
        assert abs(np.log(row[name]) - truth) < 4 * se, name
    assert row["p_joint"] < 1e-6
    assert row["d_auroc"] > 0 and row["d_auroc_lo"] < row["d_auroc"] < row["d_auroc_hi"]


def test_no_interaction_gives_no_signal():
    s, cov, y = _simulate(20_000, 0.0, 0.0, seed=5)
    row, *_ = P.analyse(s, cov, y, _counts(y))
    for name in ("men_vs_women", "per_decade_older"):
        assert row[f"{name}_lo"] < 1 < row[f"{name}_hi"] or row[f"{name}_p"] > 1e-4, name
    assert row["d_auroc"] < 0.002


def test_interaction_estimates_do_not_depend_on_score_scale():
    s, cov, y = _simulate(10_000, 0.1, 0.0, seed=6)
    _, x1 = P.designs(s, cov)
    _, x1b = P.designs(3 * s + 7, cov)
    assert np.allclose(P.logit(P.fit(x1, y), x1), P.logit(P.fit(x1b, y), x1b))


def test_influence_gives_the_model_standard_error():
    s, cov, y = _simulate(40_000, 0.1, -0.05, seed=7)
    _, x1 = P.designs(s, cov)
    r = P.fit(x1, y)
    for j in (x1.shape[1] - 1, x1.shape[1]):     # the two interaction coefficients (index 0 is the intercept)
        inf = P.influence(r, x1, y, j)
        assert abs(inf.sum()) < 1e-6                         # the score equations hold at the estimate
        assert np.sqrt((inf ** 2).sum()) == pytest.approx(r["se"][j], rel=0.05)


def test_analyse_returns_the_interaction_coefficients():
    s, cov, y = _simulate(20_000, 0.2, 0.0, seed=8)
    row, cv0, cv1, b, inf = P.analyse(s, cov, y, _counts(y))
    assert np.allclose(np.exp(b), [row["men_vs_women"], row["per_decade_older"]])
    assert inf.shape == (len(y), 2) and cv0.shape == cv1.shape == (len(y),)


def test_half_split_recovers_a_step_interaction():
    s, cov, y = _simulate(60_000, 0.0, -0.2, seed=9, half=True)
    row, *_ = P.analyse(s, cov, y, _counts(y), age="half")
    name = "older_vs_younger_half"
    se = (np.log(row[f"{name}_hi"]) - np.log(row[f"{name}_lo"])) / (2 * P.Z95)
    assert abs(np.log(row[name]) + 0.2) < 4 * se
    assert row[f"{name}_p"] < 1e-4


def test_half_split_is_at_the_median():
    s, cov, _ = _simulate(10_001, 0.0, 0.0)
    _, x1 = P.designs(s, cov, age="half")
    older = x1[:, -1] != 0
    assert older.sum() == 5000
    assert cov["birth_year"][older].max() < cov["birth_year"][~older].min()


def test_unknown_age_coding_is_refused():
    s, cov, _ = _simulate(100, 0.0, 0.0)
    with pytest.raises(ValueError, match="age must be"):
        P.designs(s, cov, age="tertiles")
