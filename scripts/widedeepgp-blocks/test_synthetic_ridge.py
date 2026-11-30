"""synthetic_ridge.py on synthgp's small world (CPU): the block ridge streamed chromosome by chromosome equals the ridge
fitted directly on the same people's standardised genotypes, fold by fold, for real and generated people; each trait's
table is 3 wide with unit-RMS tokens and the model's partition digest; a build resumes; and a run trains the final
model, re-scores to its record and scores the evaluation cohorts.
    python -m pytest scripts/widedeepgp-blocks/test_synthetic_ridge.py -q --basetemp=<a folder outside /tmp>
(/tmp holds another user's git repository, and per-person scores are refused inside a repository that could track them.)"""
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""         # before torch: the tests never touch a GPU
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = os.environ.get("SYNTHETIC_DATA", os.path.join(HERE, "..", "..", "..", "synthetic-data"))
sys.path[:0] = [os.path.join(SYN, "tests"), SYN, HERE]
from conftest import N_TRAIN, small_built, world_files  # noqa: E402,F401  (synthgp's fixtures; hides the GPU)
import synthetic_ridge as SR  # noqa: E402
from ridge_common import K_FOLDS, pseudo_fold  # noqa: E402

TRAITS = ["additive", "gxsex"]


@pytest.fixture(scope="module")
def world(small_built):
    """The small world's fixed cohort (400 real training participants, then 100 generated people) and the real
    participants alone, with a partition of 40-SNP blocks."""
    from genostore.store import GenoStore
    from synthgp import stream as S
    w = os.path.join(small_built, "w")
    for name, kw in (("sr_rf", {"n_train": N_TRAIN + 100}), ("sr_rt", {"stream": None})):
        if not os.path.exists(os.path.join(w, name)):
            S.make_dataset(w, name, n_val=120, extra=("realval", "synval"), **kw)
    with open(os.path.join(w, "world.json")) as f:
        gs = GenoStore(json.load(f)["store"])
    ids = np.concatenate([gs.variants(c)["id"] for c in gs.chroms])
    blocks, nxt = {}, 0
    for c in gs.chroms:
        b = np.arange(gs.n_variants(c)) // 40
        blocks[c], nxt = b + nxt, nxt + b.max() + 1
    part = os.path.join(small_built, "partition_sr.npz")
    np.savez(part, chroms=np.array(gs.chroms), n_variants=np.array([gs.n_variants(c) for c in gs.chroms]),
             variant_digest=np.array(hashlib.sha256("\n".join(ids).encode()).hexdigest()), n_blocks=np.int64(nxt),
             **{f"block_chr{c}": blocks[c].astype(np.int32) for c in gs.chroms})
    return {"w": w, "partition": part}


def build(world, name, out, **over):
    argv = ["build", os.path.join(world["w"], name), "--traits", ",".join(TRAITS), "--out", str(out),
            "--partition", world["partition"], "--workers", "0", "--batch", "64", "--device", "cpu"]
    for k, v in over.items():
        argv += [f"--{k}", str(v)]
    SR.main(argv)
    return str(out)


def direct_ridge(dm, part, traits):
    """The ridge fitted directly: every training person's standardised genotypes at once, per block and fold model."""
    from build_block_ridge import residual_coefficients
    tr = dm.splits["train"]
    ds = dm._dataset(tr)
    x_all, _ = dm.decode_batch(ds[list(range(len(tr["y"])))])
    y, cov = np.asarray(tr["y"], dtype=np.float64), np.asarray(tr["cov"], dtype=np.float64)
    folds = pseudo_fold(np.asarray(tr["iid"]).astype(str)).astype(int)
    B = residual_coefficients(y, cov, folds)
    A = np.column_stack([np.ones(len(y)), cov])
    M = sum(dm.store.n_variants(c) for c in dm.store.chroms)
    out = []
    for i, c in enumerate(dm.store.chroms):
        z = x_all[i][..., 0].double().numpy()
        Wc = np.zeros((K_FOLDS + 1, z.shape[1], 3 * len(traits)))
        for f in range(K_FOLDS + 1):
            keep = folds != f
            r = y[keep] - A[keep] @ B[f]
            for _, s, e in part["blocks"][c]:
                zb = z[keep, s:e]
                for p, h in enumerate(SR.PENALTIES):
                    w = np.linalg.solve(zb.T @ zb + (M / h) * np.eye(e - s), zb.T @ r)
                    Wc[f, s:e, p::3] = w
        out.append(Wc)
    return np.concatenate(out, axis=1), folds


@pytest.mark.parametrize("name", ["sr_rf", "sr_rt"])
def test_the_streamed_ridge_is_the_direct_ridge_for_real_and_generated_people(world, tmp_path, name):
    from ridge_common import load_partition
    out = build(world, name, tmp_path / "t", gram_gb=1e-5)                 # every block its own pass
    dm = SR.data_module(os.path.join(world["w"], name), TRAITS, workers=0)
    want, folds = direct_ridge(dm, load_partition(world["partition"], dm.store), TRAITS)
    for f in range(K_FOLDS):
        np.testing.assert_allclose(np.load(os.path.join(out, f"ridge_weights_fold{f}.npy")), want[f], rtol=2e-4, atol=1e-9)
    np.testing.assert_allclose(np.load(os.path.join(out, "ridge_weights_full.npy")), want[K_FOLDS], rtol=2e-4, atol=1e-9)
    z = np.load(os.path.join(out, "folds.npz"))
    assert int(z["k"]) == K_FOLDS and int(z["seed"]) == 1 and np.array_equal(z["fold_train"], folds)
    assert list(z["iid_train"]) == list(dm.splits["train"]["iid"])
    man = json.load(open(os.path.join(out, "ridge_manifest.json")))
    assert man["traits"] == TRAITS and man["n_train"] == len(folds) and sum(man["fold_counts"]) == len(folds)
    assert all(os.stat(os.path.join(out, p)).st_mode & 0o077 == 0 for p in os.listdir(out) if p != "partial")


def test_each_traits_table_is_three_wide_with_unit_tokens_and_the_models_digest(world, tmp_path):
    from ridge_common import load_partition
    out = build(world, "sr_rf", tmp_path / "t")
    name = os.path.join(world["w"], "sr_rf")
    dm = SR.data_module(name, TRAITS, workers=0, input_mode="blocks", partition=world["partition"])
    part, tr = load_partition(world["partition"], dm.store), dm.splits["train"]
    x_all, _ = dm.decode_batch(dm._dataset(tr)[list(range(len(tr["y"])))])
    folds = np.load(os.path.join(out, "folds.npz"))["fold_train"].astype(int)
    for trait in TRAITS:
        z = torch.load(os.path.join(out, f"init_ridge_d3_{trait}.pt"), weights_only=False)
        man, state = z["manifest"], z["state"]
        assert man["partition_digest"] == dm.partition["digest"] and man["embed_dim"] == 3 and man["n_folds"] == K_FOLDS
        assert [state[f"tables.{i}"].shape for i in range(len(dm.seq_len))] == [(K_FOLDS, n, 3) for n in dm.seq_len]
        s2 = cnt = 0.0                                                    # tokens over every training person (< 2,048)
        for i, c in enumerate(dm.store.chroms):
            x, t = x_all[i][..., 0].double(), state[f"tables.{i}"].double()
            for _, s, e in part["blocks"][c]:
                v = torch.stack([x[k, s:e] @ t[folds[k], s:e] for k in range(len(folds))]) / (e - s) ** 0.5
                s2, cnt = s2 + float((v ** 2).sum()), cnt + v.numel()
        assert np.sqrt(s2 / cnt) == pytest.approx(1.0, rel=1e-4)
        w_full = np.load(os.path.join(out, "ridge_weights_full.npy"))[:, 3 * TRAITS.index(trait):3 * TRAITS.index(trait) + 3]
        full = np.concatenate([state[f"tables.{i}"][0].numpy() for i in range(len(dm.seq_len))])
        w_f0 = np.load(os.path.join(out, "ridge_weights_fold0.npy"))[:, 3 * TRAITS.index(trait):3 * TRAITS.index(trait) + 3]
        _, _, vt = np.linalg.svd(w_full.astype(np.float64), full_matrices=False)
        np.testing.assert_allclose(full, w_f0 @ vt.T / man["source"]["token_rms_unscaled"], rtol=1e-4, atol=1e-6)


def test_a_build_resumes_from_its_finished_chromosomes(world, tmp_path, monkeypatch):
    out = build(world, "sr_rt", tmp_path / "t")
    first = np.load(os.path.join(out, "ridge_weights_fold2.npy"))
    os.remove(os.path.join(out, "ridge_weights_fold2.npy"))
    monkeypatch.setattr(SR, "accumulate", lambda *a, **k: pytest.fail("a finished chromosome was fitted again"))
    build(world, "sr_rt", tmp_path / "t")
    assert np.array_equal(np.load(os.path.join(out, "ridge_weights_fold2.npy")), first)
    def refit(*a, **k):
        raise RuntimeError("refit")
    monkeypatch.setattr(SR, "accumulate", refit)                         # other traits: the partial files do not match
    with pytest.raises(RuntimeError, match="refit"):
        SR.main(["build", os.path.join(world["w"], "sr_rt"), "--traits", "additive", "--out", out,
                 "--partition", world["partition"], "--workers", "0", "--batch", "64", "--device", "cpu"])


def test_a_run_trains_rescores_to_its_record_and_scores_the_evaluation_cohorts(world, tmp_path):
    out = build(world, "sr_rf", tmp_path / "t")
    small = ["--max_epoch_equiv", "2", "--val_per_epoch", "2", "--min_participants", "0", "--val_min_participants", "0",
             "--stop_patience", "0", "--stop_burnin", "0", "--precision", "32", "--eval_batch_size", "64",
             "--d_model", "8", "--n_heads", "2", "--head_hidden", "16", "--per_disease_head", "4"]
    argv = ["run", os.path.join(world["w"], "sr_rf"), "--trait", "gxsex", "--tables", out, "--run_dir", str(tmp_path),
            "--experiment", "e", "--partition", world["partition"], "--workers", "0", "--batch", "64", "--device", "cpu",
            "--extra", *small]
    SR.main(argv)
    run = os.path.join(str(tmp_path), "e", "sr_rf_gxsex")
    conf = json.load(open(os.path.join(run, "config.json")))
    assert conf["model"]["embed_dim"] == 3 and conf["model"]["label_names"] == ["gxsex"] and conf["n_train"] == N_TRAIN + 100
    assert conf["first_layer_cache_seconds"] is not None and conf["args"]["seed"] == 1
    assert os.path.exists(os.path.join(run, "checkpoints", "best.ckpt"))
    assert not os.path.exists(os.path.join(run, "checkpoints", "last.ckpt"))
    for cohort in SR.EVAL_COHORTS:
        res = json.load(open(os.path.join(run, f"synthetic_{cohort}.json")))
        assert {"auroc", "cross_entropy", "auroc_minus_floor", "auroc_minus_linear"} <= set(res)
        scores = os.path.join(world["w"], "sr_rf", "scores", "e", "sr_rf_gxsex", f"{cohort}_best.npz")
        assert os.stat(scores).st_mode & 0o077 == 0
    stamp = os.path.getmtime(os.path.join(run, "results.json"))
    SR.main(argv)                                                        # again: the record is reused, not retrained
    assert os.path.getmtime(os.path.join(run, "results.json")) == stamp
