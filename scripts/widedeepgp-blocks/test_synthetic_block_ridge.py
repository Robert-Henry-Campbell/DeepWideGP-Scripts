"""synthetic_block_ridge.py (CPU): the block outputs are exactly the first layer a run caches (training and tuning
people) and applies (evaluation cohorts), training people through their own fold's table copy; the logistic ridge on
them recovers a known signal, flags a penalty on the grid's edge, writes scores refit_deep.py can read and removes the
large files when asked; a finished features step is not repeated.
    python -m pytest scripts/widedeepgp-blocks/test_synthetic_block_ridge.py -q --basetemp=<a folder outside /tmp>"""
import json
import os

import numpy as np
import pytest
import torch

from test_synthetic_ridge import TRAITS, build, world  # noqa: F401  (its fixture and the small world's tables)
from conftest import small_built, world_files  # noqa: E402,F401  (synthgp's fixtures, which world uses)
import synthetic_block_ridge as SBR  # noqa: E402
import synthetic_ridge as SR  # noqa: E402

SMALL = ["--precision", "32"]


def features(world, tables, out, name="sr_rf"):
    SBR.main(["features", os.path.join(world["w"], name), "--traits", ",".join(TRAITS), "--tables", tables, "--out",
              str(out), "--partition", world["partition"], "--workers", "0", "--batch", "64", "--device", "cpu",
              "--extra", *SMALL])
    return str(out)


def one_trait_run(world, name, tables, trait):
    """The data module and model of a run of one trait, built as widedeepgp.train.run_training builds them."""
    import main_multilabel as mm
    from synthgp.hookup import SyntheticDataModule
    from widedeepgp import train as T
    w, ds = os.path.split(os.path.join(world["w"], name))
    cfg = mm.parse_args(SR.FINAL + ["--data_dir", os.path.dirname(w), "--label", os.path.basename(w), "--rd_mode", ds,
                                    "--labels", trait, "--partition", world["partition"], "--folds",
                                    os.path.join(tables, "folds.npz"), "--init_encoder",
                                    os.path.join(tables, f"init_ridge_d3_{trait}.pt"), "--num_workers", "0",
                                    "--eval_batch_size", "64"] + SMALL)
    dm = SyntheticDataModule(cfg)
    model = T.build_model(cfg, dm, T.schedule(cfg, len(T.train_labels(dm))))
    model.encoder.load_init(cfg.init_encoder, model.hp["partition_digest"], model.hp["snp_code"], freeze=True)
    return dm, model, T


@pytest.fixture(scope="module")
def rung(world, tmp_path_factory):
    base = tmp_path_factory.mktemp("rung")
    tables = build(world, "sr_rf", base / "t")
    return {"tables": tables, "features": features(world, tables, base / "f")}


def test_block_outputs_are_the_first_layer_a_run_caches_and_applies(world, rung):
    dm, model, T = one_trait_run(world, "sr_rf", rung["tables"], "gxsex")
    T.cache_first_layer(model, dm, "cpu")                       # what a run trains on: training and tuning people
    model.cached = False
    for split in SBR.SPLITS:
        got = np.load(os.path.join(rung["features"], f"{split}_gxsex.npy"))
        meta = np.load(os.path.join(rung["features"], f"{split}_meta.npz"))
        assert list(meta["labels"]) == TRAITS and list(meta["iid"]) == list(np.asarray(dm.iids(split)).astype(str))
        if split in dm.splits:
            want = dm.splits[split]["pooled"]
        else:                                                    # an evaluation cohort: the first layer the scorer applies
            with torch.no_grad():
                want = torch.cat([model.first_layer(dm.on_after_batch_transfer(b, 0)[0])[0]
                                  for b in dm.eval_dataloder(split)])
        assert got.dtype == np.float16 and got.shape == (len(meta["iid"]), want.shape[1] * want.shape[2] )
        assert np.array_equal(got, want.reshape(len(want), -1).numpy().astype(np.float16))
        assert meta["y"].shape == (len(got), len(TRAITS)) and meta["cov"].shape == (len(got), 2)
        assert os.stat(os.path.join(rung["features"], f"{split}_gxsex.npy")).st_mode & 0o077 == 0


def test_training_people_pass_through_their_own_folds_table_and_others_their_pseudo_fold(world, rung):
    from ridge_common import K_FOLDS, load_partition, pseudo_fold
    dm = SR.data_module(os.path.join(world["w"], "sr_rf"), TRAITS, workers=0, input_mode="blocks",
                        partition=world["partition"])
    part = load_partition(world["partition"], dm.store)
    state = torch.load(os.path.join(rung["tables"], "init_ridge_d3_additive.pt"), weights_only=False)["state"]
    for split in ("train", "val"):
        sp = dm.splits[split]
        x_all, _ = dm.decode_batch(dm._dataset(sp)[list(range(len(sp["y"])))])
        if split == "train":
            folds = np.load(os.path.join(rung["tables"], "folds.npz"))["fold_train"].astype(int)
        else:
            folds = pseudo_fold(np.asarray(sp["iid"]).astype(str)).astype(int)
        got = np.load(os.path.join(rung["features"], f"{split}_additive.npy")).astype(np.float64).reshape(len(folds), -1, 3)
        b = 0
        for i, c in enumerate(dm.store.chroms):
            z, t = x_all[i][..., 0].double().numpy(), state[f"tables.{i}"].double().numpy()
            for _, s, e in part["blocks"][c]:
                own = np.stack([z[k, s:e] @ t[folds[k], s:e] for k in range(len(folds))]) / (e - s) ** 0.5
                other = np.stack([z[k, s:e] @ t[(folds[k] + 1) % K_FOLDS, s:e] for k in range(len(folds))]) / (e - s) ** 0.5
                np.testing.assert_allclose(got[:, b], own, rtol=2e-3, atol=4e-3)    # float16 storage
                assert np.abs(got[:, b] - other).max() > 1e-2          # another fold's copy would differ
                b += 1
        assert b == got.shape[1]


def test_a_finished_features_step_is_not_repeated(world, rung, monkeypatch):
    monkeypatch.setattr(SBR, "build", lambda *a, **k: pytest.fail("the block outputs were computed again"))
    features(world, rung["tables"], rung["features"])


def test_the_fit_on_the_small_world_writes_scores_refit_deep_can_read(world, rung, tmp_path):
    rec = str(tmp_path / "rec.json")
    SBR.main(["fit", os.path.join(world["w"], "sr_rf"), "--trait", "gxsex", "--features", rung["features"],
              "--record", rec, "--lam_grid", "1", "100", "10000"])
    r = json.load(open(rec))
    assert r["model"] == SBR.MODEL and r["trait"] == "gxsex" and r["lambda"] in (1, 100, 10000) and len(r["path"]) == 3
    assert r["n_covariates"] == 2 and r["n_features"] == np.load(os.path.join(rung["features"], "val_gxsex.npy")).shape[1]
    for split in SR.EVAL_COHORTS:                                # refit_deep.load's checks: one trait, the cohort order
        path = os.path.join(world["w"], "sr_rf", "scores", SBR.MODEL, "sr_rf_gxsex", f"{split}.npz")
        z, meta = np.load(path), np.load(os.path.join(rung["features"], f"{split}_meta.npz"))
        assert set(z.files) == {"iid", "labels", "logits", "y"} and list(z["labels"]) == ["gxsex"]
        assert z["logits"].shape == (len(meta["iid"]), 1) and np.isfinite(z["logits"]).all()
        assert np.array_equal(z["iid"], meta["iid"]) and np.array_equal(z["y"][:, 0], meta["y"][:, TRAITS.index("gxsex")])
        assert os.stat(path).st_mode & 0o077 == 0


def simulated(tmp_path, n=(6000, 3000, 3000, 1000), f=120, seed=1):
    """A features directory with a known linear signal in 6 of f block outputs, plus sex and birth year."""
    g = np.random.default_rng(seed)
    beta = np.zeros(f)
    beta[:6] = [0.8, -0.6, 0.5, 0.4, -0.4, 0.3]
    d = tmp_path / "feat"
    d.mkdir()
    oracle = {}
    for split, m in zip(SBR.SPLITS, n):
        x = g.standard_normal((m, f))
        cov = np.column_stack([g.integers(0, 2, m), g.normal(1950, 8, m)]).astype(np.float32)
        eta = x @ beta + 0.3 * (cov[:, 0] - 0.5) - 0.02 * (cov[:, 1] - 1950) - 2.0
        y = (g.random(m) < 1 / (1 + np.exp(-eta))).astype(np.float32)
        np.save(d / f"{split}_t.npy", x.astype(np.float16))
        np.savez(d / f"{split}_meta.npz", iid=np.array([f"{split}-{k}" for k in range(m)]), labels=np.array(["t"]),
                 y=y[:, None], cov=cov)
        oracle[split] = (eta, y)
    return d, oracle


def test_the_fit_recovers_a_known_signal_and_removes_its_large_files(tmp_path):
    from ridge_common import auroc
    d, oracle = simulated(tmp_path)
    ds = tmp_path / "w" / "rung"
    ds.mkdir(parents=True)
    SBR.main(["fit", str(ds), "--trait", "t", "--features", str(d), "--record", str(tmp_path / "r.json"),
              "--delete_features"])
    r = json.load(open(tmp_path / "r.json"))
    assert [p["lambda"] for p in r["path"]] == sorted(SBR.GRID, reverse=True) and all(p["iterations"] > 0 for p in r["path"])
    assert r["auroc_val"] == max(p["auroc_val"] for p in r["path"]) and not r["lambda_at_grid_edge"]
    best = auroc(oracle["synval"][0], oracle["synval"][1])                # the true risk's AUROC on the same people
    assert best - 0.02 < r["auroc_synval_raw"] <= best + 0.01
    assert r["cases_train"] == int(oracle["train"][1].sum()) and r["n_features"] == 120 and r["n_covariates"] == 2
    z = np.load(ds / "scores" / SBR.MODEL / "rung_t" / "synval.npz")
    assert np.corrcoef(z["logits"][:, 0], oracle["synval"][0])[0, 1] > 0.9
    assert sorted(os.listdir(d)) == sorted(f"{s}_meta.npz" for s in SBR.SPLITS)   # block outputs gone, the rest kept


def test_a_choice_on_the_grids_edge_is_flagged(tmp_path):
    d, _ = simulated(tmp_path)
    ds = tmp_path / "w" / "rung"
    ds.mkdir(parents=True)
    SBR.main(["fit", str(ds), "--trait", "t", "--features", str(d), "--record", str(tmp_path / "r.json"),
              "--lam_grid", "1e6", "1e7", "1e8"])                    # every penalty too strong: the weakest wins
    r = json.load(open(tmp_path / "r.json"))
    assert r["lambda"] == 1e6 and r["lambda_at_grid_edge"]
