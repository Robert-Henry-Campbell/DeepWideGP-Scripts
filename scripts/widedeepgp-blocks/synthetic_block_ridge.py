#!/usr/bin/env python3
"""WideDeepGP-ridge's linear comparator on a synthetic rung (Robert, 7 Dec 2026): a logistic ridge on the network's own
block outputs, as the real ladder's "logistic ridge twin" (fit_block_linear.py), not a ridge over all SNPs.

features: one pass over a rung's people through each trait's fixed first layer, built as synthetic_ridge.run builds a
run (FINAL, the trait's table, the rung's folds): per split (train; val, the tuning people the penalty is chosen on; the
evaluation cohorts) the pooled block vectors [people, blocks x 3] in float16, and the covariates and labels.
fit: per trait, a logistic ridge on the block vectors with the covariates (standardised on the training people)
unpenalised, fitted on the training people along a log grid of penalties from the strongest (warm-started), the
penalty chosen by AUROC on val; the evaluation cohorts' logits saved in the deep runs' layout for refit_deep.py.

    python synthetic_block_ridge.py features <dataset_dir> --traits additive,gxsex --tables <dir> --out <dir>
    python synthetic_block_ridge.py fit <dataset_dir> --trait additive --features <dir> --record <json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic_ridge as SR  # noqa: E402
from fit_block_linear import logistic_ridge, predict  # noqa: E402
from ridge_common import auroc, chmod600, save_json  # noqa: E402

MODEL = "widedeepgp_ridge_block_ridge"           # its folder of score files, which refit_deep.py reads
SPLITS = ("train", "val") + SR.EVAL_COHORTS
GRID = [10.0 ** k for k in range(9)]             # 1 to 1e8: on the real ladder 1e2-1e6 sat at its strongest end


def build(a, traits):
    """The data module (labels: every trait) and one model per trait with its fixed table, as a run builds them."""
    import synthgp  # noqa: F401  (puts DeepWideGP on sys.path)
    import main_multilabel as mm
    from synthgp.hookup import SyntheticDataModule
    from widedeepgp import train as T
    world, name = os.path.split(os.path.normpath(a.dataset))

    def cfg(trait):
        return mm.parse_args(SR.FINAL + [
            "--data_dir", os.path.dirname(world), "--label", os.path.basename(world), "--rd_mode", name,
            "--labels", ",".join(traits), "--partition", a.partition, "--folds", os.path.join(a.tables, "folds.npz"),
            "--init_encoder", os.path.join(a.tables, f"init_ridge_d3_{trait}.pt"), "--num_workers", str(a.workers),
            "--eval_batch_size", str(a.batch)] + a.extra)
    dm = SyntheticDataModule(cfg(traits[0]))
    sched = T.schedule(cfg(traits[0]), len(T.train_labels(dm)))
    models = []
    for t in traits:
        c = cfg(t)
        m = T.build_model(c, dm, sched)
        m.encoder.load_init(c.init_encoder, m.hp["partition_digest"], m.hp["snp_code"], freeze=True)
        if not (m.blocks and m.input_mask == 0 and m.use_cov):
            raise SystemExit("the first layer must be the fixed, unmasked table of a model with covariates")
        models.append(m.to(a.device).eval())
    return dm, models, T


def _open(path, n, f):
    x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, f))
    chmod600(path)
    return x


@torch.no_grad()
def features(a):
    traits = a.traits.split(",")
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    key = {"dataset": os.path.abspath(a.dataset), "traits": traits, "tables": os.path.abspath(a.tables)}
    done = os.path.join(a.out, "features.json")
    if os.path.exists(done) and {k: json.load(open(done)).get(k) for k in key} == key:
        print(f"features already there: {done}", flush=True)
        return
    dm, models, T = build(a, traits)
    info = {**key, "splits": {}}
    for split in SPLITS:
        t0 = time.time()
        iid = np.asarray(dm.iids(split)).astype(str)
        loader = dm._loader(dm._dataset(dm.splits[split]), False) if split in dm.splits else dm.eval_dataloder(split)
        out, ys, covs, i = None, [], [], 0
        for b in loader:
            x_all, y = dm.on_after_batch_transfer(T.move_data_to_device(b, a.device), 0)[:2]
            for j, m in enumerate(models):
                pooled, rest = m.first_layer(x_all)
                p = pooled.float().reshape(len(pooled), -1).cpu().numpy()
                if out is None:
                    out = [_open(os.path.join(a.out, f"{split}_{t}.npy"), len(iid), p.shape[1]) for t in traits]
                out[j][i:i + len(p)] = p
            ys.append(y.float().cpu().numpy())
            covs.append(rest[0].float().cpu().numpy())
            i += len(p)
        if i != len(iid):
            raise RuntimeError(f"{split}: {i} people passed, the split lists {len(iid)}")
        for x in out:
            x.flush()
        path = os.path.join(a.out, f"{split}_meta.npz")
        np.savez(path, iid=iid, labels=np.array(traits), y=np.concatenate(ys), cov=np.concatenate(covs))
        chmod600(path)
        info["splits"][split] = {"n": i, "features": int(out[0].shape[1]), "seconds": round(time.time() - t0, 1)}
        print(f"{split}: {i:,} people, {out[0].shape[1]} block outputs a trait, {time.time() - t0:.0f} s", flush=True)
    save_json(done, info)


def _save_scores(path, **arrays):
    tmp = path + ".tmp.npz"                            # whole files only: refit_deep.py may be reading the folder
    np.savez(tmp, **arrays)
    chmod600(tmp)
    os.replace(tmp, path)


def fit(a):
    meta = {s: np.load(os.path.join(a.features, f"{s}_meta.npz")) for s in SPLITS}
    traits = [str(t) for t in meta["train"]["labels"]]
    j, n_free = traits.index(a.trait), meta["train"]["cov"].shape[1]
    cm, cs = meta["train"]["cov"].mean(0), meta["train"]["cov"].std(0)
    cs[cs == 0] = 1.0

    def design(split):                                 # [standardised covariates, block outputs] float32
        f = np.load(os.path.join(a.features, f"{split}_{a.trait}.npy"), mmap_mode="r")
        x = np.empty((len(f), n_free + f.shape[1]), dtype=np.float32)
        x[:, :n_free] = (meta[split]["cov"] - cm) / cs
        for i in range(0, len(f), 1 << 16):
            x[i:i + (1 << 16), n_free:] = f[i:i + (1 << 16)]
        return x

    t0 = time.time()
    y = {s: meta[s]["y"][:, j].astype(np.float64) for s in SPLITS}
    xtr, xva = design("train"), design("val")
    path, best, w = [], None, None
    for lam in sorted(a.lam_grid, reverse=True):     # the path from the strongest penalty, warm-started
        w, nit = logistic_ridge(xtr, y["train"], lam, n_free, a.max_iter, w)
        path.append({"lambda": lam, "auroc_val": auroc(predict(xva, w), y["val"]), "iterations": nit})
        print(f"{a.trait}: lambda {lam:g}, tuning AUROC {path[-1]['auroc_val']:.4f} ({nit} iterations)", flush=True)
        if best is None or path[-1]["auroc_val"] > best[0]["auroc_val"]:
            best = (path[-1], w.copy())
    chosen, w = best
    rec = {"model": MODEL, "dataset": os.path.abspath(a.dataset), "trait": a.trait, "lambda": chosen["lambda"],
           "lambda_at_grid_edge": chosen["lambda"] in (min(a.lam_grid), max(a.lam_grid)),
           "auroc_val": chosen["auroc_val"], "auroc_train": auroc(predict(xtr, w), y["train"]), "path": path,
           "n_train": len(xtr), "cases_train": int(y["train"].sum()), "n_val": len(xva), "cases_val": int(y["val"].sum()),
           "n_features": int(xtr.shape[1] - n_free), "n_covariates": int(n_free)}
    del xtr, xva
    name = os.path.basename(os.path.normpath(a.dataset))
    d = os.path.join(a.dataset, "scores", MODEL, f"{name}_{a.trait}")
    os.makedirs(d, mode=0o700, exist_ok=True)
    for split in SR.EVAL_COHORTS:
        z = predict(design(split), w)
        rec[f"auroc_{split}_raw"] = auroc(z, y[split])
        _save_scores(os.path.join(d, f"{split}.npz"), iid=meta[split]["iid"], labels=np.array([a.trait]),
                     logits=z[:, None].astype(np.float32), y=y[split][:, None].astype(np.float32))
    rec["seconds"] = round(time.time() - t0, 1)
    save_json(a.record, rec)
    print(f"{name} {a.trait}: lambda {chosen['lambda']:g}{' (grid edge)' if rec['lambda_at_grid_edge'] else ''}, "
          f"tuning AUROC {chosen['auroc_val']:.4f}, synval {rec['auroc_synval_raw']:.4f}, "
          f"realval {rec['auroc_realval_raw']:.4f}; {rec['seconds']:.0f} s", flush=True)
    if a.delete_features:                              # the large files go once the trait is scored
        for split in SPLITS:
            os.remove(os.path.join(a.features, f"{split}_{a.trait}.npy"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("dataset", help="a synthetic dataset directory, <world>/<name>")
    f.add_argument("--traits", required=True, help="comma-separated traits whose tables the rung built")
    f.add_argument("--tables", required=True, help="synthetic_ridge.py build's output directory")
    f.add_argument("--out", required=True, help="where the block outputs go, under data/ (owner-only)")
    f.add_argument("--partition", default=SR.PARTITION)
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--batch", type=int, default=1024, help="people per batch")
    f.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    f.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="more model arguments (tests)")
    g = sub.add_parser("fit")
    g.add_argument("dataset")
    g.add_argument("--trait", required=True)
    g.add_argument("--features", required=True, help="the features step's output directory")
    g.add_argument("--record", required=True, help="the fit's record (aggregates only)")
    g.add_argument("--lam_grid", type=float, nargs="+", default=GRID)
    g.add_argument("--max_iter", type=int, default=500)
    g.add_argument("--delete_features", action="store_true", help="remove the trait's block outputs once it is scored")
    a = ap.parse_args(argv)
    os.umask(0o077)
    (features if a.cmd == "features" else fit)(a)


if __name__ == "__main__":
    main()
