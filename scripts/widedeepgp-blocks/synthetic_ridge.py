#!/usr/bin/env python3
"""WideDeepGP-ridge on a synthetic rung (DeepWideGP methods.md 4.12 and 4.13; synthetic-data methods 2.8).

build: the fixed first layer. The closed-form block ridge of build_block_ridge.py (five folds and a full fit, labels
residualised on [1, covariates], penalties lambda = M / h2), fitted on the rung's own training people, real or generated,
read chromosome by chromosome through synthgp's data module and standardised as the model sees them. One fit serves
the rung's traits: they share the genotype products, and each trait's weights use its own labels only. Products in
32-bit, sums in 64-bit. Then one table per trait, 3 wide (its three penalties), made as make_warm_start.py makes the
32-wide one: each fold's weights in the basis of the full fit's right singular vectors, scaled so that the block
tokens have RMS 1 over 2,048 training people. Folds: the pseudo-fold hash of every training person's ID.

run: the final model's training on one trait (train_synthetic.py), then its best checkpoint re-scored on the tuning
people (it must give back its record) and scored on the evaluation cohorts with synthgp.evaluate.score_all.

    python synthetic_ridge.py build <dataset_dir> --traits additive,average_nonadditive --out <dir>
    python synthetic_ridge.py run <dataset_dir> --trait additive --tables <dir> --run_dir <runs> --experiment <name>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_block_ridge import residual_coefficients, solve_block  # noqa: E402
from make_warm_start import partition_digest  # noqa: E402
from ridge_common import K_FOLDS, SEED, chmod600, load_partition, pseudo_fold, save_json, save_npy, save_npz  # noqa: E402

PENALTIES = (0.05, 0.15, 0.45)          # h2 of lambda = M / h2, as on the real ladder
PARTITION = "/mnt/sdg/robert/deepwidegp/data/reference/partitions/prive431"
FINAL = ("--input_mode blocks --wide off --mixer transformer --snp_code dosage --embed_dim 3 --table_eps 2.5e-7 "
         "--d_model 32 --e_layers 2 --n_heads 4 --head_hidden 256 --n_fcn 2 --final_pool mean --per_disease_head 32 "
         "--label_norm entropy --snp_stats train --lr 7.44714490408307e-05 --l2 1.1268145953419502e-05 "
         "--dropout 0.18741561946967727 --input_mask 0 --batch_size 32 --accumulate 1 --eval_batch_size 256 "
         "--precision bf16 --max_epoch_equiv 20 --val_per_epoch 4 --val_min_participants 20000 --val_max_epoch_equiv 1 "
         "--min_participants 128000 --stop_patience 16 --stop_burnin 2000 --tune_min_validations 8 --lr_schedule cosine "
         "--warmup_steps 200 --snapshots_per_decade 0 --snapshots_max 1 --sampler shuffled --gamma 0 --seed 1 "
         "--tune_trials 0 --freeze_encoder --table_kappa 1e-3 --table_decay 0.0").split()
EVAL_COHORTS = ("synval", "realval")


def data_module(dataset_dir, traits, workers=8, batch=4096, **flags):
    """synthgp's data module for the dataset, its training labels being the traits."""
    import synthgp  # noqa: F401  (DeepWideGP on sys.path)
    from args_generator import args_initial
    from synthgp.hookup import SyntheticDataModule
    world, name = os.path.split(os.path.normpath(dataset_dir))
    argv = ["--label", os.path.basename(world), "--rd_mode", name, "--dm", "snps_covs", "--snp_embed", "cov",
            "--batch_size", "32", "--eval_batch_size", str(batch), "--num_workers", str(workers), "--snp_stats", "train",
            "--labels", ",".join(traits)] + sum(([f"--{k}", str(v)] for k, v in flags.items()), [])
    cfg = args_initial(argv)
    cfg.data_dir = os.path.dirname(world)
    return SyntheticDataModule(cfg)


class ChromBatches(torch.utils.data.Dataset):
    """Batch j of positions -> chromosome i of those people as the store encodes it: generated people assembled from
    their recipes, real participants read from the store."""

    def __init__(self, ds, i, chrom, m, batches):
        self.ds, self.i, self.chrom, self.m, self.batches, self.gs = ds, i, chrom, m, batches, None

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, j):
        from synthgp.hookup import SyntheticBatchDataset, _tensor
        bi = self.batches[j]
        if isinstance(self.ds, SyntheticBatchDataset):
            parts = self.ds.asm.region(self.chrom, *self.ds._segments(bi, self.i))
        else:
            from genostore.store import GenoStore
            self.gs = self.gs or GenoStore(self.ds.store_dir)           # one reader per worker process
            r = self.gs.read_raw(self.chrom, self.ds.rows[bi], 0, self.m)
            parts = (r.full, r.full_ovr, r.tail, r.tail_ovr)
        return j, [_tensor(a) for a in parts]


def chromosome(dm, ds, i, positions, batch, workers, dev):
    """(positions of the batch, standardised dosages float32 [B, m] on dev) for chromosome i, batch by batch."""
    from genostore import torch_decode as td
    c = dm.store.chroms[i]
    m, w = dm.store.n_variants(c), dm.store.w
    mean, inv = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (dm.snp_mean[i], dm.snp_inv_std[i]))
    batches = [positions[k:k + batch] for k in range(0, len(positions), batch)]
    loader = torch.utils.data.DataLoader(ChromBatches(ds, i, c, m, batches), batch_size=None, num_workers=workers)
    for j, parts in loader:
        full, full_ovr, tail, tail_ovr = (t.to(dev) for t in parts)
        q = td.decode_segment(full, full_ovr, tail, tail_ovr, w, m % w, 0, m)
        yield batches[j], td.to_model_input(q, mean, inv)[..., 0]


def accumulate(batches, group, folds, t):
    """Per block of the group and per fold: Z'Z (float64 [K, n_b, n_b]) and Z'[Y, 1, C] ([K, n_b, columns])."""
    dev = t.device
    G = [torch.zeros(K_FOLDS, e - s, e - s, dtype=torch.float64, device=dev) for _, s, e in group]
    T = [torch.zeros(K_FOLDS, e - s, t.shape[1], dtype=torch.float64, device=dev) for _, s, e in group]
    for bi, z in batches:
        bi_t = torch.as_tensor(bi, device=dev)
        fb = folds[bi_t]
        for f in range(K_FOLDS):
            sel = torch.nonzero(fb == f).squeeze(1)
            zf, tf = z[sel], t[bi_t[sel]]
            for g, (_, s, e) in enumerate(group):
                zb = zf[:, s:e]
                G[g][f].add_(zb.T @ zb)                      # 32-bit products, 64-bit sums
                T[g][f].add_(zb.T.double() @ tf)
    return G, T


def groups_of(blocks, gram_gb):
    """Runs of consecutive blocks whose per-fold float64 grams fit gram_gb."""
    out, cur, size = [], [], 0.0
    for b in blocks:
        need = 8 * K_FOLDS * (b[2] - b[1]) ** 2
        if cur and size + need > gram_gb * 1e9:
            out.append(cur)
            cur, size = [], 0.0
        cur.append(b)
        size += need
    return out + [cur] if cur else out


def build(a):
    torch.backends.cuda.matmul.allow_tf32 = False         # 32-bit products must stay 32-bit
    dev = torch.device(a.device)
    traits = a.traits.split(",")
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    dm = data_module(a.dataset, traits, a.workers, a.batch)
    tr = dm.splits["train"]
    y, cov = np.asarray(tr["y"], dtype=np.float64), np.asarray(tr["cov"], dtype=np.float64)
    if y.ndim < 2:
        y = y[:, None]
    if np.isnan(y).any() or np.isnan(cov).any():
        raise SystemExit("missing labels or covariates among the training people")
    iid, n = np.asarray(tr["iid"]).astype(str), len(y)
    folds = pseudo_fold(iid).astype(np.int64)
    save_npz(os.path.join(a.out, "folds.npz"), seed=np.array(SEED), k=np.array(K_FOLDS), iid_train=iid,
             fold_train=folds.astype(np.int8))
    part = load_partition(a.partition, dm.store)
    ds = dm._dataset(tr)
    M = sum(dm.store.n_variants(c) for c in dm.store.chroms)
    lams = [M / h for h in PENALTIES]
    t = torch.as_tensor(np.column_stack([y, np.ones(n), cov]), dtype=torch.float64, device=dev)
    B = torch.as_tensor(residual_coefficients(y, cov, folds), device=dev)
    folds_t = torch.as_tensor(folds, device=dev)
    key = {"traits": traits, "n_train": n, "penalties_h2": list(PENALTIES)}
    partial = os.path.join(a.out, "partial")
    os.makedirs(partial, mode=0o700, exist_ok=True)
    W, seconds = [], {}
    for i, c in enumerate(dm.store.chroms):
        path = os.path.join(partial, f"chr{c}.npy")
        if os.path.exists(path) and json.load(open(path + ".json")) == key:     # resumable, for the same fit only
            W.append(np.load(path))
            continue
        t1 = time.time()
        Wc = np.zeros((K_FOLDS + 1, dm.store.n_variants(c), len(PENALTIES) * len(traits)), dtype=np.float32)
        for group in groups_of(part["blocks"][c], a.gram_gb):
            v0, v1 = group[0][1], group[-1][2]
            batches = ((bi, z[:, v0:v1]) for bi, z in chromosome(dm, ds, i, np.arange(n), a.batch, a.workers, dev))
            G, T = accumulate(batches, [(b, s - v0, e - v0) for b, s, e in group], folds_t, t)
            for (_, s, e), g, tt in zip(group, G, T):
                Wc[:, s:e] = solve_block(g, tt, B, lams).cpu().numpy()
            del G, T
            torch.cuda.empty_cache() if dev.type == "cuda" else None
        save_npy(path, Wc)
        save_json(path + ".json", key)
        W.append(Wc)
        seconds[f"chr{c}"] = round(time.time() - t1, 1)
        print(f"chromosome {c}: {n:,} people in {seconds[f'chr{c}']:.0f} s", flush=True)
    W = np.concatenate(W, axis=1)                          # [K + 1, M, 3 traits], column 3 j + p
    for f in range(K_FOLDS):
        save_npy(os.path.join(a.out, f"ridge_weights_fold{f}.npy"), W[f])
    save_npy(os.path.join(a.out, "ridge_weights_full.npy"), W[K_FOLDS])
    digest = partition_digest(part["path"], list(dm.store.chroms))
    seq_len = [dm.store.n_variants(c) for c in dm.store.chroms]
    rms = token_rms(dm, ds, part, W, folds, len(traits), a, dev)
    for j, trait in enumerate(traits):
        cols = [len(PENALTIES) * j + p for p in range(len(PENALTIES))]
        _, sv, vt = np.linalg.svd(W[K_FOLDS][:, cols].astype(np.float64), full_matrices=False)
        tables = [(W[f][:, cols] @ vt.T / rms[j]).astype(np.float32) for f in range(K_FOLDS)]
        offsets = np.cumsum([0] + seq_len)
        state = {f"tables.{i}": torch.from_numpy(np.ascontiguousarray(np.stack([tb[offsets[i]:offsets[i + 1]] for tb in tables])))
                 for i in range(len(seq_len))}
        manifest = {"kind": "ridge", "partition_digest": digest, "snp_code": "dosage", "embed_dim": len(PENALTIES),
                    "n_folds": K_FOLDS, "n_blocks": part["n_blocks"], "seq_len": seq_len,
                    "fold_rule": "every person: pseudo-fold (sha256 of IID and seed modulo k)",
                    "source": {"dataset": os.path.abspath(a.dataset), "trait": trait, "n_train": n,
                               "penalties_h2": list(PENALTIES), "lambda": lams, "singular_values": sv.tolist(),
                               "token_rms_unscaled": rms[j], "token_rms": 1.0, "scale_rows": int(min(a.scale_rows, n)),
                               "basis": "right singular vectors of the full fit's three columns",
                               "date": time.strftime("%Y-%m-%d")}}
        out = os.path.join(a.out, f"init_ridge_d3_{trait}.pt")
        torch.save({"manifest": manifest, "state": state}, out)
        chmod600(out)
        print(f"{trait}: table {out}, token RMS {rms[j]:.3g} scaled to 1", flush=True)
    save_json(os.path.join(a.out, "ridge_manifest.json"), {**key, "lambda": lams, "M": M, "n_folds": K_FOLDS,
              "partition": {k: part[k] for k in ("path", "sha256", "n_blocks")}, "fold_counts":
              np.bincount(folds, minlength=K_FOLDS).tolist(), "seconds": seconds, "dataset": os.path.abspath(a.dataset)})


def token_rms(dm, ds, part, W, folds, n_traits, a, dev):
    """Per trait, the RMS over sampled training people, blocks and table columns of the block tokens its table forms
    (the people's own fold copies, the full fit's basis): standardised dosages times the rows, summed over each block
    and divided by sqrt(SNPs). The sample is make_warm_start.py's: seed 1, 2,048 people."""
    n = len(folds)
    pick = np.sort(np.random.default_rng(SEED).choice(n, size=min(a.scale_rows, n), replace=False))
    P = len(PENALTIES)
    bases = []
    for j in range(n_traits):
        _, _, vt = np.linalg.svd(W[K_FOLDS][:, P * j:P * j + P].astype(np.float64), full_matrices=False)
        bases.append(torch.as_tensor(vt.T, dtype=torch.float32, device=dev))
    s2, off = np.zeros(n_traits), 0
    for i, c in enumerate(dm.store.chroms):
        m = dm.store.n_variants(c)
        Wc = torch.as_tensor(W[:K_FOLDS, off:off + m], device=dev)          # [K, m, 3 traits]
        for bi, z in chromosome(dm, ds, i, pick, a.batch, a.workers, dev):
            fb = torch.as_tensor(folds[bi], device=dev)
            for f in range(K_FOLDS):
                zf = z[fb == f]
                for _, s, e in part["blocks"][c]:
                    v = zf[:, s:e] @ Wc[f, s:e] / (e - s) ** 0.5                 # [people, 3 traits]
                    for j in range(n_traits):
                        s2[j] += float(((v[:, P * j:P * j + P] @ bases[j]) ** 2).sum())
        off += m
    blocks_per_person = sum(len(part["blocks"][c]) for c in dm.store.chroms)
    return np.sqrt(s2 / (len(pick) * blocks_per_person * P)).tolist()


def run(a):
    """Train one trait, check the re-score against the record, score the evaluation cohorts; keep the best checkpoint."""
    import score_snapshots
    import train_synthetic
    from synthgp.evaluate import score_all
    from synthgp.hookup import SyntheticDataModule
    world, name = os.path.split(os.path.normpath(a.dataset))
    exp = f"{name}_{a.trait}"
    run_dir = os.path.join(a.run_dir, a.experiment, exp)
    argv = (FINAL + ["--data_dir", os.path.dirname(world), "--label", os.path.basename(world), "--rd_mode", name,
                     "--labels", a.trait, "--partition", a.partition, "--folds", os.path.join(a.tables, "folds.npz"),
                     "--init_encoder", os.path.join(a.tables, f"init_ridge_d3_{a.trait}.pt"),
                     "--num_workers", str(a.workers), "--run_dir", a.run_dir, "--experiment", a.experiment,
                     "--exp_name", exp] + a.extra)
    if not os.path.exists(os.path.join(run_dir, "results.json")):
        resume = ["--resume"] if os.path.exists(os.path.join(run_dir, "checkpoints", "last.ckpt")) else []
        train_synthetic.main(argv + resume)
    record = json.load(open(os.path.join(run_dir, "results.json")))["best_val_auroc_mean"]
    score_snapshots.build_data = SyntheticDataModule              # the scorer reads synthetic people too
    common = ["--run", run_dir, "--snapshots", "best", "--save_scores", "--batch_size", str(a.batch)]
    rows = score_snapshots.main(common + ["--split", "val"])
    got = [r["value"] for r in rows if r["snapshot"] == "best" and r["label"] == "MEAN" and r["metric"] == "auroc"][0]
    if abs(got - record) > 1e-4:
        raise SystemExit(f"{exp}: the re-score {got:.7f} does not give back the record {record:.7f}")
    with open(os.path.join(run_dir, "config.json")) as f:                 # where score_snapshots puts per-person scores
        scores = os.path.join(json.load(f)["dataset_dir"], "scores", a.experiment, exp)
    for cohort in a.cohorts:
        score_snapshots.main(common + ["--split", cohort])
        z = np.load(os.path.join(scores, f"{cohort}_best.npz"))["logit_population"].astype(np.float64)
        res = score_all(world, cohort, z, [a.trait])[a.trait]
        save_json(os.path.join(run_dir, f"synthetic_{cohort}.json"), res)
        print(f"{exp} on {cohort}: AUROC {res['auroc']['value']:.4f}, {res['auroc_minus_floor']['value']:+.4f} against "
              f"the floor", flush=True)
    last = os.path.join(run_dir, "checkpoints", "last.ckpt")
    if os.path.exists(last):
        os.remove(last)
    print(f"{exp}: done; record {record:.7f}, re-scored {got:.7f}; only the best checkpoint kept", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("build", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("dataset", help="a synthetic dataset directory, <world>/<name>")
        p.add_argument("--partition", default=PARTITION)
        p.add_argument("--workers", type=int, default=8, help="processes assembling people")
        p.add_argument("--batch", type=int, default=4096 if cmd == "build" else 256, help="people per batch read")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    b = sub.choices["build"]
    b.add_argument("--traits", required=True, help="comma-separated traits fitted together")
    b.add_argument("--out", required=True, help="the rung's tables, under data/ (owner-only)")
    b.add_argument("--gram_gb", type=float, default=20.0, help="device memory for one group's per-fold grams")
    b.add_argument("--scale_rows", type=int, default=2048)
    r = sub.choices["run"]
    r.add_argument("--trait", required=True)
    r.add_argument("--tables", required=True, help="the build's output directory")
    r.add_argument("--run_dir", required=True)
    r.add_argument("--experiment", default="widedeepgp_ridge_synthetic")
    r.add_argument("--cohorts", nargs="*", default=list(EVAL_COHORTS))
    r.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="more training arguments (tests)")
    a = ap.parse_args(argv)
    os.umask(0o077)
    (build if a.cmd == "build" else run)(a)


if __name__ == "__main__":
    main()
