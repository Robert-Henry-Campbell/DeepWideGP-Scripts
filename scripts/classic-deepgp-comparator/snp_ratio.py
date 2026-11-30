"""Classic DeepGP in the SNPs-per-person study (methods.md, "SNPs-per-person study"; plan
~/.claude/plans/snp-ratio-study.md): the real ladder's runs on the 20 new cells, five rungs by four pruned SNP sets, one
model per disease: 600 runs. Only the SNPs differ from the ladder: the paper's rule is applied inside the set
(build_lists.build_cell: the rung's GWAS cut to the set, p <= 0.05, clumped at r2 0.7 within 500 kb). Everything else is
the ladder's: its code (DeepWideGP 50f0ae6, named by DEEPGP_REPO) and settings (ARGS), risk-allele dosages streamed from
the HapMap3+ store with base-pair positions, the rung's training statistics, the stopping rule and the 30-pass cap.
    python snp_ratio.py order                    the runs, cheapest cell first (people x SNPs): "<cell> <disease>"
    python snp_ratio.py build                    every run's SNP list, in that order (CPU)
    python snp_ratio.py gib <cell> <disease>     the GPU memory the run declares to the queue
    python snp_ratio.py run <cell> <disease>     trains on the visible GPU, then collects the run
    python snp_ratio.py check <cell> <disease>   the smoke checks of a collected run (re-scores on the GPU)
D (default data/snp_ratio/deepgp) holds the lists and runs, R (default runs/snp_ratio/deepgp) the aggregates:
<cell>/<disease>.json and <cell>/<disease>.records.csv. Per-person tuning predictions (owner-only) go in the ladder's
format to data/datasets/ard30/<cell>/scores/deepgp/<disease>/: preds_val.pkl and results.json."""
import argparse
import csv
import datetime
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_lists as bl  # noqa: E402
from synthetic_run import declared_gib  # noqa: E402

ROOT = "/mnt/sdg/robert/deepwidegp"
DS = f"{ROOT}/data/datasets/ard30"                     # the study's cell folders are <rung>_<set> here
SETS_DIR = f"{ROOT}/data/reference/snp_lists/snp_ratio"
D = os.environ.get("D", f"{ROOT}/data/snp_ratio/deepgp")
R = os.environ.get("R", f"{ROOT}/runs/snp_ratio/deepgp")
RUNGS = {"hm3plus_n13199": 13199, "hm3plus_n26287": 26287, "hm3plus_n53498": 53498, "hm3plus_n107743": 107743,
         "hm3plus": 215872}
SETS = ["s629k", "s315k", "s157k", "s79k"]
SMOKE = ("hm3plus_n13199_s79k", "I10")                # the cheapest cell's first disease
WEIGHTS = 458209                                      # the published network's trained weights, whatever its SNPs
TOL = 1e-6                                            # a re-score must give back the recorded tuning AUROC
MIN_GIB = 3                                           # the declared memory's floor (CUDA context, whole-row decoding)
POLL = 10                                             # seconds between GPU memory readings
ARGS = ["--dm", "snps_covs", "--exp_name", "final_model", "--snp_embed", "cov", "--final_pool", "atten",
        "--batch_size", "64", "--d_model", "32", "--e_layers", "1", "--dropout", "0.2", "--lr", "7e-4",
        "--n_heads", "4", "--n_fcn", "2", "--l2", "1e-4", "--patience", "10", "--cov_dim", "12",
        "--snp_stats", "train", "--balanced_batches", "--seed", "1", "--num_workers", "2"]   # the ladder's schedule.py


def set_ids(s):
    with open(f"{SETS_DIR}/{s}.txt") as f:
        return [line.strip() for line in f if line.strip()]


def set_size(s):
    with open(f"{SETS_DIR}/summary.json") as f:
        return json.load(f)["sets"][s]["snps"]


def runs():
    """(cell, disease) of every run: the cells cheapest first by people x SNPs, then the diseases in the ladder's order."""
    size = {s: set_size(s) for s in SETS}
    cells = sorted(((r, s) for r in RUNGS for s in SETS), key=lambda c: RUNGS[c[0]] * size[c[1]])
    with open(f"{DS}/hm3plus/store.json") as f:
        diseases = json.load(f)["labels"]
    return [(f"{r}_{s}", d) for r, s in cells for d in diseases]


def split(cell):
    rung, s = cell.rsplit("_", 1)
    if rung not in RUNGS or s not in SETS:
        raise ValueError(f"{cell} is not a cell of the study")
    return rung, s


def lst(cell, disease):
    return f"{D}/datasets/{disease}/{cell}"


def work(cell, disease):
    return f"{D}/work/{cell}/{disease}"


def results_dir(cell, disease):
    return f"{work(cell, disease)}/DeepGP/results/DeepGP_snps_covs/{disease}/final_model"


def logs_dir(cell, disease):
    return f"{work(cell, disease)}/DeepGP/logs/DeepGP_snps_covs/{disease}/final_model"


def record(cell, disease):
    return f"{R}/{cell}/{disease}.json"


def scores(cell, disease):
    return f"{DS}/{cell}/scores/deepgp/{disease}"


def build(threads=8):
    sys.path.insert(0, bl.bd.REPO)
    from genostore.store import GenoStore
    gs = GenoStore(bl.bd.MAIN)
    variants = {c: gs.variants(c) for c in map(str, gs.chroms)}
    ids = {s: set(set_ids(s)) for s in SETS}
    for cell, disease in runs():
        rung, s = split(cell)
        log = bl.build_cell(f"{D}/datasets", disease, rung, bl.bd.MAIN, variants, threads, snp_set=(s, ids[s]))
        if log:
            print(json.dumps({"cell": cell, "disease": disease, **{k: log[k] for k in (
                "snps_tested", "snps_p_at_most_threshold", "lead_snps", "seconds")}}), flush=True)


def gib(cell, disease):
    with open(f"{lst(cell, disease)}/build_log.json") as f:
        return max(declared_gib(json.load(f)["per_chrom"]), MIN_GIB)


def gpu_mib(pid):
    """The GPU memory nvidia-smi shows for a process, in MiB (0 when it holds none)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return max([int(m) for p, m in (line.split(", ") for line in out.splitlines() if line.strip()) if int(p) == pid] or [0])


def train(cell, disease, patience=None):
    """Trains a run from nothing on the visible GPU, as the ladder did (a run cut short starts again); returns its peak
    GPU memory as nvidia-smi showed it (MiB) and its wall time (s). patience: the GPU test's shorter runs only."""
    for sp in ("train", "val", "test"):                   # the cell's people, in the cell's order
        if os.path.realpath(f"{lst(cell, disease)}/samples_{sp}.tsv") != os.path.realpath(f"{DS}/{cell}/samples_{sp}.tsv"):
            raise RuntimeError(f"{cell}/{disease}: the list's samples_{sp}.tsv is not the cell's")
    w = work(cell, disease)
    if os.path.exists(w):
        shutil.rmtree(w)
    os.makedirs(w, mode=0o700)
    args = list(ARGS)
    if patience is not None:
        args[args.index("--patience") + 1] = str(patience)
    cmd = [sys.executable, f"{bl.bd.REPO}/main_genome.py", "--label", disease, "--labels", disease, "--rd_mode", cell,
           "--data_dir", f"{D}/datasets", *args]
    t0, peak = time.time(), 0
    p = subprocess.Popen(cmd, cwd=w, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    while p.poll() is None:
        peak = max(peak, gpu_mib(p.pid))
        time.sleep(POLL)
    if p.returncode:
        raise RuntimeError(f"{cell}/{disease}: main_genome.py exited {p.returncode}")
    return peak, time.time() - t0


def trained_weights(ckpt):
    """The weights the optimiser trained (Adam keeps a state for each one), from a checkpoint. The fixed positional
    codes, which grow with the SNPs, are buffers and not counted."""
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    return int(sum(v["exp_avg"].numel() for v in ck["optimizer_states"][0]["state"].values()))


def checks(logs, batch=64):
    """The tuning record at every check (CLAUDE.md section 9), from main_genome.py's TensorBoard events as the ladder's
    records.py reads them: step, people seen (draws: step x 64), time, tuning loss and AUROC (whole tuning set)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ev = EventAccumulator(logs, size_guidance={"scalars": 0})
    ev.Reload()
    auc = {e.step: (e.wall_time, e.value) for e in ev.Scalars("val_auroc")}
    loss = {e.step: e.value for e in ev.Scalars("val_loss")}
    t0 = min(t for t, _ in auc.values())
    return [{"check": i + 1, "step": s + 1, "people_seen": (s + 1) * batch,          # TensorBoard counts steps from 0
             "time_utc": datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "seconds_since_first_check": round(t - t0, 1), "tuning_loss": loss.get(s), "tuning_auroc": a}
            for i, (s, (t, a)) in enumerate(sorted(auc.items()))]


def collect(cell, disease, peak_mib, wall_s):
    """Checks a finished run, then writes its per-person tuning predictions, its per-check tuning record and its
    aggregates; the aggregates, written last, mark the run done."""
    from sklearn.metrics import roc_auc_score
    rung, s = split(cell)
    res = results_dir(cell, disease)
    with open(f"{res}/results.json") as f:
        r = json.load(f)
    with open(f"{res}/preds_val.pkl", "rb") as f:
        y, p = pickle.load(f)
    auc = roc_auc_score(np.ravel(y), np.ravel(p))
    with open(f"{lst(cell, disease)}/build_log.json") as f:
        b = json.load(f)
    ckpts = glob.glob(f"{logs_dir(cell, disease)}/checkpoints/*.ckpt")
    weights = trained_weights(ckpts[0]) if len(ckpts) == 1 else None
    stats = os.listdir(f"{D}/datasets/stats/{rung}")
    problems = [what for what, ok in [
        (f"the saved predictions give AUROC {auc}, the run recorded {r['val_auroc']}", abs(auc - r["val_auroc"]) < 1e-12),
        (f"the best checkpoint gives {r['val_auroc']}, its check logged {r['best_val_auroc_logged']}",
         abs(r["val_auroc"] - r["best_val_auroc_logged"]) <= TOL),
        (f"{len(ckpts)} checkpoints kept, not the best alone",
         len(ckpts) == 1 and os.path.basename(ckpts[0]) == os.path.basename(r["best_checkpoint"])),
        (f"{weights} trained weights, not {WEIGHTS}", weights == WEIGHTS),
        (f"the network read {r['snps']} SNPs, the list holds {b['lead_snps']}",
         r["snps"] == b["lead_snps"] == sum(b["per_chrom"].values()) and b["snp_set"] == s),
        (f"the training statistics are not the ladder's alone: {sorted(stats)}",
         len(stats) == 1 and os.path.islink(f"{D}/datasets/stats/{rung}/{stats[0]}")),
    ] if not ok]
    if problems:
        raise RuntimeError(f"{cell}/{disease}: " + "; ".join(problems))
    rows = checks(logs_dir(cell, disease))
    sc = scores(cell, disease)
    os.makedirs(sc, mode=0o700, exist_ok=True)
    for f in ("preds_val.pkl", "results.json"):
        shutil.copyfile(f"{res}/{f}", f"{sc}/{f}")
        os.chmod(f"{sc}/{f}", 0o600)
    os.makedirs(f"{R}/{cell}", exist_ok=True)
    with open(f"{R}/{cell}/{disease}.records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = {k: v for k, v in r.items() if k != "best_checkpoint"}
    out.update(cell=cell, snp_set=s, snps_entered=set_size(s), snps_used=r["snps"],
               selection={k: b[k] for k in ("snps_tested", "snps_p_at_most_threshold", "lead_snps", "snps_turned_to_ref",
                                            "selection")},
               trained_weights=weights, fixed_fitted_numbers=3 * r["snps"], checks=len(rows),
               gpu_peak_mib=peak_mib, declared_gib=gib(cell, disease), wall_s=round(wall_s, 1))
    with open(record(cell, disease) + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(record(cell, disease) + ".tmp", record(cell, disease))
    return out


def rescore(ckpt):
    """(model, AUROC) of a checkpoint on the tuning set, from this process: the data module rebuilt from the
    checkpoint's own settings, the predictions made as main_genome.py makes them."""
    sys.path.insert(0, bl.bd.REPO)
    import torch
    load = torch.load                                     # Lightning checkpoints hold settings: as main_genome.py
    torch.load = lambda *a, **k: load(*a, **{**k, "weights_only": False})
    try:
        import pytorch_lightning as pl
        from sklearn.metrics import roc_auc_score
        from genostore.datamodule import SNPStoreDataModule
        from models import DeepGP
        model = DeepGP.SNPCOV_Model_mamba.load_from_checkpoint(ckpt, map_location="cpu")
        data = SNPStoreDataModule(model.hparams.configs)
        data.setup("fit")
        data.predict_dataloader = data.val_dataloader      # the tuning set, never the locked test set
        out = pl.Trainer(accelerator="gpu", devices=1, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False).predict(model, datamodule=data)
    finally:
        torch.load = load
    y, p = (np.concatenate([o[k].numpy() for o in out]) for k in (2, 0))
    return model, float(roc_auc_score(np.ravel(y), np.ravel(p)))


def check(cell, disease):
    """The smoke checks (runs/snp_ratio/BUILD_NOTES.md) of a collected run: the network read only SNPs of the set; the
    counts and weights were recorded; this process, re-scoring the best checkpoint, gives back the recorded tuning
    AUROC; the run stayed within the memory it declared. Prints a summary; True if all pass."""
    rung, s = split(cell)
    with open(record(cell, disease)) as f:
        rec = json.load(f)
    sys.path.insert(0, bl.bd.REPO)
    from genostore.store import GenoStore
    gs = GenoStore(bl.bd.MAIN)
    chroms = [str(c) for c in gs.chroms]
    z = np.load(f"{lst(cell, disease)}/snps.npz")
    ids = np.concatenate([np.asarray(gs.variants(c)["id"]).astype(str)[z[f"idx_{c}"]] for c in chroms])
    in_set = int(np.isin(ids, set_ids(s)).sum())
    ckpt, = glob.glob(f"{logs_dir(cell, disease)}/checkpoints/*.ckpt")
    model, auc = rescore(ckpt)
    built = [int(n) for n in model.hparams.configs.enc_len_chr]
    problems = [what for what, ok in [
        (f"{len(ids) - in_set} of the {len(ids)} SNPs read are outside {s}", in_set == len(ids)),
        (f"the network was built for {sum(built)} SNPs, the list holds {len(ids)}",
         built == [len(z[f"idx_{c}"]) for c in chroms]),
        (f"SNPs entered {rec['snps_entered']}, the set holds {len(set_ids(s))}", rec["snps_entered"] == len(set_ids(s))),
        (f"SNPs used {rec['snps_used']}, the list holds {len(ids)}", rec["snps_used"] == len(ids)),
        (f"{rec['trained_weights']} trained weights, not {WEIGHTS}", rec["trained_weights"] == WEIGHTS),
        (f"re-scored AUROC {auc}, recorded {rec['val_auroc']}", abs(auc - rec["val_auroc"]) <= TOL),
        (f"peak {rec['gpu_peak_mib']} MiB, {rec['declared_gib']} GiB declared",
         0 < rec["gpu_peak_mib"] <= 1024 * rec["declared_gib"]),
        (f"{rec['checks']} tuning checks recorded", rec["checks"] >= 1 and os.path.exists(f"{R}/{cell}/{disease}.records.csv")),
    ] if not ok]
    print(json.dumps({"run": f"{cell}/{disease}", "snps_entered": rec["snps_entered"], "snps_used": rec["snps_used"],
                      "all_in_set": in_set == len(ids), "trained_weights": rec["trained_weights"],
                      "tuning_auroc": rec["val_auroc"], "rescored": auc, "difference": abs(auc - rec["val_auroc"]),
                      "gpu_peak_mib": rec["gpu_peak_mib"], "declared_gib": rec["declared_gib"], "problems": problems}),
          flush=True)
    return not problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["order", "build", "gib", "run", "check"])
    ap.add_argument("cell", nargs="?")
    ap.add_argument("disease", nargs="?")
    ap.add_argument("--threads", type=int, default=8, help="plink2's threads for the clumping")
    a = ap.parse_args(argv)
    if a.step == "order":
        print("\n".join(f"{c} {d}" for c, d in runs()), flush=True)
    elif a.step == "build":
        build(a.threads)
    elif a.step == "gib":
        print(gib(a.cell, a.disease), flush=True)
    elif a.step == "run":
        out = collect(a.cell, a.disease, *train(a.cell, a.disease))
        print(f"done: tuning AUROC {out['val_auroc']:.4f}; {out['snps_used']:,} of {out['snps_entered']:,} SNPs; "
              f"{out['steps']:,} steps; peak {out['gpu_peak_mib']:,} MiB; {out['wall_s']:.0f} s", flush=True)
    else:
        sys.exit(0 if check(a.cell, a.disease) else 1)


if __name__ == "__main__":
    main()
