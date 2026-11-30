"""One run of classic DeepGP on a synthetic dataset (methods.md, "Synthetic ladder"). Its SNPs are chosen as it starts,
from its own rung's GWAS by the paper's rule (build_lists.synthetic_cell; a list of a few MB is kept). main_genome.py
then trains with synthgp's data module, which reads real participants from the genotype store and assembles generated
people as their batches are drawn. The chosen model is re-scored on the tuning people it was chosen by, which must
reproduce its record, and scored on the synthetic and real tuning cohorts (score_genome.py); synthgp.evaluate sets those
scores against the floor and the linear ceiling. Settings: ARGS below (the paper's type 2 diabetes settings, seed 1;
tuning checks every 300 batches up to 12,000, then every 3,000; at least one full pass).

Runs on the GPU it is given, with DEEPWIDEGP_REPO naming the DeepWideGP copy to use and that copy's synthetic-data
folder on PYTHONPATH (synthetic_chain.sh sets both). --select_only builds the list without a GPU and prints, last, the
peak GPU memory (GiB) the run declares to the shared queue:
    python synthetic_run.py --dataset <world>/<dataset> --trait additive --out <data>/classic_deepgp_synthetic/<world>
Outputs: the list in <out>/datasets/<trait>/<dataset>; the run in <out>/work/<dataset>/<trait> (main_genome.py's results
folder holds results.json, records.csv, gpu_memory.json and synthetic_<cohort>.json, aggregates only); per-person
scores, owner-only, in
<world>/<dataset>/scores/classic_deepgp/synthetic/<trait>/<split>.npz. A run without results.json is started again
from nothing; one with it is only scored (outputs that exist are kept)."""
import argparse
import gc
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_lists as bl  # noqa: E402

ARGS = ["--dm", "snps_covs", "--exp_name", "final_model", "--snp_embed", "cov", "--final_pool", "atten",
        "--batch_size", "64", "--d_model", "32", "--e_layers", "1", "--dropout", "0.2", "--lr", "7e-4",
        "--n_heads", "4", "--n_fcn", "2", "--l2", "1e-4", "--patience", "10", "--cov_dim", "2",
        "--snp_stats", "train", "--balanced_batches", "--min_passes", "1", "--sparse_checks_after", "12000",
        "--sparse_check_every", "3000", "--seed", "1", "--num_workers", "4"]
COHORTS = ["synval", "realval"]          # all 500,000 synthetic tuning people; the 20,000 real tuning participants
KEPT, BACK = 1.7, 4.35   # GPU KiB per person and SNP at width 32, one block (measured 10-11 Nov 2026): kept for the
                         # backward pass over every chromosome, and for the one chromosome being back-propagated


def declared_gib(per_chrom, batch=64):
    """The run's peak GPU memory as nvidia-smi shows it, to declare to the queue: the measured model, a fifth more and
    1 GiB for the CUDA context and the allocator's cache (the real ladder measured 4.7-8 GB; this gives 7-10)."""
    kib = batch * (KEPT * sum(per_chrom.values()) + BACK * max(per_chrom.values()))
    return math.ceil(1.2 * kib / 2 ** 20 + 1)


def note(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="a synthetic dataset folder, <world>/<dataset>")
    ap.add_argument("--trait", required=True)
    ap.add_argument("--out", required=True, help="this world's folder of lists and runs")
    ap.add_argument("--args_file", default=os.path.abspath(__file__), help="a file whose ARGS are the run's settings")
    ap.add_argument("--cohorts", nargs="*", default=COHORTS, help="evaluation cohorts scored after the tuning set")
    ap.add_argument("--threads", type=int, default=8, help="plink2's threads for the clumping")
    ap.add_argument("--select_only", action="store_true", help="build the list, print the GiB to declare, and stop")
    a = ap.parse_args(argv)
    a.out = os.path.abspath(a.out)                                  # the scorer rebuilds the run's --data_dir from it
    import synthgp  # noqa: F401  (DEEPWIDEGP_REPO on sys.path before anything of DeepWideGP is imported)
    from genostore.store import GenoStore

    src = os.path.abspath(a.dataset)
    name = os.path.basename(os.path.normpath(src))
    with open(os.path.join(src, "store.json")) as f:
        spec = json.load(f)
    gs = GenoStore(spec["store"])
    log = bl.synthetic_cell(os.path.join(a.out, "datasets"), a.trait, src, {c: gs.variants(c) for c in map(str, gs.chroms)},
                            a.threads)
    if log:
        note(f"{name}/{a.trait}: {log['lead_snps']:,} SNPs from {log['snps_p_at_most_threshold']:,} at p <= 0.05 "
             f"({log['seconds']:.0f} s)")
    with open(os.path.join(a.out, "datasets", a.trait, name, "build_log.json")) as f:
        gib = declared_gib(json.load(f)["per_chrom"])
    if a.select_only:
        print(gib, flush=True)
        return
    import torch
    from synthgp.evaluate import score_all
    from synthgp.hookup import SyntheticDataModule
    import main_genome
    import score_genome as sg
    main_genome.SNPStoreDataModule = SyntheticDataModule      # main_genome.build (the scorer's too) reads synthetic people
    args = sg.scheduler_value(a.args_file, "ARGS")
    configs = sg.cell_configs(name, a.trait, a.out, args)
    work = os.path.join(a.out, "work", name, a.trait)
    res = os.path.join(work, main_genome.results_folder(configs))
    if not os.path.exists(os.path.join(res, "results.json")):
        if os.path.exists(work):
            shutil.rmtree(work)                                     # a run cut short: again from nothing
        os.makedirs(work, mode=0o700)
        here = os.getcwd()
        os.chdir(work)
        sys.argv = ["main_genome.py", "--label", a.trait, "--labels", a.trait, "--rd_mode", name,
                    "--data_dir", os.path.join(a.out, "datasets"), *args]
        note(f"{name}/{a.trait}: training")
        main_genome.main()
        os.chdir(here)
        with open(os.path.join(res, "gpu_memory.json"), "w") as f:      # the training's peak, beside what was declared
            json.dump({"declared_gib": gib, "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                       "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}, f, indent=1)
        gc.collect()                                                 # the training loaders' workers end here
        torch.cuda.empty_cache()
    sg.score_cell(name, a.trait, argparse.Namespace(
        ladder=a.out, out=os.path.dirname(src), experiment="synthetic", cohort=list(a.cohorts), scheduler=a.args_file,
        held_out_dir=src, device="cuda", force=False, check_only=False))
    scores = os.path.join(os.path.dirname(src), name, "scores", "classic_deepgp", "synthetic", a.trait)
    for cohort in a.cohorts:
        z = np.load(os.path.join(scores, f"{cohort}.npz"))["logit_population"].astype(np.float64)
        r = score_all(spec["synthetic"], cohort, z, [a.trait])[a.trait]
        with open(os.path.join(res, f"synthetic_{cohort}.json"), "w") as f:
            json.dump(r, f, indent=1)
        note(f"{name}/{a.trait} on {cohort}: AUROC {r['auroc']['value']:.4f}, {r['auroc_minus_floor']['value']:+.4f} "
             f"against the floor")


if __name__ == "__main__":
    main()
