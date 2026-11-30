"""The synthetic chain's GPU check, run on the first card it gets (synthetic_chain.sh). First the GPU tests of the
DeepWideGP copy that cover classic DeepGP's training and scoring; then a short run through synthetic_run.py itself on
the smallest rung, cut to its first 2,000 training and 1,000 synthetic tuning people, patience 1 and the real
tuning participants scored: the SNP list must be the one the full runs get, the run must train past one full pass,
record each check, stay within the GPU memory it declared (less 0.5 GiB for the CUDA context, which PyTorch does not
count), reproduce its record when re-scored and write every output the chain collects. Its folder in data/ is
removed when it passes.
    CUDA_VISIBLE_DEVICES=<gpu> python gpu_check.py <records folder R>      (environment as synthetic_chain.sh sets it)"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD = "/mnt/sdg/robert/deepwidegp/data/synthetic/r2"
CHECK = "/mnt/sdg/robert/deepwidegp/data/classic_deepgp_synthetic/gpu_check"
RUNG, TRAIT, LEADS = "realtrain_hm3plus_n13199", "additive", 34716     # LEADS: the rule on this GWAS, counted 30 Nov 2026
TESTS = ["tests/test_main_genome_training.py", "tests/test_score_genome.py", "tests/test_classic_ladder_inputs.py"]


def head(src, dst, n):
    with open(src) as f, open(dst, "w") as g:
        for i, line in enumerate(f):
            if i > n:
                break
            g.write(line)


def main():
    R = sys.argv[1]
    t0, out = time.time(), {}
    repo = os.environ["DEEPWIDEGP_REPO"]
    tmp = f"/dev/shm/classic_deepgp_gpu_check_{os.getpid()}"     # not under /tmp: another user's /tmp/.git trips the scorer's guard
    for name, extra, need in (("tests", TESTS, None), ("trained", [TESTS[1], "-k", "trained"], "1 passed")):
        r = subprocess.run([sys.executable, "-m", "pytest", *extra, "-q", "-p", "no:cacheprovider", f"--basetemp={tmp}"],
                           cwd=repo, capture_output=True, text=True)
        shutil.rmtree(tmp, ignore_errors=True)
        print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if r.returncode != 0 or (need and (need not in last or "skipped" in last)):   # the GPU test must run, not skip
            sys.exit(f"{name}: {last or 'no pytest summary'}")
        out[name] = last
    if os.path.exists(CHECK):
        shutil.rmtree(CHECK)
    src = os.path.join(CHECK, "src", RUNG)
    os.makedirs(src, mode=0o700)
    full = os.path.join(WORLD, RUNG)
    shutil.copyfile(os.path.join(full, "store.json"), os.path.join(src, "store.json"))
    head(os.path.join(full, "samples_train.tsv"), os.path.join(src, "samples_train.tsv"), 2000)
    head(os.path.join(full, "samples_val.tsv"), os.path.join(src, "samples_val.tsv"), 1000)
    for split in ("test", "realval"):
        os.symlink(os.path.realpath(os.path.join(full, f"samples_{split}.tsv")), os.path.join(src, f"samples_{split}.tsv"))
    sys.path.insert(0, HERE)
    import synthetic_run
    args = list(synthetic_run.ARGS)
    args[args.index("--patience") + 1] = "1"
    with open(os.path.join(CHECK, "check_args.py"), "w") as f:
        f.write(f"ARGS = {args!r}\n")
    run = subprocess.run([sys.executable, os.path.join(HERE, "synthetic_run.py"), "--dataset", src, "--trait", TRAIT,
                          "--out", os.path.join(CHECK, "out"), "--args_file", os.path.join(CHECK, "check_args.py"),
                          "--cohorts", "realval"], capture_output=True, text=True)
    print(run.stdout[-4000:], run.stderr[-4000:], flush=True)
    if run.returncode != 0:
        sys.exit(f"the short run failed (exit {run.returncode})")
    res = os.path.join(CHECK, "out", "work", RUNG, TRAIT, "DeepGP/results/DeepGP_snps_covs", TRAIT, "final_model")
    rec = json.load(open(os.path.join(res, "results.json")))
    build = json.load(open(os.path.join(CHECK, "out", "datasets", TRAIT, RUNG, "build_log.json")))
    rows = list(csv.DictReader(open(os.path.join(res, "records.csv"))))
    one_pass = -(-(rec["train_people"] - rec["train_cases"]) // 32)
    scores = os.path.join(CHECK, "src", RUNG, "scores", "classic_deepgp", "synthetic", TRAIT)
    z = {s: np.load(os.path.join(scores, f"{s}.npz")) for s in ("val", "realval")}
    real = json.load(open(os.path.join(res, "synthetic_realval.json")))
    mem = json.load(open(os.path.join(res, "gpu_memory.json")))
    problems = [what for what, ok in [
        (f"the list has {build['lead_snps']} SNPs, not {LEADS}", build["lead_snps"] == LEADS == rec["snps"]),
        ("the run stopped before one full pass", rec["steps"] >= one_pass),
        ("a check was not recorded", [int(r_["step"]) for r_ in rows] == list(range(300, rec["steps"] + 1, 300))),
        ("the tuning AUROC is not a number", np.isfinite(rec["val_auroc"])),
        ("the scores lack people or the population scale", len(z["val"]["iid"]) == 1000 and len(z["realval"]["iid"]) == 20000
         and all("logit_population" in v.files for v in z.values())),
        ("the real tuning people were not set against the floor", np.isfinite(real["auroc"]["value"])),
        (f"the run reserved {mem['peak_reserved_gib']} GiB, more than its {mem['declared_gib']} GiB less 0.5",
         mem["peak_reserved_gib"] <= mem["declared_gib"] - 0.5),
    ] if not ok]
    out.update(steps=rec["steps"], one_pass_steps=one_pass, snps=rec["snps"], val_auroc=rec["val_auroc"], gpu_memory=mem,
               realval_auroc=real["auroc"]["value"], seconds=round(time.time() - t0), problems=problems)
    with open(os.path.join(R, "logs", "gpu_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)
    if problems:
        sys.exit("; ".join(problems))
    shutil.rmtree(CHECK)


if __name__ == "__main__":
    main()
