"""SNP lists for the classic DeepGP ladder (methods.md, section "Ladder runs"): one dataset folder per (disease,
rung) that reads the main HapMap3+ store, with no genotypes copied. For each cell, the rung's own GWAS of that
disease (the PGI arm's), p <= 0.05, clumped at r2 0.7 within 500 kb on the LD panel (build_datasets.leads), gives
the SNPs; each SNP's sign turns its dosage into the risk allele's (log odds ratio > 0). Writes
<out>/<disease>/<rung>/{store.json, snps.npz, build_log.json} and links the rung's sample tables; the training SNP
statistics are shared per rung in <out>/stats/<rung>. Prints aggregates only. Resumes: finished cells are skipped.
With a pruned SNP set (the SNPs-per-person study, snp_ratio.py) the GWAS is cut to the set before the clumping and the
folder is <out>/<disease>/<rung>_<set>. synthetic_cell() does the same for a trait of a synthetic dataset;
synthetic_run.py calls it as each run starts.
Usage: python build_lists.py --out <dir> [--rungs ...] [--diseases ...] [--threads 8]"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_datasets as bd                                         # leads(), the comparator's clumping

P_MAX, R2, KB = 0.05, 0.7, 500                                       # the paper's rule (Zhu et al. 2026)


def risk_list(lead_ids, ss, variants):
    """Store indices (sorted, per chromosome) and signs of the lead SNPs. ss: sumstats [SNP, A1, A2, BETA];
    variants: {chrom: store.variants(chrom)}. Sign +1 when the store's ALT allele raises risk, -1 when REF does."""
    ss = ss.set_index("SNP")
    out, n_neg = {}, 0
    for c, v in variants.items():
        ids = np.asarray(v["id"]).astype(str)
        keep = np.flatnonzero(np.isin(ids, list(lead_ids)))
        if len(keep) < bd.MIN_PER_CHROM:
            raise ValueError(f"chr{c}: {len(keep)} lead SNPs, fewer than {bd.MIN_PER_CHROM}")
        s = ss.reindex(ids[keep])
        alt, ref = np.asarray(v["alt"])[keep].astype(str), np.asarray(v["ref"])[keep].astype(str)
        a1 = s["A1"].to_numpy(str)
        if not np.all((a1 == alt) | (a1 == ref)) or s["BETA"].isna().any():
            raise ValueError(f"chr{c}: summary-statistic alleles do not match the store's")
        beta_alt = np.where(a1 == alt, s["BETA"].to_numpy(float), -s["BETA"].to_numpy(float))
        sign = np.where(beta_alt < 0, -1.0, 1.0).astype(np.float32)
        out[f"idx_{c}"], out[f"sign_{c}"] = keep.astype(np.int64), sign
        n_neg += int((sign < 0).sum())
    found = sum(len(v) for k, v in out.items() if k.startswith("idx_"))
    if found != len(lead_ids):
        raise ValueError(f"{len(lead_ids) - found} lead SNPs are not in the store")
    return out, n_neg


LADDER_STATS = f"{bd.DATA}/classic_deepgp_ladder/datasets/stats"     # the real ladder's cached training statistics


def link_ladder_stats(stats, rung):
    """Link the real ladder's cached training statistics of a rung into a statistics folder: the same store and people."""
    for f in glob.glob(os.path.join(LADDER_STATS, rung, "snp_stats_train_*.npz")):
        if not os.path.lexists(os.path.join(stats, os.path.basename(f))):
            os.symlink(f, os.path.join(stats, os.path.basename(f)))


def build_cell(out, disease, rung, store, variants, threads, tables=None, snp_set=None):
    """One cell's list. snp_set: (name, ids) of a pruned set; the GWAS is cut to it before the clumping, the rung's
    statistics are the ladder's, and the clumping's files are removed once the list is written."""
    d = os.path.join(out, disease, rung if snp_set is None else f"{rung}_{snp_set[0]}")
    if os.path.exists(os.path.join(d, "build_log.json")):
        return None
    os.makedirs(d, mode=0o700, exist_ok=True)
    work = os.path.join(out, "clump")
    os.makedirs(work, mode=0o700, exist_ok=True)
    t0 = time.time()
    name = f"ladder_{disease}" if snp_set is None else f"{snp_set[0]}_{disease}"
    ids, counts, _ = bd.leads(rung, [disease], name, work, threads, P_MAX, True, R2, KB,
                              keep=None if snp_set is None else snp_set[1])
    ss = pd.read_csv(f"{bd.DATA}/pgi/gwas_sumstats/{rung}/{disease}.sumstats.tsv.gz", sep="\t",
                     usecols=["SNP", "A1", "A2", "BETA"], dtype={"SNP": str})
    lst, n_neg = risk_list(ids, ss, variants)
    np.savez(os.path.join(d, "snps.npz"), **lst)
    tables = tables or os.path.join(bd.DS, rung)
    for split in ("train", "val", "test"):
        link = os.path.join(d, f"samples_{split}.tsv")
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(os.path.join(tables, f"samples_{split}.tsv")), link)
    spec = json.load(open(os.path.join(tables, "store.json")))
    stats = os.path.join(out, "stats", rung)
    os.makedirs(stats, mode=0o700, exist_ok=True)
    json.dump({"store": store, "pos_mode": "pos", "labels": spec["labels"], "covariates": spec["covariates"],
               "snps": "snps.npz", "stats_dir": stats}, open(os.path.join(d, "store.json"), "w"), indent=1)
    log = {**counts, "snps_turned_to_ref": n_neg, "selection": f"p <= {P_MAX:g}, clumped at r2 {R2:g} within {KB} kb",
           "per_chrom": {k[4:]: int(len(v)) for k, v in lst.items() if k.startswith("idx_")},
           "seconds": round(time.time() - t0, 1)}
    if snp_set is not None:
        link_ladder_stats(stats, rung)
        log["snp_set"] = snp_set[0]
        for f in (f"{rung}_{name}_p.tsv", f"{rung}_{name}.clumps", f"{rung}_{name}.log"):
            os.remove(os.path.join(work, f))
    json.dump(log, open(os.path.join(d, "build_log.json"), "w"), indent=1)
    for f in os.listdir(d):
        if not os.path.islink(os.path.join(d, f)):
            os.chmod(os.path.join(d, f), 0o600)
    return log


def synthetic_gwas(path):
    """A synthetic rung's GWAS (synthgp.gwas; A1 is the store's ALT) with -log10 p from Z: P underflows to 0 for the
    strongest SNPs of the largest rungs, Z does not."""
    ss = pd.read_csv(path, sep="\t", usecols=["SNP", "A1", "A2", "BETA", "Z"], dtype={"SNP": str, "A1": str, "A2": str})
    if ss["SNP"].duplicated().any() or ss[["BETA", "Z"]].isna().any().any():
        raise ValueError(f"{path}: repeated SNPs or missing statistics")
    ss["NLOG10P"] = -(np.log(2.0) + norm.logsf(np.abs(ss["Z"].to_numpy(float)))) / np.log(10.0)
    return ss


def clump_log10(ss, out, threads):
    """bd.leads' clumping (index SNPs at p <= P_MAX, any SNP may join a clump, r2 R2 within KB on the LD panel), read
    on -log10 p. Returns the lead IDs; plink2's files are removed, except when it fails."""
    inp, floor = f"{out}_p.tsv", -np.log10(P_MAX)
    ss[["SNP", "NLOG10P"]].to_csv(inp, sep="\t", index=False, float_format="%.17g")
    cmd = [bd.PLINK2, "--bfile", bd.PANEL, "--clump", "cols=chrom", inp, "--clump-log10", "input-only",
           "--clump-id-field", "SNP", "--clump-p-field", "NLOG10P", "--clump-log10-p1", repr(floor),
           "--clump-log10-p2", "0", "--clump-r2", f"{R2:g}", "--clump-kb", str(KB), "--threads", str(threads),
           "--memory", "8000", "--out", out]
    r = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS="1"), capture_output=True, text=True)
    if r.returncode != 0 or os.path.exists(f"{out}.clumps.missing_id"):
        raise RuntimeError(f"plink2 --clump failed or missed SNPs in the panel (exit {r.returncode}); see {out}.log")
    ids = pd.read_csv(f"{out}.clumps", sep="\t", usecols=["ID"], dtype={"ID": str})["ID"].to_numpy()
    if len(set(ids)) != len(ids) or not np.all(ss.set_index("SNP")["NLOG10P"].reindex(ids).to_numpy() >= floor):
        raise RuntimeError(f"plink2's leads are not distinct SNPs with p <= {P_MAX:g}")
    for f in (inp, f"{out}.clumps", f"{out}.log"):
        os.remove(f)
    return set(ids)


def synthetic_cell(out, trait, src, variants, threads=8):
    """build_cell for one trait of a synthetic dataset (src: <world>/<dataset>, whose people synthgp's data module
    reads or assembles): the SNPs by the paper's rule from the rung's own GWAS of the trait (store.json "gwas"); the
    dataset's store.json kept, with the list and base-pair positions added, and its tables linked. A real-sized rung's
    training people are the real ladder's, in the same order, so its statistics folder links that rung's cache."""
    name = os.path.basename(os.path.normpath(src))
    d = os.path.join(out, trait, name)
    if os.path.exists(os.path.join(d, "build_log.json")):
        return None
    with open(os.path.join(src, "store.json")) as f:
        spec = json.load(f)
    if trait not in spec["labels"]:
        raise KeyError(f"{trait} is not a trait of {src}")
    gwas = os.path.join(spec["synthetic"], "gwas", spec["gwas"], f"{trait}.sumstats.tsv.gz")
    os.makedirs(d, mode=0o700, exist_ok=True)
    t0 = time.time()
    ss = synthetic_gwas(gwas)
    lst, n_neg = risk_list(clump_log10(ss, os.path.join(d, "clump"), threads), ss, variants)
    np.savez(os.path.join(d, "snps.npz"), **lst)
    for f in sorted(os.listdir(src)):
        if f.startswith("samples_") and f.endswith(".tsv") and not os.path.lexists(os.path.join(d, f)):
            os.symlink(os.path.realpath(os.path.join(src, f)), os.path.join(d, f))
    stats = os.path.join(out, "stats", name)
    os.makedirs(stats, mode=0o700, exist_ok=True)
    if name.startswith("realtrain_"):
        link_ladder_stats(stats, name[len("realtrain_"):])
    with open(os.path.join(d, "store.json"), "w") as f:
        json.dump({**spec, "pos_mode": "pos", "snps": "snps.npz", "stats_dir": stats}, f, indent=1)
    per = {k[4:]: int(len(v)) for k, v in lst.items() if k.startswith("idx_")}
    log = {"gwas": gwas, "snps_tested": int(len(ss)), "snps_p_at_most_threshold": int((ss["NLOG10P"] >= -np.log10(P_MAX)).sum()),
           "lead_snps": sum(per.values()), "snps_turned_to_ref": n_neg, "per_chrom": per, "ld_panel": bd.PANEL,
           "selection": f"p <= {P_MAX:g} (from Z), clumped at r2 {R2:g} within {KB} kb", "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(d, "build_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    for f in os.listdir(d):
        if not os.path.islink(os.path.join(d, f)):
            os.chmod(os.path.join(d, f), 0o600)
    return log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rungs", nargs="+", default=list(bd.SIZES))
    ap.add_argument("--diseases", nargs="+")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tables", help="the folder whose store.json and sample tables the cells use (default: data/datasets/ard30/<rung>)")
    a = ap.parse_args(argv)
    sys.path.insert(0, bd.REPO)
    from genostore.store import GenoStore
    store = bd.MAIN
    gs = GenoStore(store)
    variants = {c: gs.variants(c) for c in map(str, gs.chroms)}
    for rung in a.rungs:
        tables = a.tables or os.path.join(bd.DS, rung)
        diseases = a.diseases or json.load(open(os.path.join(tables, "store.json")))["labels"]
        for disease in diseases:
            log = build_cell(a.out, disease, rung, store, variants, a.threads, tables)
            if log:
                print(json.dumps({"disease": disease, "rung": rung, **{k: log[k] for k in ("snps_p_at_most_threshold", "lead_snps", "snps_turned_to_ref", "seconds")}}), flush=True)


if __name__ == "__main__":
    main()
