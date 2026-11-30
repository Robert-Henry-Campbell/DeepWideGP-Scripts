"""The ladder's SNP lists: store indices and risk-allele signs.  python -m pytest scripts/classic-deepgp-comparator/test_build_lists.py -q"""
import importlib.util
import json
import os
import pathlib
import stat
import sys

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _bl():
    spec = importlib.util.spec_from_file_location("build_lists", HERE / "build_lists.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def variants(ids, ref, alt):
    return {"id": np.array(ids, dtype=object), "ref": np.array(ref, dtype=object), "alt": np.array(alt, dtype=object)}


VAR = {"1": variants(["a", "b", "c", "d", "e"], list("AAAAA"), list("GGGGG")),
       "2": variants(["f", "g", "h", "i"], list("CCCC"), list("TTTT"))}


def sumstats(rows):
    return pd.DataFrame(rows, columns=["SNP", "A1", "A2", "BETA"])


def test_indices_and_signs_follow_the_risk_allele():
    bl = _bl()
    ss = sumstats([["a", "G", "A", 0.2], ["b", "G", "A", -0.1], ["d", "A", "G", 0.3], ["e", "A", "G", -0.05],
                   ["c", "G", "A", 0.0], ["f", "T", "C", 0.1], ["h", "C", "T", 0.4], ["i", "T", "C", -0.2],
                   ["g", "T", "C", 0.9]])
    out, n_neg = bl.risk_list({"e", "a", "b", "d", "f", "h", "i"}, ss, VAR)
    assert list(out["idx_1"]) == [0, 1, 3, 4] and list(out["idx_2"]) == [0, 2, 3]   # store order, unlisted SNPs left out
    # +1: ALT raises risk (A1 = ALT, beta > 0; or A1 = REF, beta < 0); -1: REF raises risk
    assert list(out["sign_1"]) == [1, -1, -1, 1] and list(out["sign_2"]) == [1, -1, -1]
    assert n_neg == 4 and out["sign_1"].dtype == np.float32 and out["idx_1"].dtype == np.int64


def test_lists_need_three_snps_per_chromosome_and_matching_alleles(monkeypatch):
    bl = _bl()
    ok = sumstats([[s, "G", "A", 0.1] for s in "abcde"] + [[s, "T", "C", 0.1] for s in "fghi"])
    with pytest.raises(ValueError, match="fewer than 3"):
        bl.risk_list({"a", "b", "c", "f", "g"}, ok, VAR)
    bad = ok.copy()
    bad.loc[bad.SNP == "b", "A1"] = "T"                                       # neither of the store's alleles
    with pytest.raises(ValueError, match="alleles do not match"):
        bl.risk_list({"a", "b", "c", "f", "g", "h"}, bad, VAR)
    with pytest.raises(ValueError, match="not in the store"):
        bl.risk_list({"a", "b", "c", "f", "g", "h", "zz"}, ok, VAR)


# ---- synthetic datasets: the SNPs chosen as each run starts (methods "Synthetic ladder") ----

def gwas_file(path, rows):
    """A synthgp.gwas table (A1 = the store's ALT) with the columns synthetic_gwas reads."""
    df = pd.DataFrame(rows, columns=["SNP", "A1", "A2", "BETA", "Z"])
    df.insert(0, "CHR", 1)
    df["P"] = 0.5
    df.to_csv(path, sep="\t", index=False, compression="gzip")


def test_synthetic_p_comes_from_z_and_stays_finite_where_p_underflows(tmp_path):
    from scipy.stats import norm
    bl = _bl()
    z = [0.0, 1.959963984540054, -3.0, 38.0, -60.0]
    gwas_file(tmp_path / "t.sumstats.tsv.gz", [[f"s{i}", "G", "A", v / 100, v] for i, v in enumerate(z)])
    ss = bl.synthetic_gwas(tmp_path / "t.sumstats.tsv.gz")
    got = ss["NLOG10P"].to_numpy()
    assert got[0] == 0 and abs(got[1] - (-np.log10(0.05))) < 1e-12                      # p 1, and p 0.05 exactly
    assert abs(got[2] - (-np.log10(2 * norm.sf(3.0)))) < 1e-12
    # P underflows at |Z| 60; -log10 p from the normal tail's asymptotic series, ln(1 - 1/z^2 + 3/z^4) for the rest
    tail = 60.0 ** 2 / 2 + np.log(60.0) + 0.5 * np.log(2 * np.pi) - np.log(1 - 1 / 3600 + 3 / 60.0 ** 4) - np.log(2)
    assert 2 * norm.sf(60.0) == 0 and abs(got[4] - tail / np.log(10)) < 1e-6
    assert got[3] < got[4]                                                              # still ordered by |Z|


def test_synthetic_gwas_refuses_repeated_snps_or_missing_statistics(tmp_path):
    bl = _bl()
    gwas_file(tmp_path / "a.sumstats.tsv.gz", [["s1", "G", "A", 0.1, 1.0], ["s1", "G", "A", 0.2, 2.0]])
    with pytest.raises(ValueError, match="repeated SNPs or missing"):
        bl.synthetic_gwas(tmp_path / "a.sumstats.tsv.gz")
    gwas_file(tmp_path / "b.sumstats.tsv.gz", [["s1", "G", "A", 0.1, np.nan]])
    with pytest.raises(ValueError, match="repeated SNPs or missing"):
        bl.synthetic_gwas(tmp_path / "b.sumstats.tsv.gz")


def synthetic_dataset(tmp_path, name):
    """A world folder with one rung's GWAS of trait 'additive', and a dataset folder naming it, as synthgp writes them."""
    world, src = tmp_path / "world", tmp_path / "world" / name
    (world / "gwas" / name).mkdir(parents=True)
    src.mkdir()
    spec = {"store": "/somewhere/hm3plus", "pos_mode": "index", "labels": ["additive", "null"],
            "covariates": ["birth_year", "sex"], "synthetic": str(world), "gwas": name, "then": "train"}
    (src / "store.json").write_text(json.dumps(spec))
    for split in ("train", "val", "test", "synval", "realval", "shared"):
        (src / f"samples_{split}.tsv").write_text("IID\tadditive\tnull\tbirth_year\tsex\n")
    rows = [[s, "G", "A", 0.2, 3.0] for s in "abcde"] + [[s, "T", "C", -0.1, -2.5] for s in "fghi"]
    gwas_file(world / "gwas" / name / "additive.sumstats.tsv.gz", rows)
    return spec, src


def test_a_synthetic_cell_keeps_the_dataset_and_adds_the_list(tmp_path, monkeypatch):
    bl = _bl()
    spec, src = synthetic_dataset(tmp_path, "realfirst_n431744")
    seen = {}

    def clump(ss, out, threads):                       # plink2 on the panel is tested on real data below
        seen.update(rows=len(ss), threads=threads, out=out)
        return {"a", "b", "c", "f", "g", "i"}
    monkeypatch.setattr(bl, "clump_log10", clump)
    out = tmp_path / "datasets"
    log = bl.synthetic_cell(str(out), "additive", str(src), VAR, threads=3)
    d = out / "additive" / "realfirst_n431744"
    got = json.loads((d / "store.json").read_text())
    assert got == {**spec, "pos_mode": "pos", "snps": "snps.npz", "stats_dir": str(out / "stats" / "realfirst_n431744")}
    z = np.load(d / "snps.npz")
    assert list(z["idx_1"]) == [0, 1, 2] and list(z["sign_1"]) == [1, 1, 1]          # A1 = ALT, beta > 0
    assert list(z["idx_2"]) == [0, 1, 3] and list(z["sign_2"]) == [-1, -1, -1]       # A1 = ALT, beta < 0: REF raises risk
    for split in ("train", "val", "test", "synval", "realval", "shared"):
        link = d / f"samples_{split}.tsv"
        assert link.is_symlink() and os.path.realpath(link) == os.path.realpath(src / f"samples_{split}.tsv")
    assert log["lead_snps"] == 6 and log["snps_turned_to_ref"] == 3 and log["snps_tested"] == 9
    assert log["snps_p_at_most_threshold"] == 9 and log["per_chrom"] == {"1": 3, "2": 3}
    assert seen == {"rows": 9, "threads": 3, "out": str(d / "clump")}
    for f in ("store.json", "snps.npz", "build_log.json"):
        assert stat.S_IMODE(os.stat(d / f).st_mode) == 0o600
    assert not list((out / "stats" / "realfirst_n431744").iterdir())                 # a larger rung: the pool's statistics
    assert bl.synthetic_cell(str(out), "additive", str(src), VAR) is None             # done cells are skipped
    with pytest.raises(KeyError, match="not a trait"):
        bl.synthetic_cell(str(out), "gxsex", str(src), VAR)


def test_a_real_sized_synthetic_rung_links_the_real_ladders_statistics(tmp_path, monkeypatch):
    bl = _bl()
    _, src = synthetic_dataset(tmp_path, "realtrain_hm3plus_n13199")
    cache = tmp_path / "ladder_stats" / "hm3plus_n13199"
    cache.mkdir(parents=True)
    (cache / "snp_stats_train_0123456789abcdef.npz").write_bytes(b"x")
    monkeypatch.setattr(bl, "LADDER_STATS", str(tmp_path / "ladder_stats"))
    monkeypatch.setattr(bl, "clump_log10", lambda ss, out, threads: {"a", "b", "c", "f", "g", "h"})
    bl.synthetic_cell(str(tmp_path / "datasets"), "additive", str(src), VAR)
    link = tmp_path / "datasets" / "stats" / "realtrain_hm3plus_n13199" / "snp_stats_train_0123456789abcdef.npz"
    assert link.is_symlink() and os.path.realpath(link) == str(cache / "snp_stats_train_0123456789abcdef.npz")


REAL_LIST = "/mnt/sdg/robert/deepwidegp/data/classic_deepgp_ladder/datasets/E11/hm3plus_n13199/snps.npz"
REAL_GWAS = "/mnt/sdg/robert/deepwidegp/data/pgi/gwas_sumstats/hm3plus_n13199/E11.sumstats.tsv.gz"


@pytest.mark.skipif(not (os.path.exists(REAL_LIST) and os.path.exists(REAL_GWAS)), reason="the real ladder's files are not here")
def test_clumping_on_minus_log10_p_reproduces_the_real_ladders_list(tmp_path):
    """The real ladder clumped on P (build_datasets.leads); the same GWAS read as -log10 P must give its leads exactly."""
    bl = _bl()
    sys.path.insert(0, bl.bd.REPO)
    from genostore.store import GenoStore
    ss = pd.read_csv(REAL_GWAS, sep="\t", usecols=["SNP", "P"], dtype={"SNP": str})
    ss = ss[np.isfinite(ss["P"].to_numpy(float)) & (ss["P"] > 0)].assign(NLOG10P=lambda t: -np.log10(t["P"].to_numpy(float)))
    got = bl.clump_log10(ss, str(tmp_path / "e11"), threads=8)
    gs, z = GenoStore(bl.bd.MAIN), np.load(REAL_LIST)
    want = {i for c in map(str, gs.chroms) for i in np.asarray(gs.variants(c)["id"]).astype(str)[z[f"idx_{c}"]]}
    assert got == want and len(got) == 33850
    assert not list(tmp_path.iterdir())                                               # plink2's files removed
