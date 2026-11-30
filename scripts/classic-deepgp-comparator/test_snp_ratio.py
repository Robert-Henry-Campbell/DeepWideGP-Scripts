"""Classic DeepGP in the SNPs-per-person study: the GWAS cut to a pruned set before the clumping, the run order, the
collection of a finished run and its checks, the reproduction gate, and the chain (with stand-ins for the runs and the
GPU queue). Two GPU
tests (skipped without one): a re-score that gives back a ladder run's record, and a short smoke run end to end.
    DEEPGP_REPO=<DeepWideGP 50f0ae6> python -m pytest scripts/classic-deepgp-comparator/test_snp_ratio.py -q"""
import ast
import json
import os
import pathlib
import pickle
import shutil
import stat
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import snp_ratio as sr  # noqa: E402

bl, bd = sr.bl, sr.bl.bd
REAL = "/mnt/sdg/robert/deepwidegp"


def variants(ids, ref, alt):
    return {"id": np.array(ids, dtype=object), "ref": np.array(ref, dtype=object), "alt": np.array(alt, dtype=object)}


VAR = {"1": variants(["a", "b", "c", "d", "e"], list("AAAAA"), list("GGGGG")),
       "2": variants(["f", "g", "h", "i"], list("CCCC"), list("TTTT"))}
P = {"a": 1e-8, "b": 0.01, "c": 0.04, "d": 0.3, "e": 0.02, "f": 0.001, "g": 0.03, "h": 0.6, "i": 0.049}


@pytest.fixture
def gwas(tmp_path, monkeypatch):
    """A rung's GWAS of D1 in a stand-in data folder, and plink2 replaced: it records the SNPs it was given and
    returns as leads those of them with p <= 0.05 (no LD between them), writing the files plink2 writes."""
    data = tmp_path / "data"
    (data / "pgi" / "gwas_sumstats" / "rungA").mkdir(parents=True)
    rows = [[1 if s in "abcde" else 2, s, "G" if s in "abcde" else "T", "A" if s in "abcde" else "C", 0.1, p]
            for s, p in P.items()]
    pd.DataFrame(rows, columns=["CHR", "SNP", "A1", "A2", "BETA", "P"]).to_csv(
        data / "pgi" / "gwas_sumstats" / "rungA" / "D1.sumstats.tsv.gz", sep="\t", index=False)
    monkeypatch.setattr(bd, "DATA", str(data))
    seen = {}

    def plink(cmd, **kw):
        inp, out = cmd[cmd.index("--clump") + 1], cmd[cmd.index("--out") + 1]
        t = pd.read_csv(inp, sep="\t")
        seen.update(snps=set(t["SNP"]), r2=cmd[cmd.index("--clump-r2") + 1], kb=cmd[cmd.index("--clump-kb") + 1])
        t[t["P"] <= 0.05][["SNP"]].rename(columns={"SNP": "ID"}).assign(P=0).to_csv(out + ".clumps", sep="\t", index=False)
        pathlib.Path(out + ".log").write_text("plink2\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(bd.subprocess, "run", plink)
    return data, seen


def test_leads_cut_the_gwas_to_the_set_before_clumping(gwas, tmp_path):
    _, seen = gwas
    keep = {"b", "c", "d", "f", "h", "i"}                  # "a", the strongest SNP, is outside the set
    ids, counts, _ = bd.leads("rungA", ["D1"], "x", str(tmp_path), 1, 0.05, True, 0.7, 500, keep=keep)
    assert seen["snps"] == keep and (seen["r2"], seen["kb"]) == ("0.7", "500")   # plink2 never saw a SNP outside
    assert ids == {"b", "c", "f", "i"}
    assert counts == {"snps_tested": 6, "snps_p_at_most_threshold": 4, "lead_snps": 4}
    ids, counts, _ = bd.leads("rungA", ["D1"], "y", str(tmp_path), 1, 0.05, True, 0.7, 500)   # no set: the ladder's
    assert seen["snps"] == set(P) and "a" in ids and counts["snps_tested"] == 9
    with pytest.raises(ValueError, match="1 SNPs of the set are not in the summary statistics"):
        bd.leads("rungA", ["D1"], "z", str(tmp_path), 1, keep={"b", "zz"})


def tables(tmp_path):
    t = tmp_path / "tables"
    t.mkdir()
    (t / "store.json").write_text(json.dumps({"store": "x", "labels": ["D1", "D2"], "covariates": ["sex"]}))
    for split in ("train", "val", "test"):
        (t / f"samples_{split}.tsv").write_text("IID\tD1\tD2\tsex\n")
    return t


def test_a_set_cell_is_named_by_its_set_reads_the_main_store_and_cleans_up_its_clumping(gwas, tmp_path, monkeypatch):
    cache = tmp_path / "ladder_stats" / "rungA"
    cache.mkdir(parents=True)
    (cache / "snp_stats_train_0123456789abcdef.npz").write_bytes(b"x")
    monkeypatch.setattr(bl, "LADDER_STATS", str(tmp_path / "ladder_stats"))
    t, out = tables(tmp_path), tmp_path / "lists"
    log = bl.build_cell(str(out), "D1", "rungA", "/main/store", VAR, 2, str(t), snp_set=("s5", {"a", "b", "c", "e", "f", "g", "i"}))
    d = out / "D1" / "rungA_s5"
    assert json.loads((d / "store.json").read_text()) == {
        "store": "/main/store", "pos_mode": "pos", "labels": ["D1", "D2"], "covariates": ["sex"], "snps": "snps.npz",
        "stats_dir": str(out / "stats" / "rungA")}                     # the ladder's dataset, with the set's list
    z = np.load(d / "snps.npz")
    assert list(z["idx_1"]) == [0, 1, 2, 4] and list(z["idx_2"]) == [0, 1, 3]
    assert log["snp_set"] == "s5" and log["snps_tested"] == 7 and log["lead_snps"] == 7
    assert log["per_chrom"] == {"1": 4, "2": 3}
    link = out / "stats" / "rungA" / "snp_stats_train_0123456789abcdef.npz"
    assert link.is_symlink() and os.path.realpath(link) == str(cache / "snp_stats_train_0123456789abcdef.npz")
    assert not list((out / "clump").iterdir())                         # plink2's input and outputs removed
    for split in ("train", "val", "test"):
        assert os.path.realpath(d / f"samples_{split}.tsv") == os.path.realpath(t / f"samples_{split}.tsv")
    for f in ("store.json", "snps.npz", "build_log.json"):
        assert stat.S_IMODE(os.stat(d / f).st_mode) == 0o600
    assert bl.build_cell(str(out), "D1", "rungA", "/main/store", VAR, 2, str(t), snp_set=("s5", set("abcefgi"))) is None
    bl.build_cell(str(out), "D1", "rungA", "/main/store", VAR, 2, str(t))     # the ladder's cell beside it, as before
    assert (out / "D1" / "rungA" / "build_log.json").exists() and len(list((out / "clump").iterdir())) == 3


def test_a_failed_list_keeps_the_clumping_files_and_marks_nothing_done(gwas, tmp_path):
    t, out = tables(tmp_path), tmp_path / "lists"
    with pytest.raises(ValueError, match="fewer than 3"):              # chromosome 1 keeps two SNPs only
        bl.build_cell(str(out), "D1", "rungA", "/main/store", VAR, 2, str(t), snp_set=("s5", {"a", "b", "f", "g", "i"}))
    assert not (out / "D1" / "rungA_s5" / "build_log.json").exists()
    assert len(list((out / "clump").iterdir())) == 3


# ---- the order of the 600 runs ----

COUNTS = {"s629k": 630127, "s315k": 313540, "s157k": 157808, "s79k": 79027}
# people x SNPs by hand: 1.04e9, 2.077e9, 2.083e9, 4.138e9, 4.148e9, 4.228e9, 8.242e9, 8.317e9, 8.442e9, 8.515e9,
# 16.56e9, 16.77e9, 17.00e9, 17.06e9, 33.71e9, 33.78e9, 34.07e9, 67.68e9, 67.89e9, 136.0e9
ORDER = ["hm3plus_n13199_s79k", "hm3plus_n26287_s79k", "hm3plus_n13199_s157k", "hm3plus_n13199_s315k",
         "hm3plus_n26287_s157k", "hm3plus_n53498_s79k", "hm3plus_n26287_s315k", "hm3plus_n13199_s629k",
         "hm3plus_n53498_s157k", "hm3plus_n107743_s79k", "hm3plus_n26287_s629k", "hm3plus_n53498_s315k",
         "hm3plus_n107743_s157k", "hm3plus_s79k", "hm3plus_n53498_s629k", "hm3plus_n107743_s315k", "hm3plus_s157k",
         "hm3plus_s315k", "hm3plus_n107743_s629k", "hm3plus_s629k"]


def study(tmp_path, monkeypatch, labels=("I10", "E78", "K57")):
    sets = tmp_path / "sets"
    sets.mkdir()
    (sets / "summary.json").write_text(json.dumps({"sets": {s: {"snps": n} for s, n in COUNTS.items()}}))
    ds = tmp_path / "ds"
    (ds / "hm3plus").mkdir(parents=True)
    (ds / "hm3plus" / "store.json").write_text(json.dumps({"labels": list(labels)}))
    for name, path in (("SETS_DIR", sets), ("DS", ds), ("D", tmp_path / "d"), ("R", tmp_path / "r")):
        monkeypatch.setattr(sr, name, str(path))
    monkeypatch.setattr(sr, "SMOKE_PEAK_GIB", 2.5)
    return ds


def test_the_cells_go_cheapest_first_by_people_times_snps_and_the_smoke_run_first(tmp_path, monkeypatch):
    study(tmp_path, monkeypatch)
    got = sr.runs()
    assert [c for c, _ in got[::3]] == ORDER and len(got) == 60
    assert [d for _, d in got[:3]] == ["I10", "E78", "K57"] and got[0] == sr.SMOKE
    assert all(sr.split(c) == (c.rsplit("_", 1)[0], c.rsplit("_", 1)[1]) for c in ORDER)
    with pytest.raises(ValueError, match="not a cell"):
        sr.split("hm3plus_n999_s79k")


@pytest.mark.skipif(not os.path.exists(f"{REAL}/data/reference/snp_lists/snp_ratio/summary.json"), reason="no SNP sets here")
def test_the_real_study_has_600_runs_and_its_set_sizes_are_the_lists(tmp_path):
    got = sr.runs()
    assert len(got) == 600 and len(set(got)) == 600 and got[0] == sr.SMOKE
    assert [c for c, _ in got[::30]] == ORDER
    assert {s: sr.set_size(s) for s in sr.SETS} == COUNTS == {s: len(sr.set_ids(s)) for s in sr.SETS}


@pytest.mark.skipif(not os.path.exists(f"{REAL}/runs/classic_deepgp_ladder/schedule.py"), reason="no ladder here")
def test_the_settings_are_the_ladders():
    tree = ast.parse(open(f"{REAL}/runs/classic_deepgp_ladder/schedule.py").read())
    ladder = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", None) == "ARGS")
    assert sr.ARGS == ladder


def test_the_memory_declared_is_the_smoke_peak_plus_the_lists_snps(tmp_path, monkeypatch):
    study(tmp_path, monkeypatch)                                       # a smoke peak of 2.5 GiB
    d = pathlib.Path(sr.lst("hm3plus_n13199_s79k", "I10"))
    d.mkdir(parents=True)
    (d / "build_log.json").write_text(json.dumps({"per_chrom": {"1": 300, "2": 200}}))
    assert sr.gib("hm3plus_n13199_s79k", "I10") == 3                   # 64 x (1.7 x 500 + 4.35 x 300) KiB = 0.13 GiB
    big = {str(c): 2500 for c in range(1, 23)}                         # a ladder-sized list, 55,000 SNPs
    (d / "build_log.json").write_text(json.dumps({"per_chrom": big}))
    assert sr.gib("hm3plus_n13199_s79k", "I10") == 11                  # 64 x (1.7 x 55,000 + 4.35 x 2,500) KiB = 6.37 GiB
    monkeypatch.setattr(sr, "SMOKE_PEAK_GIB", 2.6)
    assert sr.gib("hm3plus_n13199_s79k", "I10") == 11                  # 2.6 + 7.645 rounds up to 11 as well


def test_the_smoke_peak_was_measured():
    assert isinstance(sr.SMOKE_PEAK_GIB, float) and 0.5 < sr.SMOKE_PEAK_GIB < 8


# ---- collecting a finished run ----

def finished(tmp_path, monkeypatch, cell="hm3plus_n13199_s79k", disease="I10", n=400, snps=120):
    """A finished run as main_genome.py leaves it: results.json, preds_val.pkl, one checkpoint, TensorBoard events; with
    its list's build log, the rung's statistics link and the cell folder."""
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from sklearn.metrics import roc_auc_score
    ds = study(tmp_path, monkeypatch)
    rng = np.random.default_rng(1)
    y = (rng.random((n, 1)) < 0.2).astype(np.float32)
    p = np.clip(0.2 + 0.1 * y + 0.2 * rng.random((n, 1)), 0, 1).astype(np.float32)
    auc = roc_auc_score(y.ravel(), p.ravel())
    res, logs = pathlib.Path(sr.results_dir(cell, disease)), pathlib.Path(sr.logs_dir(cell, disease))
    (logs / "checkpoints").mkdir(parents=True)
    res.mkdir(parents=True)
    ck = logs / "checkpoints" / "epoch=1-step=600.ckpt"
    torch.save({"optimizer_states": [{"state": {0: {"exp_avg": torch.zeros(458000)}, 1: {"exp_avg": torch.zeros(209)}}}]}, ck)
    w = SummaryWriter(str(logs))
    for step, (a, loss) in zip((299, 599, 899), ((0.55, 0.7), (float(np.float32(auc)), 0.65), (0.56, 0.66))):
        w.add_scalar("val_auroc", a, step)
        w.add_scalar("val_loss", loss, step)
    w.close()
    with open(res / "preds_val.pkl", "wb") as f:
        pickle.dump((y, p), f)
    r = {"label": disease, "rd_mode": cell, "seed": 1, "val_auroc": float(auc), "best_val_auroc_logged": float(np.float32(auc)),
         "best_checkpoint": f"DeepGP/logs/DeepGP_snps_covs/{disease}/final_model/checkpoints/{ck.name}", "steps": 900,
         "epochs": 4, "snps": snps, "snps_per_chrom": [snps], "train_people": 13199, "train_cases": 1000, "val_people": n}
    (res / "results.json").write_text(json.dumps(r))
    b = pathlib.Path(sr.lst(cell, disease))
    b.mkdir(parents=True)
    (b / "build_log.json").write_text(json.dumps({
        "snps_tested": 79027, "snps_p_at_most_threshold": snps, "lead_snps": snps, "snps_turned_to_ref": 50,
        "selection": "p <= 0.05, clumped at r2 0.7 within 500 kb", "per_chrom": {"1": snps}, "snp_set": "s79k"}))
    stats = pathlib.Path(sr.D) / "datasets" / "stats" / "hm3plus_n13199"
    stats.mkdir(parents=True)
    (stats / "snp_stats_train_0123456789abcdef.npz").symlink_to(tmp_path / "somewhere.npz")
    (ds / cell).mkdir()
    return r, res, logs, stats


def test_collect_checks_a_run_and_writes_its_record_checks_and_tuning_predictions(tmp_path, monkeypatch):
    r, res, _, _ = finished(tmp_path, monkeypatch)
    out = sr.collect("hm3plus_n13199_s79k", "I10", 2100, 1234.56)
    rec = json.loads(pathlib.Path(sr.record("hm3plus_n13199_s79k", "I10")).read_text())
    assert rec == out and "best_checkpoint" not in rec and rec["val_auroc"] == r["val_auroc"]
    assert (rec["snps_entered"], rec["snps_used"], rec["trained_weights"], rec["fixed_fitted_numbers"]) == (79027, 120, 458209, 360)
    assert rec["selection"]["lead_snps"] == 120 and rec["snp_set"] == "s79k" and rec["checks"] == 3
    assert (rec["gpu_peak_mib"], rec["declared_gib"], rec["wall_s"]) == (2100, 3, 1234.6)
    rows = pd.read_csv(pathlib.Path(sr.R) / "hm3plus_n13199_s79k" / "I10.records.csv")
    assert list(rows.columns) == ["check", "step", "people_seen", "time_utc", "seconds_since_first_check", "tuning_loss",
                                  "tuning_auroc"]
    assert list(rows["step"]) == [300, 600, 900] and list(rows["people_seen"]) == [19200, 38400, 57600]
    assert np.allclose(rows["tuning_loss"], [0.7, 0.65, 0.66]) and abs(rows["tuning_auroc"][1] - r["val_auroc"]) < 1e-6
    sc = pathlib.Path(sr.scores("hm3plus_n13199_s79k", "I10"))
    for f in ("preds_val.pkl", "results.json"):                          # the ladder's format, in the cell folder
        assert (sc / f).read_bytes() == (res / f).read_bytes() and stat.S_IMODE(os.stat(sc / f).st_mode) == 0o600


@pytest.mark.parametrize("spoil, message", [
    ("preds", "the saved predictions give AUROC"),
    ("logged", "its check logged"),
    ("two_checkpoints", "2 checkpoints kept"),
    ("weights", "trained weights, not 458209"),
    ("snps", "the network read 121 SNPs"),
    ("other_set", "the network read 120 SNPs"),
    ("computed_stats", "the training statistics are not the ladder's"),
    ("peak", "a peak of 3073 MiB, over the 3 GiB declared"),
])
def test_collect_refuses_a_run_that_fails_a_check_and_records_nothing(tmp_path, monkeypatch, spoil, message):
    import torch
    r, res, logs, stats = finished(tmp_path, monkeypatch)
    if spoil == "preds":
        r["val_auroc"] += 1e-9
    elif spoil == "logged":
        r["best_val_auroc_logged"] = r["val_auroc"] + 2e-6
    elif spoil == "two_checkpoints":
        shutil.copy(logs / "checkpoints" / "epoch=1-step=600.ckpt", logs / "checkpoints" / "epoch=2-step=900.ckpt")
    elif spoil == "weights":
        torch.save({"optimizer_states": [{"state": {0: {"exp_avg": torch.zeros(458210)}}}]}, logs / "checkpoints" / "epoch=1-step=600.ckpt")
    elif spoil == "snps":
        r["snps"] = 121
    elif spoil == "peak":
        pass
    elif spoil == "other_set":
        b = pathlib.Path(sr.lst("hm3plus_n13199_s79k", "I10")) / "build_log.json"
        b.write_text(json.dumps({**json.loads(b.read_text()), "snp_set": "s157k"}))
    else:
        (stats / "snp_stats_train_fedcba9876543210.npz").write_bytes(b"recomputed")
    (res / "results.json").write_text(json.dumps(r))
    with pytest.raises(RuntimeError, match=message):
        sr.collect("hm3plus_n13199_s79k", "I10", 3073 if spoil == "peak" else 2100, 10.0)
    assert not os.path.exists(sr.record("hm3plus_n13199_s79k", "I10"))
    assert not os.path.exists(sr.scores("hm3plus_n13199_s79k", "I10"))


def test_a_run_refuses_a_list_whose_people_are_not_the_cells(tmp_path, monkeypatch):
    ds = study(tmp_path, monkeypatch)
    cell, people = ds / "hm3plus_n13199_s79k", tmp_path / "people"
    cell.mkdir()
    people.mkdir()
    b = pathlib.Path(sr.lst("hm3plus_n13199_s79k", "I10"))
    b.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (people / f"{split}.tsv").write_text("IID\n")
        (cell / f"samples_{split}.tsv").symlink_to(people / f"{split}.tsv")
        (b / f"samples_{split}.tsv").symlink_to(people / ("val.tsv" if split == "test" else f"{split}.tsv"))
    with pytest.raises(RuntimeError, match="samples_test.tsv is not the cell's"):
        sr.train("hm3plus_n13199_s79k", "I10")
    assert not os.path.exists(sr.work("hm3plus_n13199_s79k", "I10"))  # nothing started


def test_gpu_memory_is_read_for_the_process_only(monkeypatch):
    out = "123, 4000\n456, 2500\n456, 100\n"
    monkeypatch.setattr(sr.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert (sr.gpu_mib(456), sr.gpu_mib(123), sr.gpu_mib(789)) == (2500, 4000, 0)

    def hung(*a, **k):
        raise subprocess.TimeoutExpired(a[0], k["timeout"])
    monkeypatch.setattr(sr.subprocess, "run", hung)
    assert sr.gpu_mib(456) == 0                                        # a reading lost, the run goes on


# ---- inside the most pruned set, on the real GWAS and LD panel ----

@pytest.mark.skipif(not os.path.exists(f"{REAL}/data/reference/snp_lists/snp_ratio/s79k.txt"), reason="no SNP sets here")
def test_inside_the_most_pruned_set_the_rule_keeps_every_snp_at_p_005(tmp_path):
    """s79k was pruned at r2 0.031 within 500 kb on the same panel, so clumping at r2 0.7 removes nothing: the leads
    must be exactly the set's SNPs with p <= 0.05 in the rung's GWAS (E11, 13,199 people), each signed and listed."""
    sys.path.insert(0, bd.REPO)
    from genostore.store import GenoStore
    gs = GenoStore(bd.MAIN)
    var = {c: gs.variants(c) for c in map(str, gs.chroms)}
    ids = set(sr.set_ids("s79k"))
    log = bl.build_cell(str(tmp_path), "E11", "hm3plus_n13199", bd.MAIN, var, 8, snp_set=("s79k", ids))
    g = pd.read_csv(f"{bd.DATA}/pgi/gwas_sumstats/hm3plus_n13199/E11.sumstats.tsv.gz", sep="\t", usecols=["SNP", "P"])
    want = set(g[g["SNP"].isin(ids) & (g["P"] <= 0.05)]["SNP"])
    z = np.load(tmp_path / "E11" / "hm3plus_n13199_s79k" / "snps.npz")
    got = {i for c in var for i in np.asarray(var[c]["id"]).astype(str)[z[f"idx_{c}"]]}
    assert got == want and log["lead_snps"] == len(want) == log["snps_p_at_most_threshold"]
    assert log["snps_tested"] == len(ids) == 79027 and got <= ids
    assert not list((tmp_path / "clump").iterdir())


# ---- the reproduction gate (CLAUDE.md section 8), with a stand-in for the training ----

def stand_in_ladder(tmp_path, monkeypatch, recorded):
    """The ladder's list folder for hm3plus_n13199/I10, its tuning checks and its record, and its statistics cache."""
    from torch.utils.tensorboard import SummaryWriter
    study(tmp_path, monkeypatch)
    lad, lad_r = tmp_path / "ladder", tmp_path / "ladder_runs"
    src, people = lad / "datasets" / "I10" / "hm3plus_n13199", tmp_path / "people"
    src.mkdir(parents=True)
    people.mkdir()
    (src / "store.json").write_text(json.dumps({"store": "/main", "pos_mode": "pos", "labels": ["I10"], "covariates": [],
                                                "snps": "snps.npz", "stats_dir": str(lad / "elsewhere")}))
    np.savez(src / "snps.npz", idx_1=np.arange(3))
    per = {**{str(c): 2936 for c in range(1, 12)}, "12": 2683}            # 34,979 SNPs, the longest 2,936: 4.41 GiB
    (src / "build_log.json").write_text(json.dumps({"per_chrom": per}))
    for sp in ("train", "val", "test"):
        (people / f"{sp}.tsv").write_text("IID\n")
        (src / f"samples_{sp}.tsv").symlink_to(people / f"{sp}.tsv")
    stats = tmp_path / "ladder_stats" / "hm3plus_n13199"
    stats.mkdir(parents=True)
    (stats / "snp_stats_train_0123456789abcdef.npz").write_bytes(b"x")
    monkeypatch.setattr(bl, "LADDER_STATS", str(tmp_path / "ladder_stats"))
    w = SummaryWriter(str(lad / "work" / "hm3plus_n13199" / "I10" / "DeepGP" / "logs" / "DeepGP_snps_covs" / "I10" / "final_model"))
    for step, a in ((299, 0.648212), (599, 0.63559), (899, 0.65318)):
        w.add_scalar("val_auroc", a, step)
        w.add_scalar("val_loss", 1.1, step)
    w.close()
    (lad_r / "results").mkdir(parents=True)
    (lad_r / "results" / "hm3plus_n13199__I10.json").write_text(json.dumps({"val_auroc": recorded, "steps": 900, "snps": 34979}))
    monkeypatch.setattr(sr, "LADDER", str(lad))
    monkeypatch.setattr(sr, "LADDER_R", str(lad_r))
    return src


def stand_in_training(retrained, aurocs, extra_stats=False, peak=4800):
    from torch.utils.tensorboard import SummaryWriter

    def train(cell, disease, patience=None, data_dir=None, w=None):
        assert (cell, disease, patience) == ("hm3plus_n13199", "I10", None)
        assert (data_dir, w) == (f"{sr.D}/repro_n13199/datasets", f"{sr.D}/repro_n13199/work")
        d = pathlib.Path(data_dir) / "I10" / "hm3plus_n13199"
        stats = pathlib.Path(data_dir) / "stats" / "hm3plus_n13199"
        assert json.loads((d / "store.json").read_text())["stats_dir"] == str(stats)   # its own, linking the ladder's
        assert (stats / "snp_stats_train_0123456789abcdef.npz").is_symlink() and (d / "snps.npz").exists()
        if extra_stats:
            (stats / "snp_stats_train_fedcba9876543210.npz").write_bytes(b"recomputed")
        res = pathlib.Path(w) / "DeepGP/results/DeepGP_snps_covs/I10/final_model"
        res.mkdir(parents=True)
        (res / "results.json").write_text(json.dumps({"val_auroc": retrained, "steps": 900, "snps": 34979}))
        wr = SummaryWriter(str(pathlib.Path(w) / "DeepGP/logs/DeepGP_snps_covs/I10/final_model"))
        for step, a in zip((299, 599, 899), aurocs):
            wr.add_scalar("val_auroc", a, step)
            wr.add_scalar("val_loss", 1.1, step)
        wr.close()
        return peak, 2400.0
    return train


LADDER_CHECKS = (0.648212, 0.63559, 0.65318)


@pytest.mark.parametrize("retrained, aurocs, extra_stats, peak, passed, differs", [
    (0.6531796141842438, LADDER_CHECKS, False, 4800, True, None),           # bit for bit
    (0.6531796141842438 + 5e-7, LADDER_CHECKS, False, 4800, True, None),    # within 1e-6
    (0.6531796141842438 + 2e-6, (0.648212, 0.6356, 0.65318), False, 4800, False, 600),
    (0.6531796141842438, LADDER_CHECKS, True, 4800, False, None),           # statistics recomputed: not the ladder's
    (0.6531796141842438, LADDER_CHECKS, False, 8193, False, None),          # over the 8 GiB declared
])
def test_the_gate_compares_a_retrained_ladder_run_with_its_record(tmp_path, monkeypatch, capsys, retrained, aurocs,
                                                                   extra_stats, peak, passed, differs):
    src = stand_in_ladder(tmp_path, monkeypatch, 0.6531796141842438)
    before = sorted(os.listdir(src))
    monkeypatch.setattr(sr, "train", stand_in_training(retrained, aurocs, extra_stats, peak))
    assert sr.repro() is passed
    out = json.loads((pathlib.Path(sr.R) / "repro_n13199" / "results.json").read_text())
    assert (out["recorded"], out["retrained"], out["tolerance"]) == (0.6531796141842438, retrained, 1e-6)
    assert out["first_check_that_differs"] == differs and out["ladder_statistics"] is not extra_stats
    assert (out["gpu_peak_mib"], out["declared_gib"], out["steps"], out["ladder_steps"]) == (peak, 8, 900, 900)  # 2.5 + 1.2 x 4.41
    assert out["within_declared"] is (peak <= 8192)
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == out
    rows = pd.read_csv(pathlib.Path(sr.R) / "repro_n13199" / "checks.csv")
    assert list(rows["step"]) == [300, 600, 900] and np.allclose(rows["ladder_tuning_auroc"], LADDER_CHECKS)
    assert sorted(os.listdir(src)) == before                            # the ladder's folder untouched


# ---- the chain, with stand-ins for snp_ratio.py and the GPU queue ----

RUNS = [("hm3plus_n13199_s79k", "I10"), ("hm3plus_n13199_s79k", "E78"), ("hm3plus_n26287_s79k", "I10"),
        ("hm3plus_n26287_s79k", "E78"), ("hm3plus_n13199_s157k", "I10")]

FAKE = r'''
import json, os, sys, time
step, R, D = sys.argv[1], os.environ["R"], os.environ["D"]
RUNS = %r
def log(m):
    open(os.path.join(R, "order.log"), "a").write(m + "\n")
if step == "order":
    print("\n".join(f"{c} {d}" for c, d in RUNS))
elif step == "build":
    open(os.path.join(R, "builds.log"), "a").write("build\n")
    time.sleep(float(os.environ.get("BUILD_SLEEP", "0")))
    for c, d in RUNS:
        if os.environ.get("BUILD_FAIL") == f"{c}:{d}":
            sys.exit(2)
        b = os.path.join(D, "datasets", d, c)
        os.makedirs(b, exist_ok=True)
        open(os.path.join(b, "build_log.json"), "w").write("{}")
elif step == "gib":
    print(7 if sys.argv[2] == "repro" else 5)
elif step == "repro":
    log("repro")
    print('{"run": "hm3plus_n13199/I10", "recorded": 0.65, "retrained": 0.66}')
    sys.exit(int(os.environ.get("REPRO_EXIT", "0")))
elif step == "run":
    c, d = sys.argv[2:4]
    log(f"run {c}:{d} gpu={os.environ['CUDA_VISIBLE_DEVICES']}")
    if os.environ.get("FAIL") == f"{c}:{d}":
        sys.exit(3)
    os.makedirs(os.path.join(R, c), exist_ok=True)
    json.dump({"val_auroc": 0.6}, open(os.path.join(R, c, d + ".json"), "w"))
    print(f"done: tuning AUROC 0.6000 ({c})")
else:
    log(f"check {sys.argv[2]}:{sys.argv[3]}")
    print('{"run": "x", "problems": []}')
    sys.exit(int(os.environ.get("CHECK_EXIT", "0")))
''' % (RUNS,)

FAKE_QUEUE = r'''
take_gpu() { [ -e "$QSTOP" ] && return 1; GPU=$(( BASHPID % 5 )); export GPU; echo "take $1 $GPU $3 $4" >> "$R/queue.log"; return 0; }
release_gpu() { echo "release $GPU" >> "$R/queue.log"; unset GPU; return 0; }
'''


@pytest.fixture
def chain(tmp_path):
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    shutil.copy(HERE / "snp_ratio_chain.sh", code / "scripts" / "snp_ratio_chain.sh")
    (code / "scripts" / "snp_ratio.py").write_text(FAKE)
    (tmp_path / "QUEUE_READY").write_text(FAKE_QUEUE)
    R, D, DS = tmp_path / "runs", tmp_path / "data", tmp_path / "ds"
    for c in {c for c, _ in RUNS}:
        (DS / c).mkdir(parents=True)
        (DS / c / "build_log.json").write_text("{}")

    def go(workers=1, background=False, **env):
        e = {**os.environ, "R": str(R), "D": str(D), "DS": str(DS), "QREADY": str(tmp_path / "QUEUE_READY"),
             "PY": sys.executable, "WAIT": "0.2", "FREE_GB": "0", "DISK": str(tmp_path), "QSTOP": str(tmp_path / "STOP"), **env}
        cmd = ["bash", str(code / "scripts" / "snp_ratio_chain.sh"), str(workers)]
        if background:
            return subprocess.Popen(cmd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=120)
        order = (R / "order.log").read_text().splitlines() if (R / "order.log").exists() else []
        return p.returncode, order, (R / "chain.log").read_text().splitlines()
    return go, R, D, DS, tmp_path


def wait_for_file(path, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout and not path.exists():
        time.sleep(0.1)
    return path.exists()


def wait_for_line(path, text, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if path.exists() and text in path.read_text():
            return True
        time.sleep(0.1)
    return False


def test_one_worker_runs_the_smoke_run_and_its_checks_first_then_every_run_in_order(chain):
    go, R, D, _, _ = chain
    code, order, log = go(1)
    assert code == 0 and log[-1].startswith("exit 0 at ") and "chain done: all 5 runs collected" in log[-2]
    assert order[0] == "repro" and order[1].startswith("run hm3plus_n13199_s79k:I10 gpu=")       # the gate, then the smoke run
    assert order[2] == "check hm3plus_n13199_s79k:I10" and (R / "repro.done").exists()
    assert [o.split()[1] for o in order if o.startswith("run ")] == [f"{c}:{d}" for c, d in RUNS]
    assert sum(o.startswith("check") for o in order) == 1 and (R / "smoke.done").exists()
    assert any(l.endswith('reproduction passed: {"run": "hm3plus_n13199/I10", "recorded": 0.65, "retrained": 0.66}') for l in log)
    assert any(l.endswith('smoke run passed: {"run": "x", "problems": []}') for l in log)
    assert any("worker 1 hm3plus_n26287_s79k/E78 done: tuning AUROC 0.6000" in l for l in log)
    q = (R / "queue.log").read_text().splitlines()
    takes = [l.split() for l in q if l.startswith("take ")]
    assert len(takes) == 6 and all(t[1] == "snpratio_deepgp" and t[4] == "3" for t in takes)
    assert [t[3] for t in takes] == ["7"] + ["5"] * 5                   # each declares its own memory
    assert sum(l.startswith("release") for l in q) == 6 and wait_for_file(D / "lists.done")


def test_several_workers_run_each_once_and_a_relaunch_runs_nothing_more(chain):
    go, R, _, _, _ = chain
    code, order, _ = go(3)
    runs = [o.split()[1] for o in order if o.startswith("run ")]
    assert code == 0 and sorted(runs) == sorted(f"{c}:{d}" for c, d in RUNS) and runs[0] == "hm3plus_n13199_s79k:I10"
    code, order2, log = go(3)
    assert code == 0 and order2 == order and "chain done: all 5 runs collected" in log[-2]


def test_a_failed_run_stops_the_chain_and_a_relaunch_waits_for_failed_to_go(chain):
    go, R, _, _, _ = chain
    code, order, log = go(1, FAIL="hm3plus_n26287_s79k:I10")
    assert code == 1 and "FAILED hm3plus_n26287_s79k/I10" in (R / "FAILED").read_text()
    assert [o.split()[1] for o in order if o.startswith("run ")] == [f"{c}:{d}" for c, d in RUNS[:3]]
    assert "chain ended: 2 of 5 runs collected" in log[-2] and log[-1].startswith("exit 1 at ")
    code, _, log = go(1)
    assert code == 1 and "not started: remove FAILED first" in log[-2] and log[-1].startswith("exit 1 at ")
    (R / "FAILED").unlink()
    code, order, log = go(1)
    assert code == 0 and [o.split()[1] for o in order if o.startswith("run ")][3:] == [f"{c}:{d}" for c, d in RUNS[2:]]


def test_a_smoke_run_that_fails_its_checks_stops_everything_and_runs_again_on_relaunch(chain):
    go, R, _, _, _ = chain
    code, order, log = go(3, CHECK_EXIT="1")
    assert code == 1 and "FAILED the smoke checks of hm3plus_n13199_s79k/I10" in (R / "FAILED").read_text()
    assert [" ".join(o.split()[:2]) for o in order] == ["repro", "run hm3plus_n13199_s79k:I10", "check hm3plus_n13199_s79k:I10"]
    assert not (R / "smoke.done").exists() and (R / "queue.log").read_text().count("release") == 2
    (R / "FAILED").unlink()
    code, order, _ = go(3)                                               # its record exists, but not its checks
    runs = [o.split()[1] for o in order if o.startswith("run ")]
    assert code == 0 and runs[:2] == ["hm3plus_n13199_s79k:I10"] * 2 and len(runs) == 6


def test_a_failed_reproduction_starts_no_cell_and_runs_again_on_relaunch(chain):
    go, R, _, _, _ = chain
    code, order, log = go(3, REPRO_EXIT="1")
    failed = (R / "FAILED").read_text()
    assert code == 1 and order == ["repro"] and not (R / "repro.done").exists()
    assert "FAILED the reproduction of the ladder's run, so no cell starts" in failed and '"recorded": 0.65' in failed
    assert "chain ended: 0 of 5 runs collected" in log[-2] and (R / "queue.log").read_text().count("release") == 1
    (R / "FAILED").unlink()
    code, order, _ = go(3)
    assert code == 0 and order[:2] == ["repro", "repro"] and (R / "repro.done").exists()
    code, order2, _ = go(3)
    assert code == 0 and order2 == order                                 # passed once: not run again


def test_the_list_builder_outlives_a_stopped_chain_and_never_runs_twice(chain):
    go, R, D, _, _ = chain
    t0 = time.time()
    code, _, log = go(1, REPRO_EXIT="1", BUILD_SLEEP="8")
    assert code == 1 and log[-1].startswith("exit 1 at ") and time.time() - t0 < 6    # it did not wait for the lists
    assert not (D / "lists.done").exists()
    (R / "FAILED").unlink()
    code, _, _ = go(1, REPRO_EXIT="1")                                   # relaunched while the first builder works
    assert code == 1 and (R / "builds.log").read_text().splitlines() == ["build"]
    assert wait_for_file(D / "lists.done") and not (D / "lists.failed").exists()


def test_runs_wait_for_their_cell_folder(chain):
    go, R, _, DS, _ = chain
    (DS / "hm3plus_n13199_s79k" / "build_log.json").unlink()
    p = go(2, background=True)
    assert wait_for_line(R / "chain.log", "worker 1: hm3plus_n13199_s79k waits for its cell folder")
    assert (R / "order.log").read_text().splitlines() == ["repro"]     # the gate does not wait for the cells
    (DS / "hm3plus_n13199_s79k" / "build_log.json").write_text("{}")
    assert p.wait(timeout=60) == 0
    assert (R / "chain.log").read_text().count("waits for its cell folder") == 1


def test_a_failed_list_build_stops_the_chain(chain):
    go, R, _, _, _ = chain
    code, order, log = go(1, BUILD_FAIL="hm3plus_n13199_s79k:E78")
    assert code == 1 and "FAILED building the SNP lists" in (R / "FAILED").read_text()
    assert [o.split()[1] for o in order if o.startswith("run ")] == ["hm3plus_n13199_s79k:I10"]


def test_runs_wait_while_the_disk_is_short_and_stop_on_failed(chain):
    go, R, _, _, _ = chain
    p = go(1, background=True, FREE_GB="999999999")
    assert wait_for_line(R / "chain.log", "would keep under 999999998 GB free")
    assert not (R / "order.log").exists()
    (R / "FAILED").write_text("stopped by the test\n")
    assert p.wait(timeout=60) == 1


def test_a_stop_in_the_queue_ends_the_chain_cleanly(chain):
    go, R, _, _, tmp_path = chain
    (tmp_path / "STOP").write_text("")
    code, order, log = go(2)
    assert code == 1 and not order and any("no GPU taken for the reproduction (STOP in the queue)" in l for l in log)
    assert "chain ended: 0 of 5 runs collected" in log[-2] and not (R / "FAILED").exists()


# ---- on a GPU (the shared queue's card): skipped on the CPU ----

def _gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


LADDER_RUN = f"{REAL}/data/classic_deepgp_ladder/work/hm3plus_n13199/I10/DeepGP"


@pytest.mark.skipif(not _gpu() or not os.path.exists(LADDER_RUN), reason="needs a GPU and the ladder's runs")
def test_gpu_rescore_gives_back_a_ladder_runs_record():
    ckpt, = (pathlib.Path(LADDER_RUN) / "logs" / "DeepGP_snps_covs" / "I10" / "final_model" / "checkpoints").glob("*.ckpt")
    rec = json.loads((pathlib.Path(LADDER_RUN) / "results" / "DeepGP_snps_covs" / "I10" / "final_model" / "results.json").read_text())
    model, auc = sr.rescore(str(ckpt))
    assert abs(auc - rec["val_auroc"]) <= sr.TOL and sum(model.hparams.configs.enc_len_chr) == rec["snps"]
    print(f"ladder hm3plus_n13199/I10: recorded {rec['val_auroc']!r}, re-scored {auc!r}")


@pytest.mark.skipif(not _gpu() or not os.path.exists(f"{REAL}/data/reference/snp_lists/snp_ratio/s79k.txt"),
                    reason="needs a GPU and the SNP sets")
def test_gpu_a_short_smoke_run_trains_collects_and_passes_its_checks(tmp_path, monkeypatch, capsys):
    """The smoke cell's first disease through train, collect and check, cut to patience 1 (two checks): in a test
    folder, with a stand-in cell folder linking the cell's sample tables."""
    cell, disease = sr.SMOKE
    for name, path in (("D", tmp_path / "d"), ("R", tmp_path / "r"), ("DS", tmp_path / "ds")):
        monkeypatch.setattr(sr, name, str(path))
    c = tmp_path / "ds" / cell
    c.mkdir(parents=True)
    for split, rung in (("train", "hm3plus_n13199"), ("val", "hm3plus"), ("test", "hm3plus")):
        (c / f"samples_{split}.tsv").symlink_to(os.path.realpath(f"{REAL}/data/datasets/ard30/{rung}/samples_{split}.tsv"))
    sys.path.insert(0, bd.REPO)
    from genostore.store import GenoStore
    gs = GenoStore(bd.MAIN)
    var = {ch: gs.variants(ch) for ch in map(str, gs.chroms)}
    log = bl.build_cell(f"{sr.D}/datasets", disease, "hm3plus_n13199", bd.MAIN, var, 8, snp_set=("s79k", set(sr.set_ids("s79k"))))
    out = sr.collect(cell, disease, *sr.train(cell, disease, patience=1))
    assert out["steps"] >= 600 and out["snps_used"] == log["lead_snps"] and out["trained_weights"] == sr.WEIGHTS
    assert sr.check(cell, disease)
    print(capsys.readouterr().out.strip().splitlines()[-1])
    print(json.dumps({k: out[k] for k in ("snps_used", "steps", "checks", "gpu_peak_mib", "declared_gib", "wall_s")}))
