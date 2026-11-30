"""synthetic_run.py's wiring, on the CPU with stand-ins for what needs the data or a GPU: the list built first, main_genome
trained in the run's folder with the run's settings and synthgp's data module, a run with a record only scored, the
scorer given the synthetic layout, and each cohort's population-scale scores set against the floor.
python -m pytest scripts/classic-deepgp-comparator/test_synthetic_run.py -q"""
import importlib.util
import json
import os
import pathlib
import sys
import types

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("synthetic_run", HERE / "synthetic_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Store:
    chroms = [1, 2]

    def __init__(self, path):
        self.path = path

    def variants(self, c):
        return {"id": np.array([f"{c}_{i}" for i in range(3)])}


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """Stand-in modules for synthgp, genostore, main_genome and score_genome; returns what they were asked to do."""
    seen = {"trained": [], "scored": [], "evaluated": []}
    world = tmp_path / "world"
    src = world / "realfirst_n431744"
    src.mkdir(parents=True)
    (src / "store.json").write_text(json.dumps({"store": "/the/store", "synthetic": str(world), "labels": ["additive"]}))

    class DM:                                          # synthgp.hookup.SyntheticDataModule
        pass

    mg = types.ModuleType("main_genome")
    mg.SNPStoreDataModule = object
    mg.results_folder = lambda c: f"DeepGP/results/DeepGP_snps_covs/{c.label}/final_model"

    def train():
        seen["trained"].append({"cwd": os.getcwd(), "argv": list(sys.argv), "module": mg.SNPStoreDataModule})
        os.makedirs(mg.results_folder(types.SimpleNamespace(label=sys.argv[2])))
        with open(os.path.join(mg.results_folder(types.SimpleNamespace(label=sys.argv[2])), "results.json"), "w") as f:
            f.write("{}")
    mg.main = train

    sg = types.ModuleType("score_genome")
    def scheduler_value(path, name):                   # as score_genome's: the literal, read without running the file
        import ast
        for node in ast.parse(open(path).read()).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                return ast.literal_eval(node.value)
    sg.scheduler_value = scheduler_value
    sg.cell_configs = lambda rung, disease, ladder, args: types.SimpleNamespace(label=disease, rung=rung, ladder=ladder, args=args)

    def score_cell(rung, disease, a):
        seen["scored"].append((rung, disease, vars(a)))
        d = pathlib.Path(a.out) / rung / "scores" / "classic_deepgp" / a.experiment / disease
        d.mkdir(parents=True, exist_ok=True)
        for k, s in enumerate(["val", *a.cohort]):
            np.savez(d / f"{s}.npz", logits=np.full((4, 1), 1.0), logit_population=np.full((4, 1), float(k)))
    sg.score_cell = score_cell

    def score_all(world_dir, cohort, z, names):
        seen["evaluated"].append((world_dir, cohort, z.dtype, z.ravel().tolist(), names))
        return {names[0]: {"auroc": {"value": 0.7}, "auroc_minus_floor": {"value": -0.1}}}

    mods = {"synthgp": types.ModuleType("synthgp"), "synthgp.evaluate": types.SimpleNamespace(score_all=score_all),
            "synthgp.hookup": types.SimpleNamespace(SyntheticDataModule=DM), "genostore": types.ModuleType("genostore"),
            "genostore.store": types.SimpleNamespace(GenoStore=Store), "main_genome": mg, "score_genome": sg}
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(
        empty_cache=lambda: None, max_memory_reserved=lambda: 3 * 2 ** 30, max_memory_allocated=lambda: 2 * 2 ** 30)))
    sr = load()
    cells = []

    def cell(out, trait, s, variants, threads):         # the list's build log, as build_lists writes it
        cells.append((out, trait, s, sorted(variants), threads))
        d = pathlib.Path(out) / trait / pathlib.Path(s).name
        d.mkdir(parents=True, exist_ok=True)
        (d / "build_log.json").write_text(json.dumps({"per_chrom": {"1": 1000, "2": 3000}}))
        return {"lead_snps": 4000, "snps_p_at_most_threshold": 9000, "seconds": 1.0}
    monkeypatch.setattr(sr.bl, "synthetic_cell", cell)
    monkeypatch.setattr(sys, "argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    return sr, seen, cells, src, DM, mg


def test_a_new_run_builds_its_list_trains_in_its_folder_and_is_scored(fakes, tmp_path):
    sr, seen, cells, src, DM, mg = fakes
    sr.main(["--dataset", str(src), "--trait", "additive", "--out", "out/r2"])
    out = str(tmp_path / "out" / "r2")                                    # made absolute: the scorer rebuilds --data_dir
    assert cells == [(os.path.join(out, "datasets"), "additive", str(src), ["1", "2"], 8)]
    (t,) = seen["trained"]
    assert t["cwd"] == os.path.join(out, "work", "realfirst_n431744", "additive") and t["module"] is DM
    assert t["argv"] == ["main_genome.py", "--label", "additive", "--labels", "additive", "--rd_mode", "realfirst_n431744",
                         "--data_dir", os.path.join(out, "datasets"), *sr.ARGS]
    assert os.getcwd() == str(tmp_path)                                    # back where it started
    (rung, trait, a), = seen["scored"]
    assert (rung, trait) == ("realfirst_n431744", "additive")
    assert a == {"ladder": out, "out": str(src.parent), "experiment": "synthetic", "cohort": ["synval", "realval"],
                 "scheduler": os.path.abspath(sr.__file__), "held_out_dir": str(src), "device": "cuda",
                 "force": False, "check_only": False}
    # each cohort's population-scale logits (k = 1, 2 in the stand-in), as float64, against the world's floor
    assert seen["evaluated"] == [(str(src.parent), "synval", np.float64, [1.0] * 4, ["additive"]),
                                 (str(src.parent), "realval", np.float64, [2.0] * 4, ["additive"])]
    res = pathlib.Path(t["cwd"]) / "DeepGP/results/DeepGP_snps_covs/additive/final_model"
    for c in ("synval", "realval"):
        assert json.loads((res / f"synthetic_{c}.json").read_text())["auroc"]["value"] == 0.7
    assert json.loads((res / "gpu_memory.json").read_text()) == {"declared_gib": 3, "peak_reserved_gib": 3.0,
                                                                 "peak_allocated_gib": 2.0}


def test_a_run_with_a_record_is_only_scored_and_one_cut_short_starts_again(fakes, tmp_path):
    sr, seen, cells, src, DM, mg = fakes
    work = tmp_path / "out" / "work" / "realfirst_n431744" / "additive"
    res = work / "DeepGP/results/DeepGP_snps_covs/additive/final_model"
    res.mkdir(parents=True)
    (res / "results.json").write_text("{}")
    sr.main(["--dataset", str(src), "--trait", "additive", "--out", str(tmp_path / "out")])
    assert seen["trained"] == [] and len(seen["scored"]) == 1
    (res / "results.json").unlink()
    (work / "left_over").write_text("x")                                  # a run cut short: its folder is cleared
    sr.main(["--dataset", str(src), "--trait", "additive", "--out", str(tmp_path / "out")])
    assert len(seen["trained"]) == 1 and not (work / "left_over").exists()


def test_the_settings_are_the_papers_type_2_diabetes_ones_with_the_synthetic_rules():
    sr = load()
    args = list(sr.ARGS)
    assert "--balanced_batches" in args
    args.remove("--balanced_batches")
    a = dict(zip(args[::2], args[1::2]))
    assert {k: a[k] for k in ("--batch_size", "--d_model", "--e_layers", "--dropout", "--lr", "--n_heads", "--n_fcn",
                              "--l2", "--patience")} == {"--batch_size": "64", "--d_model": "32", "--e_layers": "1",
                                                         "--dropout": "0.2", "--lr": "7e-4", "--n_heads": "4",
                                                         "--n_fcn": "2", "--l2": "1e-4", "--patience": "10"}
    assert (a["--cov_dim"], a["--min_passes"], a["--seed"], a["--snp_stats"]) == ("2", "1", "1", "train")
    assert (a["--sparse_checks_after"], a["--sparse_check_every"]) == ("12000", "3000")       # Robert, 30 Nov 2026


def test_select_only_builds_the_list_and_prints_the_memory_to_declare_without_training(fakes, tmp_path, capsys):
    sr, seen, cells, src, DM, mg = fakes
    sr.main(["--dataset", str(src), "--trait", "additive", "--out", str(tmp_path / "out"), "--select_only", "--threads", "2"])
    assert len(cells) == 1 and cells[0][4] == 2
    assert seen["trained"] == [] and seen["scored"] == [] and seen["evaluated"] == []
    assert capsys.readouterr().out.strip().splitlines()[-1] == "3"                # the last line, for the chain


def test_the_declared_memory_is_the_measured_model_with_room_to_spare():
    sr = load()
    # 64 x (1.7 x 4,000 + 4.35 x 3,000) KiB = 1.21 GiB; x 1.2 + 1 = 2.45 -> 3
    assert sr.declared_gib({"1": 1000, "2": 3000}) == 3
    def genome(total, largest):                       # 22 chromosomes: the largest, and the rest shared out
        return {"1": largest, **{str(c): (total - largest) // 21 for c in range(2, 23)}}
    # the real ladder's sizes: about 34,700 SNPs (largest chromosome about 3,000) measured 4.7 GB; 55,000 (4,800) about 8 GB
    assert sr.declared_gib(genome(34716, 3000)) == 7
    assert sr.declared_gib(genome(55000, 4800)) == 10
    # this ladder's largest list, 172,469 SNPs at 6,907,904 (largest chromosome about 15,200): 28 of a card's 48 GB
    assert sr.declared_gib(genome(172469, 15200)) == 28
