"""synthetic_chain.sh with stand-ins for the runs, the GPU check and the shared GPU queue: the 37 runs in Robert's order,
nothing before the GPU check has passed, each run once, aggregates collected, a failure stopping every worker, and a
relaunch going on from where it stopped.  python -m pytest scripts/classic-deepgp-comparator/test_synthetic_chain.py -q"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
RUNGS = ["realtrain_hm3plus_n13199", "realtrain_hm3plus_n26287", "realtrain_hm3plus_n53498", "realtrain_hm3plus_n107743",
         "realtrain_hm3plus", "realfirst_n431744", "realfirst_n863488", "realfirst_n1726976", "realfirst_n3453952",
         "realfirst_n6907904", "realfirst_n13815808"]
LADDER = ["additive", "average_nonadditive", "highest_nonadditive"]
ORDER = [f"{r}:{t}" for r in RUNGS for t in LADDER + (["dominance", "epistasis", "gxsex", "gxage"] if r == "realfirst_n1726976" else [])]

FAKE_RUN = r'''
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dataset"); ap.add_argument("--trait"); ap.add_argument("--out")
a = ap.parse_args()
ds = os.path.basename(a.dataset)
open(os.path.join(os.environ["R"], "order.log"), "a").write(f"{ds}:{a.trait} gpu={os.environ['CUDA_VISIBLE_DEVICES']}\n")
if os.environ.get("FAIL") == f"{ds}:{a.trait}":
    sys.exit(3)
res = os.path.join(a.out, "work", ds, a.trait, "DeepGP/results/DeepGP_snps_covs", a.trait, "final_model")
os.makedirs(res, exist_ok=True)
json.dump({"val_auroc": 0.61, "snps": 100, "steps": 600, "best_checkpoint": "x.ckpt"}, open(f"{res}/results.json", "w"))
open(f"{res}/records.csv", "w").write("check,step\n1,300\n2,600\n")
for c in ("synval", "realval"):
    json.dump({"auroc": {"value": 0.6}}, open(f"{res}/synthetic_{c}.json", "w"))
b = os.path.join(a.out, "datasets", a.trait, ds)
os.makedirs(b, exist_ok=True)
json.dump({"snps_tested": 9, "snps_p_at_most_threshold": 5, "lead_snps": 3, "snps_turned_to_ref": 1, "selection": "rule",
           "seconds": 1}, open(f"{b}/build_log.json", "w"))
'''

FAKE_CHECK = r'''
import os, sys
open(os.path.join(sys.argv[1], "order.log"), "a").write(f"check gpu={os.environ['CUDA_VISIBLE_DEVICES']}\n")
sys.exit(int(os.environ.get("CHECK_EXIT", "0")))
'''

FAKE_QUEUE = r'''
take_gpu() { [ -e "$QSTOP" ] && return 1; GPU=$(( ${BASHPID} % 5 )); export GPU; echo "take $1 $GPU" >> "$R/queue.log"; return 0; }
release_gpu() { echo "release $GPU" >> "$R/queue.log"; unset GPU; return 0; }
'''


@pytest.fixture
def chain(tmp_path):
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    shutil.copy(HERE / "synthetic_chain.sh", code / "scripts" / "synthetic_chain.sh")
    (code / "scripts" / "synthetic_run.py").write_text(FAKE_RUN)
    (code / "scripts" / "gpu_check.py").write_text(FAKE_CHECK)
    (code / "gpu_queue").mkdir()
    (code / "gpu_queue" / "queue.sh").write_text(FAKE_QUEUE)
    R, D, W = tmp_path / "runs", tmp_path / "data", tmp_path / "world"

    def go(workers=1, **env):
        e = dict(os.environ, R=str(R), D=str(D), W=str(W), PY=sys.executable, CHECK_POLL="0.2",
                 QSTOP=str(tmp_path / "STOP"), **env)
        p = subprocess.run(["bash", str(code / "scripts" / "synthetic_chain.sh"), str(workers)], env=e,
                           capture_output=True, text=True, timeout=300)
        order = (R / "order.log").read_text().splitlines() if (R / "order.log").exists() else []
        return p.returncode, order, (R / "chain.log").read_text().splitlines()
    return go, R, tmp_path


def test_one_worker_runs_the_check_then_all_37_runs_in_order(chain):
    go, R, _ = chain
    code, order, log = go(1)
    assert code == 0 and log[-1].startswith("exit 0 at ") and "chain done: all 37 runs collected" in log[-2]
    assert order[0].startswith("check ") and [o.split()[0] for o in order[1:]] == ORDER
    assert len(set(o.split()[1] for o in order)) == 1                     # the check ran on the first run's card
    assert sorted(os.listdir(R / "results")) == sorted(f"{c.replace(':', '__')}.json" for c in ORDER)
    r = json.loads((R / "results" / "realfirst_n1726976__gxage.json").read_text())
    assert "best_checkpoint" not in r and r["selection"]["lead_snps"] == 3 and r["synval"]["auroc"]["value"] == 0.6
    assert (R / "records" / "realtrain_hm3plus__additive.csv").read_text().startswith("check,step")
    q = (R / "queue.log").read_text().splitlines()
    assert sum(l.startswith("take deepgp") for l in q) == 37 and sum(l.startswith("release") for l in q) == 37


def test_several_workers_run_each_once_and_a_relaunch_runs_nothing_more(chain):
    go, R, _ = chain
    code, order, _ = go(3)
    runs = [o.split()[0] for o in order if not o.startswith("check")]
    assert code == 0 and sorted(runs) == sorted(ORDER) and len(runs) == 37
    assert sum(o.startswith("check") for o in order) == 1
    code, order2, log = go(3)
    assert code == 0 and order2 == order and "chain done: all 37 runs collected" in log[-2]   # nothing re-run or re-checked


def test_a_failed_run_stops_the_chain_and_a_relaunch_goes_on_after_it(chain):
    go, R, _ = chain
    code, order, log = go(1, FAIL="realtrain_hm3plus_n53498:average_nonadditive")
    assert code == 1 and (R / "FAILED").exists() and "FAILED realtrain_hm3plus_n53498/average_nonadditive" in (R / "FAILED").read_text()
    assert [o.split()[0] for o in order[1:]] == ORDER[:8]                 # nothing after the failed run started
    assert len(os.listdir(R / "results")) == 7 and "chain ended: 7 of 37 runs collected" in log[-2]
    code, _, log = go(1)
    assert code == 1 and "not started: remove FAILED first" in log[-1]
    (R / "FAILED").unlink()
    code, order, _ = go(1)
    assert code == 0 and [o.split()[0] for o in order[9:]] == ORDER[7:]   # the failed run again, then the rest, no check
    assert sum(o.startswith("check") for o in order) == 1


def test_a_failed_gpu_check_starts_no_run(chain):
    go, R, _ = chain
    code, order, log = go(3, CHECK_EXIT="1")
    assert code == 1 and order == [order[0]] and order[0].startswith("check")
    assert "FAILED the GPU check" in (R / "FAILED").read_text() and not (R / "gpu_check.done").exists()
    assert not os.listdir(R / "results")


def test_a_stop_in_the_queue_ends_the_workers_without_failing_a_run(chain):
    go, R, tmp_path = chain
    (tmp_path / "STOP").write_text("")
    code, order, log = go(2)
    assert code == 1 and order == [] and not (R / "FAILED").exists()
    assert any("no GPU taken (STOP in the queue)" in l for l in log)
