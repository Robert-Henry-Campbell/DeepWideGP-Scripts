"""synthetic_chain.sh with stand-ins for the runs, the GPU check and the shared GPU queue: the 34 runs in Robert's order
(one end-to-end run, then the longest first), each run's SNPs chosen before it asks for a card and its memory declared
(14 GiB while the GPU check is due), the other workers held until the first run is collected, each run once, aggregates
collected, a run or check that runs out of GPU memory sent back to the queue up to three times, a failure stopping
every worker, and a relaunch going on from where it stopped.  python -m pytest scripts/classic-deepgp-comparator/test_synthetic_chain.py -q"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
LONGEST_FIRST = ["realfirst_n6907904", "realfirst_n3453952", "realfirst_n1726976", "realfirst_n863488", "realfirst_n431744",
                 "realtrain_hm3plus", "realtrain_hm3plus_n107743", "realtrain_hm3plus_n53498", "realtrain_hm3plus_n26287",
                 "realtrain_hm3plus_n13199"]
LADDER = ["additive", "average_nonadditive", "highest_nonadditive"]
FIRST = "realtrain_hm3plus_n13199:additive"
ORDER = [FIRST] + [c for r in LONGEST_FIRST for c in (f"{r}:{t}" for t in LADDER + (
    ["dominance", "epistasis", "gxsex", "gxage"] if r == "realfirst_n1726976" else [])) if c != FIRST]


def gib(cell):                       # what the stand-in selection declares
    return 7 + len(cell.split(":")[0]) % 3

FAKE_RUN = r'''
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--dataset"); ap.add_argument("--trait"); ap.add_argument("--out"); ap.add_argument("--select_only", action="store_true")
a = ap.parse_args()
ds = os.path.basename(a.dataset)
if a.select_only:
    open(os.path.join(os.environ["R"], "order.log"), "a").write(f"select {ds}:{a.trait}\n")
    print("2026-11-30T00:00:00Z a note first")
    print("not a number" if os.environ.get("BAD_SELECT") == f"{ds}:{a.trait}" else 7 + len(ds) % 3)
    sys.exit(0)
open(os.path.join(os.environ["R"], "order.log"), "a").write(f"{ds}:{a.trait} gpu={os.environ['CUDA_VISIBLE_DEVICES']}\n")
if os.environ.get("FAIL") == f"{ds}:{a.trait}":
    sys.exit(3)
if os.environ.get("OOM", "").rsplit(":", 1)[0] == f"{ds}:{a.trait}":
    count = os.path.join(os.environ["R"], "oom_count")
    done = int(open(count).read()) if os.path.exists(count) else 0
    if done < int(os.environ["OOM"].rsplit(":", 1)[1]):
        open(count, "w").write(str(done + 1))
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 192.00 MiB.", file=sys.stderr)
        sys.exit(1)
res = os.path.join(a.out, "work", ds, a.trait, "DeepGP/results/DeepGP_snps_covs", a.trait, "final_model")
os.makedirs(res, exist_ok=True)
json.dump({"val_auroc": 0.61, "snps": 100, "steps": 600, "best_checkpoint": "x.ckpt"}, open(f"{res}/results.json", "w"))
open(f"{res}/records.csv", "w").write("check,step\n1,300\n2,600\n")
json.dump({"declared_gib": 7, "peak_reserved_gib": 4.1}, open(f"{res}/gpu_memory.json", "w"))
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
count = os.path.join(sys.argv[1], "check_oom_count")
done = int(open(count).read()) if os.path.exists(count) else 0
if done < int(os.environ.get("CHECK_OOM", "0")):
    open(count, "w").write(str(done + 1))
    print("torch.OutOfMemoryError: CUDA out of memory.")
    sys.exit(1)
sys.exit(int(os.environ.get("CHECK_EXIT", "0")))
'''

FAKE_QUEUE = r'''
take_gpu() { [ -e "$QSTOP" ] && return 1; GPU=$(( ${BASHPID} % 5 )); export GPU; echo "take $1 $GPU $3 $4" >> "$R/queue.log"; return 0; }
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
        lines = (R / "order.log").read_text().splitlines() if (R / "order.log").exists() else []
        order = [l for l in lines if not l.startswith("select ")]
        selects = [l.split()[1] for l in lines if l.startswith("select ")]
        go.selects = selects
        return p.returncode, order, (R / "chain.log").read_text().splitlines()
    return go, R, tmp_path


def test_one_worker_runs_the_check_then_all_34_runs_in_order(chain):
    go, R, _ = chain
    code, order, log = go(1)
    assert len(ORDER) == 34 and not any("13815808" in c for c in ORDER)
    assert code == 0 and log[-1].startswith("exit 0 at ") and "chain done: all 34 runs collected" in log[-2]
    assert order[0].startswith("check ") and [o.split()[0] for o in order[1:]] == ORDER
    assert go.selects == ORDER                                            # each run's SNPs, chosen before its card
    assert len(set(o.split()[1] for o in order)) == 1                     # the check ran on the first run's card
    assert sorted(os.listdir(R / "results")) == sorted(f"{c.replace(':', '__')}.json" for c in ORDER)
    r = json.loads((R / "results" / "realfirst_n1726976__gxage.json").read_text())
    assert "best_checkpoint" not in r and r["selection"]["lead_snps"] == 3 and r["synval"]["auroc"]["value"] == 0.6
    assert r["gpu_memory"] == {"declared_gib": 7, "peak_reserved_gib": 4.1}
    assert (R / "records" / "realtrain_hm3plus__additive.csv").read_text().startswith("check,step")
    q = (R / "queue.log").read_text().splitlines()
    takes = [l.split() for l in q if l.startswith("take deepgp")]
    assert len(takes) == 34 and sum(l.startswith("release") for l in q) == 34
    # each card asked for with the GiB its list declared (the last line of the selection) and the chain's CORES; the
    # first, which also runs the GPU check, with the check's 14
    assert [t[3:] for t in takes] == [["14", "5"]] + [[str(gib(c)), "5"] for c in ORDER[1:]]


def test_several_workers_run_each_once_and_a_relaunch_runs_nothing_more(chain):
    go, R, _ = chain
    code, order, _ = go(3)
    runs = [o.split()[0] for o in order if not o.startswith("check")]
    assert code == 0 and sorted(runs) == sorted(ORDER) and len(runs) == 34
    assert sum(o.startswith("check") for o in order) == 1
    assert order[0].startswith("check") and runs[0] == FIRST                 # the others waited for the first run
    code, order2, log = go(3)
    assert code == 0 and order2 == order and "chain done: all 34 runs collected" in log[-2]   # nothing re-run or re-checked


def test_a_failed_run_stops_the_chain_and_a_relaunch_goes_on_after_it(chain):
    go, R, _ = chain
    code, order, log = go(1, FAIL=ORDER[7])
    assert code == 1 and (R / "FAILED").exists() and f"FAILED {ORDER[7].replace(':', '/')}" in (R / "FAILED").read_text()
    assert [o.split()[0] for o in order[1:]] == ORDER[:8]                 # nothing after the failed run started
    assert len(os.listdir(R / "results")) == 7 and "chain ended: 7 of 34 runs collected" in log[-2]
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


def test_a_selection_that_gives_no_memory_figure_fails_before_taking_a_card(chain):
    go, R, _ = chain
    code, order, log = go(1, BAD_SELECT=ORDER[3])
    assert code == 1 and f"FAILED choosing the SNPs of {ORDER[3].replace(':', '/')}" in (R / "FAILED").read_text()
    assert [o.split()[0] for o in order[1:]] == ORDER[:3]
    assert sum(l.startswith("take deepgp") for l in (R / "queue.log").read_text().splitlines()) == 3


QUEUE = pathlib.Path("/mnt/sdg/robert/deepwidegp/runs/gpu_queue/queue.sh")
NVSMI = r'''#!/bin/bash
case "$*" in
  *query-compute-apps*) exit 0 ;;                                             # no compute process anywhere
  *query-gpu=index,uuid,memory.used,memory.total*) echo "0, GPU-aaaa, 0, 49140"; echo "1, GPU-bbbb, 0, 49140" ;;
esac
'''


@pytest.mark.skipif(not QUEUE.exists(), reason="the shared queue helper is not here")
def test_the_chain_runs_through_the_real_shared_queue(chain, tmp_path):
    """The shared helper itself (packing version), with two empty stand-in cards and no wait: every run gets a slot
    with its declared GiB and the chain's cores, and frees it."""
    go, R, _ = chain
    shutil.copy(QUEUE, tmp_path / "code" / "gpu_queue" / "queue.sh")
    (tmp_path / "nvsmi").write_text(NVSMI)
    (tmp_path / "nvsmi").chmod(0o755)
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "GO").write_text("")                                     # no WideDeepGP-snp chain to wait for
    code, order, log = go(2, NVSMI=str(tmp_path / "nvsmi"), QDIR=str(tmp_path / "q"), QUIET_S="0", REUSE_S="0", POLL="1")
    runs = [o.split() for o in order if not o.startswith("check")]
    assert code == 0 and sorted(r[0] for r in runs) == sorted(ORDER), log[-5:]
    assert {r[1] for r in runs} <= {"gpu=0", "gpu=1"}
    takes = sorted(l.split("deepgp takes GPU ")[1].split(" ", 1)[1] for l in log if "deepgp takes GPU " in l)
    assert takes == sorted(["(14 GiB, 5 cores)"] + [f"({gib(c)} GiB, 5 cores)" for c in ORDER[1:]])  # each run's own
    for f in (tmp_path / "q").glob("gpu*.s*.lock"):                           # every slot free again
        assert subprocess.run(["flock", "-n", "-s", str(f), "true"]).returncode == 0


def test_a_run_that_runs_out_of_gpu_memory_goes_back_to_the_queue(chain):
    go, R, _ = chain
    code, order, log = go(1, OOM=f"{ORDER[2]}:2")                           # twice, then it fits
    assert code == 0 and "chain done: all 34 runs collected" in log[-2]
    runs = [o.split()[0] for o in order if not o.startswith("check")]
    assert runs.count(ORDER[2]) == 3 and len(runs) == 36
    oom = [l for l in log if "ran out of GPU memory" in l]
    assert len(oom) == 2 and all(ORDER[2].replace(":", "/") in l and "back to the queue" in l for l in oom)
    takes = [l for l in (R / "queue.log").read_text().splitlines() if l.startswith("take deepgp")]
    assert len(takes) == 36 and not (R / "FAILED").exists()


def test_three_times_out_of_gpu_memory_fails_the_run(chain):
    go, R, _ = chain
    code, order, log = go(1, OOM=f"{ORDER[2]}:3")
    assert code == 1 and f"FAILED {ORDER[2].replace(':', '/')}" in (R / "FAILED").read_text()
    assert [o.split()[0] for o in order if not o.startswith("check")].count(ORDER[2]) == 3


def test_a_gpu_check_that_runs_out_of_gpu_memory_is_tried_again(chain):
    go, R, _ = chain
    code, order, log = go(2, CHECK_OOM="1")
    assert code == 0 and [o.split()[0] for o in order[:3]] == ["check", "check", FIRST]
    assert any("the GPU check ran out of GPU memory" in l for l in log)
    takes = [l.split() for l in (R / "queue.log").read_text().splitlines() if l.startswith("take deepgp")]
    assert takes[0][3] == takes[1][3] == "14"                                   # both tries declared the check's peak
