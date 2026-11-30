#!/bin/bash
# Classic DeepGP on world r2's synthetic ladder (methods.md, "Synthetic ladder"; Robert, 30 Nov 2026): 34 runs, smallest
# rung first: the additive, average and high non-additive traits on the 10 rungs up to 6,907,904, and the four
# single-mechanism traits with the 1,726,976 rung. Workers share the list: a run is claimed, a collected run is skipped,
# an unfinished one starts again from nothing, and a failure writes FAILED, which stops every worker. A run first picks
# its SNPs (CPU, under a minute), then takes a card through the shared GPU queue (runs/gpu_queue/queue.sh), declaring
# its peak GPU memory (from its list) and CORES, and frees the card when it ends. The first card first runs
# gpu_check.py; the other workers start only once that has passed. Runs from a frozen copy made by freeze_synthetic.sh:
#   setsid nohup bash <R>/code_<...>/scripts/synthetic_chain.sh [workers] > /dev/null 2>&1 < /dev/null &
# Records in R (chain.log, logs/, results/, records/); lists and runs in D. After a failure: read the log FAILED names,
# remove FAILED, relaunch. touch runs/gpu_queue/STOP makes waiting workers give up (a running training goes on).
set -u
WORKERS=${1:-5}
CORES=${CORES:-5}                                # the main process and its 4 loader workers
HERE=$(cd "$(dirname "$0")" && pwd)
CODE=$(dirname "$HERE")                          # scripts/, DeepWideGP/, synthetic-data/, gpu_queue/
R=${R:-/mnt/sdg/robert/deepwidegp/runs/classic_deepgp_synthetic}
D=${D:-/mnt/sdg/robert/deepwidegp/data/classic_deepgp_synthetic/r2}
W=${W:-/mnt/sdg/robert/deepwidegp/data/synthetic/r2}
PY=${PY:-/home/robert/envs/widedeepgp/bin/python}
LOG=$R/chain.log
export DEEPWIDEGP_REPO=$CODE/DeepWideGP DEEPGP_REPO=$CODE/DeepWideGP PYTHONPATH=$CODE/synthetic-data \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
. "$CODE/gpu_queue/queue.sh"

CELLS=()
for r in realtrain_hm3plus_n13199 realtrain_hm3plus_n26287 realtrain_hm3plus_n53498 realtrain_hm3plus_n107743 \
         realtrain_hm3plus realfirst_n431744 realfirst_n863488 realfirst_n1726976 realfirst_n3453952 \
         realfirst_n6907904; do
  for t in additive average_nonadditive highest_nonadditive; do CELLS+=("$r:$t"); done
  if [ "$r" = realfirst_n1726976 ]; then for t in dominance epistasis gxsex gxage; do CELLS+=("$r:$t"); done; fi
done

note() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

collect() {   # collect <dataset> <trait>: the run's aggregates into R; fails if any is missing
  "$PY" - "$D/work/$1/$2/DeepGP/results/DeepGP_snps_covs/$2/final_model" "$D/datasets/$2/$1/build_log.json" \
      "$R/results/$1__$2.json" "$R/records/$1__$2.csv" <<'EOF'
import json, shutil, sys
res, build, out, rec = sys.argv[1:5]
r = json.load(open(f"{res}/results.json"))
r.pop("best_checkpoint", None)
b = json.load(open(build))
r["selection"] = {k: b[k] for k in ("snps_tested", "snps_p_at_most_threshold", "lead_snps", "snps_turned_to_ref", "selection")}
for c in ("synval", "realval"):
    r[c] = json.load(open(f"{res}/synthetic_{c}.json"))
r["gpu_memory"] = json.load(open(f"{res}/gpu_memory.json"))
shutil.copyfile(f"{res}/records.csv", rec)
json.dump(r, open(out + ".tmp", "w"), indent=1)
shutil.move(out + ".tmp", out)
print(f"tuning AUROC {r['val_auroc']:.4f}, synval {r['synval']['auroc']['value']:.4f}, realval "
      f"{r['realval']['auroc']['value']:.4f}; {r['snps']:,} SNPs, {r['steps']:,} steps")
EOF
}

worker() {
  local k=$1 cell ds t rl s
  for cell in "${CELLS[@]}"; do
    [ -f "$R/FAILED" ] && { note "worker $k stops: FAILED"; return 1; }
    ds=${cell%%:*}; t=${cell##*:}
    [ -f "$R/results/${ds}__$t.json" ] && continue
    mkdir "$R/claims/${ds}__$t" 2> /dev/null || continue
    rl=$R/logs/${ds}__$t.log
    gib=$("$PY" "$HERE/synthetic_run.py" --dataset "$W/$ds" --trait "$t" --out "$D" --select_only 2>> "$rl" | tee -a "$rl" | tail -n 1)
    if [[ ! $gib =~ ^[0-9]+$ ]]; then
      echo "worker $k FAILED choosing the SNPs of $ds/$t at $(date -u +%FT%TZ); see $rl" | tee -a "$R/FAILED" >> "$LOG"; return 1
    fi
    take_gpu deepgp "$LOG" "$gib" "$CORES" || { note "worker $k: no GPU taken (STOP in the queue)"; return 1; }
    if [ ! -f "$R/gpu_check.done" ]; then
      note "worker $k: GPU check on GPU $GPU"
      if CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/gpu_check.py" "$R" >> "$R/logs/gpu_check.log" 2>&1; then
        touch "$R/gpu_check.done"; note "GPU check passed (logs/gpu_check.log)"
      else
        echo "worker $k FAILED the GPU check at $(date -u +%FT%TZ); see $R/logs/gpu_check.log" | tee -a "$R/FAILED" >> "$LOG"
        release_gpu; return 1
      fi
    fi
    note "worker $k starts $ds/$t on GPU $GPU ($gib GiB declared)"
    CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/synthetic_run.py" --dataset "$W/$ds" --trait "$t" --out "$D" >> "$rl" 2>&1
    s=$?; echo "exit $s at $(date -u +%FT%TZ)" >> "$rl"
    release_gpu
    if [ $s -eq 0 ] && s=$(collect "$ds" "$t" 2>> "$rl"); then
      note "worker $k done $ds/$t: $s"
    else
      echo "worker $k FAILED $ds/$t at $(date -u +%FT%TZ); see $rl" | tee -a "$R/FAILED" >> "$LOG"; return 1
    fi
  done
  note "worker $k: nothing left to claim"
}

mkdir -p "$R/logs" "$R/results" "$R/records"
exec 9> "$R/.lock"
flock -n 9 || { echo "synthetic_chain.sh is already running" >&2; exit 0; }
[ -f "$R/FAILED" ] && { note "not started: remove FAILED first"; exit 1; }
rm -rf "${R:?}/claims"; mkdir "$R/claims"
note "chain start: ${#CELLS[@]} runs, $WORKERS workers, code $CODE"
worker 1 &
first=$!
until [ -f "$R/gpu_check.done" ] || [ -f "$R/FAILED" ] || ! kill -0 "$first" 2> /dev/null; do sleep "${CHECK_POLL:-60}"; done
if [ -f "$R/gpu_check.done" ]; then for k in $(seq 2 "$WORKERS"); do worker "$k" & done; fi
wait
n=$(ls "$R/results" | grep -c '\.json$')
if [ -f "$R/FAILED" ] || [ "$n" -lt ${#CELLS[@]} ]; then note "chain ended: $n of ${#CELLS[@]} runs collected"; s=1
else note "chain done: all ${#CELLS[@]} runs collected"; s=0; fi
echo "exit $s at $(date -u +%FT%TZ)" >> "$LOG"
exit $s
