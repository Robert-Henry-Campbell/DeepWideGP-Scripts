#!/bin/bash
# Classic DeepGP in the SNPs-per-person study (methods.md, "SNPs-per-person study"): 600 runs, cheapest cell first
# (snp_ratio.py order). The SNP lists are built in the background (CPU, 8 threads), in that order, by one builder at a
# time (a lock in D): it outlives a chain that stops early, and a relaunch leaves it running. First a gate
# (CLAUDE.md section 8): one ladder run, retrained with this code, must reproduce its recorded tuning AUROC within 1e-6
# (snp_ratio.py repro); if it does not, no cell starts and FAILED holds both values. Each run then waits for its
# cell folder (<DS>/<cell>/build_log.json) and its list, and for /mnt/sdg to keep 200 GB free; it then takes a card in
# the study's priority lane (sourced from QUEUE_READY) declaring its GPU memory and CORES, trains and is collected
# (snp_ratio.py run), and frees the card. The first run is the smoke run (hm3plus_n13199_s79k, I10), checked on its card
# (snp_ratio.py check); the other workers start only once it has passed. A failure writes FAILED, which stops every
# worker; a relaunch skips collected runs and starts unfinished ones from nothing, the smoke run too until its checks
# have passed. Runs from a frozen copy:
#   setsid nohup bash <frozen>/scripts/snp_ratio_chain.sh [workers] > /dev/null 2>&1 < /dev/null &
set -u
WORKERS=${1:-4}
CORES=${CORES:-3}                               # the main process and its 2 loader workers, as on the ladder
HERE=$(cd "$(dirname "$0")" && pwd)
CODE=$(dirname "$HERE")                         # DeepWideGP/ (50f0ae6) and scripts/
export R=${R:-/mnt/sdg/robert/deepwidegp/runs/snp_ratio/deepgp}
export D=${D:-/mnt/sdg/robert/deepwidegp/data/snp_ratio/deepgp}
DS=${DS:-/mnt/sdg/robert/deepwidegp/data/datasets/ard30}
QREADY=${QREADY:-/mnt/sdg/robert/deepwidegp/runs/snp_ratio/QUEUE_READY}
DISK=${DISK:-/mnt/sdg}
FREE_GB=${FREE_GB:-201}                         # 200 GB kept free, plus a run's writes (about 15 MB)
WAIT=${WAIT:-300}
PY=${PY:-/home/robert/envs/widedeepgp/bin/python}
LOG=$R/chain.log
export DEEPGP_REPO=$CODE/DeepWideGP OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077

note() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
fail() { echo "$* at $(date -u +%FT%TZ)" | tee -a "$R/FAILED" >> "$LOG"; }
free_gb() { df --output=avail -BG "$DISK" | tail -n 1 | tr -dc 0-9; }

wait_until() {   # wait_until <what> <test...>: true once the test passes; false on FAILED or failed lists
  local what=$1 said=0
  shift
  until "$@"; do
    [ -e "$R/FAILED" ] && return 1
    [ -e "$D/lists.failed" ] && { fail "FAILED building the SNP lists; see logs/lists.log"; return 1; }
    (( said )) || { note "$what"; said=1; }
    sleep "$WAIT"
  done
}
disk_ok() { [ "$(free_gb)" -ge "$FREE_GB" ]; }

gate() {   # the reproduction of a ladder run, once (repro.done); true when it has passed
  local gib s
  [ -f "$R/repro.done" ] && return 0
  gib=$("$PY" "$HERE/snp_ratio.py" gib repro 2>> "$R/logs/repro.log")
  [[ $gib =~ ^[0-9]+$ ]] || { fail "FAILED declaring the reproduction's memory; see logs/repro.log"; return 1; }
  wait_until "the reproduction waits: $DISK would keep under $((FREE_GB - 1)) GB free" disk_ok || return 1
  take_gpu snpratio_deepgp "$LOG" "$gib" "$CORES" || { note "no GPU taken for the reproduction (STOP in the queue)"; return 1; }
  note "reproduction of the ladder's hm3plus_n13199/I10 (all SNPs) on GPU $GPU ($gib GiB declared)"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/snp_ratio.py" repro >> "$R/logs/repro.log" 2>&1
  s=$?
  release_gpu
  if [ $s -eq 0 ]; then
    touch "$R/repro.done"
    note "reproduction passed: $(grep '^{"run"' "$R/logs/repro.log" | tail -n 1)"
    return 0
  fi
  fail "FAILED the reproduction of the ladder's run, so no cell starts: $(grep '^{"run"' "$R/logs/repro.log" | tail -n 1)"
  return 1
}

worker() {
  local k=$1 run cell d rl gib s
  for run in "${RUNS[@]}"; do
    [ -f "$R/FAILED" ] && { note "worker $k stops: FAILED"; return 1; }
    cell=${run% *}; d=${run#* }
    if [ -f "$R/$cell/$d.json" ] && { [ "$run" != "${RUNS[0]}" ] || [ -f "$R/smoke.done" ]; }; then continue; fi
    mkdir "$R/claims/${cell}__$d" 2> /dev/null || continue
    rl=$R/logs/${cell}__$d.log
    wait_until "worker $k: $cell waits for its cell folder" test -e "$DS/$cell/build_log.json" || return 1
    wait_until "worker $k: $cell/$d waits for its SNP list" test -e "$D/datasets/$d/$cell/build_log.json" || return 1
    gib=$("$PY" "$HERE/snp_ratio.py" gib "$cell" "$d" 2>> "$rl")
    [[ $gib =~ ^[0-9]+$ ]] || { fail "worker $k FAILED declaring the memory of $cell/$d; see $rl"; return 1; }
    wait_until "worker $k: $cell/$d waits: $DISK would keep under $((FREE_GB - 1)) GB free" disk_ok || return 1
    take_gpu snpratio_deepgp "$LOG" "$gib" "$CORES" || { note "worker $k: no GPU taken (STOP in the queue)"; return 1; }
    note "worker $k starts $cell/$d on GPU $GPU ($gib GiB declared)"
    CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/snp_ratio.py" run "$cell" "$d" >> "$rl" 2>&1
    s=$?
    echo "exit $s at $(date -u +%FT%TZ)" >> "$rl"
    if [ $s -eq 0 ] && [ "$run" = "${RUNS[0]}" ] && [ ! -f "$R/smoke.done" ]; then
      if CUDA_VISIBLE_DEVICES=$GPU "$PY" "$HERE/snp_ratio.py" check "$cell" "$d" >> "$R/logs/smoke.log" 2>&1; then
        touch "$R/smoke.done"
        note "smoke run passed: $(grep '^{"run"' "$R/logs/smoke.log" | tail -n 1)"
      else
        release_gpu
        fail "worker $k FAILED the smoke checks of $cell/$d; see logs/smoke.log"
        return 1
      fi
    fi
    release_gpu
    if [ $s -ne 0 ]; then fail "worker $k FAILED $cell/$d; see $rl"; return 1; fi
    note "worker $k $cell/$d $(grep '^done: ' "$rl" | tail -n 1)"
  done
  note "worker $k: nothing left to claim"
}

mkdir -p "$R/logs" "$D"
exec 9> "$R/.lock"
flock -n 9 || { echo "snp_ratio_chain.sh is already running" >&2; exit 0; }
if [ -f "$R/FAILED" ]; then note "not started: remove FAILED first"; echo "exit 1 at $(date -u +%FT%TZ)" >> "$LOG"; exit 1; fi
mapfile -t RUNS < <("$PY" "$HERE/snp_ratio.py" order 2>> "$R/logs/chain_stderr.log")
if [ ${#RUNS[@]} -eq 0 ]; then note "not started: no runs listed"; echo "exit 1 at $(date -u +%FT%TZ)" >> "$LOG"; exit 1; fi
rm -rf "${R:?}/claims"
mkdir "$R/claims"
note "chain start (pid $$): ${#RUNS[@]} runs, $WORKERS workers, code $CODE"
(
  flock -n 8 || exit 0                                   # a builder is already running
  rm -f "$D/lists.failed"
  "$PY" "$HERE/snp_ratio.py" build && touch "$D/lists.done" || touch "$D/lists.failed"
) 8> "$D/.build.lock" 9>&- >> "$R/logs/lists.log" 2>&1 &
pids=()
if wait_until "waits for $QREADY" test -e "$QREADY" && { . "$QREADY"; gate; }; then
  worker 1 &
  pids+=($!)
  until [ -f "$R/smoke.done" ] || [ -f "$R/FAILED" ] || ! kill -0 "${pids[0]}" 2> /dev/null; do sleep "$WAIT"; done
  if [ -f "$R/smoke.done" ]; then for k in $(seq 2 "$WORKERS"); do worker "$k" & pids+=($!); done; fi
fi
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"               # the workers; the list builder may go on alone
n=0
for run in "${RUNS[@]}"; do [ -f "$R/${run% *}/${run#* }.json" ] && n=$((n + 1)); done
if [ -f "$R/FAILED" ] || [ "$n" -lt ${#RUNS[@]} ]; then note "chain ended: $n of ${#RUNS[@]} runs collected"; s=1
else note "chain done: all ${#RUNS[@]} runs collected"; s=0; fi
echo "exit $s at $(date -u +%FT%TZ)" >> "$LOG"
exit $s
