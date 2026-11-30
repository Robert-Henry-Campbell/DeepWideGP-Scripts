#!/bin/bash
# The frozen copy synthetic_chain.sh runs from, made from commits only: <R>/code_dwgp_<c>_scripts_<c>_umbrella_<c>/ with
# DeepWideGP/ (that commit), scripts/ (this folder at that Scripts commit), and synthetic-data/synthgp/ and
# gpu_queue/queue.sh (that umbrella commit). Prints the copy's folder; an existing copy is kept as it is.
#   bash freeze_synthetic.sh [<DeepWideGP commit> <Scripts commit> <umbrella commit>]    (default widening, widening, HEAD)
set -eu
P=/mnt/sdg/robert/deepwidegp
R=${R:-$P/runs/classic_deepgp_synthetic}
dw=$(git -C "$P/DeepWideGP" rev-parse --short "${1:-widening}")
sc=$(git -C "$P/DeepWideGP-Scripts" rev-parse --short "${2:-widening}")
um=$(git -C "$P" rev-parse --short "${3:-HEAD}")
C=$R/code_dwgp_${dw}_scripts_${sc}_umbrella_${um}
[ -e "$C" ] && { echo "$C"; exit 0; }
T=$C.partial
rm -rf "${T:?}"
mkdir -p "$T/DeepWideGP" "$T/scripts" "$T/synthetic-data" "$T/gpu_queue"
git -C "$P/DeepWideGP" archive "$dw" | tar -x -C "$T/DeepWideGP"
git -C "$P/DeepWideGP-Scripts" archive "$sc" scripts/classic-deepgp-comparator | tar -x --strip-components=2 -C "$T/scripts"
git -C "$P" archive "$um" synthetic-data/synthgp | tar -x --strip-components=1 -C "$T/synthetic-data"
git -C "$P" archive "$um" runs/gpu_queue/queue.sh | tar -x --strip-components=2 -C "$T/gpu_queue"
printf 'DeepWideGP %s\nDeepWideGP-Scripts %s\numbrella %s\n' "$(git -C "$P/DeepWideGP" rev-parse "$dw")" \
  "$(git -C "$P/DeepWideGP-Scripts" rev-parse "$sc")" "$(git -C "$P" rev-parse "$um")" > "$T/COMMITS"
mv "$T" "$C"
echo "$C"
