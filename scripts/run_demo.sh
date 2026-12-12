#!/usr/bin/env bash
# Run the 8-step demo, save its log, and check its numbers against the reference run.
#   scripts/run_demo.sh            full demo (about 1 minute)
#   scripts/run_demo.sh --quick    smaller loads (numbers will differ from the reference)
#   scripts/run_demo.sh --video    also rebuild demo/out/demo_video.mp4 (needs Pillow, imageio)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
export MPLBACKEND=Agg
ARGS=(); VIDEO=0
for a in "$@"; do [ "$a" = "--video" ] && VIDEO=1 || ARGS+=("$a"); done
mkdir -p "$ROOT/demo/out"
cd "$ROOT/demo"
"$PY" run_demo.py ${ARGS[@]+"${ARGS[@]}"} | tee out/demo_log.txt
echo
echo "Comparing out/results.json with results/reference/demo/results.json:"
"$PY" "$ROOT/scripts/compare_results.py" "$ROOT/results/reference/demo/results.json" out/results.json --rtol 1e-6 || true
if [ "$VIDEO" = 1 ]; then "$PY" make_video.py; echo "wrote demo/out/demo_video.mp4"; fi
