#!/usr/bin/env bash
# Re-run the simulation experiments behind the report's tables and figures.
# Each script writes its JSON into sim/; this copies it to results/reproduced/
# and compares every number with the reference copy in results/reference/.
#
#   scripts/reproduce_results.sh            all experiments (see README for run times)
#   scripts/reproduce_results.sh E24 E29    only the named experiments
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
export LRFHSS_CODEBOOK=driver          # the Semtech reference driver's 384 hop sequences
export MPLBACKEND=Agg
ALL="E3 E23 E24 E26 E29 E31 E33 E34 E36 E40a E40b E44 E30 E35 E27 E18"

script_of() {
  case "$1" in
    E3)   echo "E3_separation_model E3_separation" ;;
    E23)  echo "E23_driver_main E23_driver_main" ;;
    E24)  echo "E24_jamming_matched E24_jamming_matched" ;;
    E26)  echo "E26_onset_tolerance E26_onset_tolerance" ;;
    E29)  echo "E29_shift_siblings E29_shift_siblings" ;;
    E31)  echo "E31_capture_sensitivity E31_capture_sensitivity" ;;
    E33)  echo "E33_single_radio_adversary E33_single_radio_adversary" ;;
    E34)  echo "E34_earlydrop_baseline E34_earlydrop_baseline" ;;
    E36)  echo "E36_poison_budget_matched E36_poison_budget_matched" ;;
    E40a) echo "E40a_fp_decompose E40a_fp_decompose" ;;
    E40b) echo "E40b_nms_baseline E40b_nms_baseline" ;;
    E44)  echo "E44_capture E44_capture_m8" ;;
    E30)  echo "E30_reproduce_fraire E30_reproduce_fraire_driver" ;;
    E35)  echo "E35_fraire_random_seq E35_fraire_random_seq" ;;
    E27)  echo "E27_codebook_crossover E27_codebook_crossover" ;;
    E18)  echo "E18_sigmaf_falsepos E18_sigmaf_falsepos" ;;
    *)    echo "unknown experiment '$1' (choose from: $ALL)" >&2; exit 2 ;;
  esac
}

mkdir -p "$ROOT/results/reproduced"
cd "$ROOT/sim"
status=0
for e in ${*:-$ALL}; do
  read -r s j <<< "$(script_of "$e")"
  cb=driver
  [ "$e" = E18 ] && cb=testbed      # E18 measures the fit on the cyclic-shift codebook (Section VII-G)
  echo "=== $e  (sim/$s.py, codebook=$cb)"
  t0=$(date +%s)
  if ! LRFHSS_CODEBOOK=$cb "$PY" "$s.py" > "$ROOT/results/reproduced/$s.log" 2>&1; then
    echo "    FAILED, see results/reproduced/$s.log"; status=1; continue
  fi
  cp "$j.json" "$ROOT/results/reproduced/$j.json"
  echo "    finished in $(( $(date +%s) - t0 )) s"
  "$PY" "$ROOT/scripts/compare_results.py" "$ROOT/results/reference/$j.json" \
        "$ROOT/results/reproduced/$j.json" || status=1
done
exit $status
