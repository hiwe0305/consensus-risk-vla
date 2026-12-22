#!/usr/bin/env bash
# VLABench full evaluation in one command: selftest -> sequential phases -> analysis -> results/.
#
#   cd <repository root>
#   setsid nohup bash tools/run_vlabench_full.sh > outputs/vlabench/full/runner.txt 2>&1 &
#   tail -f outputs/vlabench/full/runner.txt                         # done when "VLABENCH FULL DONE" appears
#
# Phases run one after another: for each track, one server at a time (~9 GB VRAM):
#   vanilla server (8700): vanilla  ->  DUAC server (8710): duac, fixed_8, fixed_10 (as in LIBERO/RoboCasa)  ->  AAC server (8720): aac
# Each phase runs CONC clients, stops its server at the end, and is retried (resume) up to RETRIES times if a job failed
# (a server failure never records an episode; the rerun redoes it).
# Settings (environment variables, defaults in brackets):
#   N [50] episodes per task (T2 insert_flower has only 10)   TRACKS ["T1 T2 T3 T4 T6"]   CONC [8] clients per phase
#   ARMS ["vanilla fixed_8 fixed_10 duac aac"]   RETRIES [2]   OUT [outputs/vlabench/full]
#   Ablation without xi (h = h_unc), same episodes, added to the same report:
#   ARMS="duac_noxi aac_noxi" TAG=_noxi setsid nohup bash tools/run_vlabench_full.sh > outputs/vlabench/full/runner_noxi.txt 2>&1 &
#   Control with the same h distribution as duac_noxi, chosen at random (after the duac_noxi runs):
#   ARMS="random_h" TAG=_rh setsid nohup bash tools/run_vlabench_full.sh > outputs/vlabench/full/runner_random_h.txt 2>&1 &
#   VLA_MODEL [pi05]: pi0 serves VLABench/pi0-primitive-10task (experiment X1) and checks it in every client
#   VIDEOS [1], STATE_BANK [1]: 0 strips --save-videos / --state-bank from every job; COPY_RESULTS [1]: 0 skips step 4
#   PORT_OFFSET [0] (100 -> servers on 88xx) and TAG [""] for a second pipeline in parallel, e.g.
#   TRACKS="T6 T4" CONC=6 PORT_OFFSET=100 TAG=_b setsid nohup bash tools/run_vlabench_full.sh > outputs/vlabench/full/runner_b.txt 2>&1 &
#   (jobs are locked per output dir, so two pipelines never run the same job)
# Re-running the same command resumes: finished episodes are skipped, an interrupted episode is redone.
# Stop: kill $(pgrep -u $USER -f "[r]un_vlabench|[e]val_vlabench|vlabench/[s]erve")
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
N=${N:-50}; TRACKS=${TRACKS:-"T1 T2 T3 T4 T6"}; CONC=${CONC:-8}; ARMS=${ARMS:-"vanilla fixed_8 fixed_10 duac aac"}
RETRIES=${RETRIES:-2}; OUT=${OUT:-outputs/vlabench/full}; PORT_OFFSET=${PORT_OFFSET:-0}; TAG=${TAG:-}
TASKS=${TASKS:-"add_condiment insert_flower select_book select_chemistry_tube select_drink select_fruit select_mahjong select_painting select_poker select_toy"}
mkdir -p "$OUT/logs" "$OUT/jobs"
echo "$(date '+%F %T') VLABench full: N=$N tracks=[$TRACKS] arms=[$ARMS] conc=$CONC out=$OUT"

# 1. checks (CPU, ~10 s)
.venv-vlabench/bin/python flowbased_aac/flowbased_aac/vlabench/selftest.py | grep -E "PASS|FAIL|ALL" || { echo "selftest failed"; exit 1; }

arm_args() {  # $1 arm, $2 track, $3 task
  case $1 in
    vanilla) echo "--port $((8700 + PORT_OFFSET)) --vanilla" ;;
    duac)    echo "--port $((8710 + PORT_OFFSET)) --state-bank --save-videos --video-episodes 2" ;;
    aac)     echo "--port $((8720 + PORT_OFFSET)) --aac-selector gaussian_bernoulli --state-bank --save-videos --video-episodes 2" ;;
    fixed_*) echo "--port $((8710 + PORT_OFFSET)) --fixed-horizon ${1#fixed_}" ;;
    duac_noxi) echo "--port $((8710 + PORT_OFFSET)) --no-xi --state-bank" ;;                      # ablation: h = h_unc
    aac_noxi)  echo "--port $((8720 + PORT_OFFSET)) --aac-selector gaussian_bernoulli --no-xi --state-bank" ;;
    # control: h ~ executed-h distribution of duac_noxi on the same track and task (needs those runs first)
    random_h)  echo "--port $((8710 + PORT_OFFSET)) --random-horizon-from $OUT/$2/${RANDOM_H_FROM:-duac_noxi}/$3/decisions.csv" ;;
    # chunk selection among the AAC server's 20 samples at fixed h (flowbased_aac/ccs.py): <select>_h<k>, e.g. ccs_h8, sample0_h8
    # P0 control: position rate limiter (1.4 cm/step = p99 of inside-chunk changes of sample0_h8), arm suffix _rl
    # cold sampling, ONE effective sample: sample 0 of an aac server with scaled initial noise (ports xx25 / xx26)
    cold50n1_h*) echo "--port $((8727 + PORT_OFFSET)) --select sample0 --noise-scale 0.5 --n-samples 1 --fixed-horizon ${1##*_h} --state-bank" ;;
    cold25_h*) echo "--port $((8723 + PORT_OFFSET)) --select sample0 --noise-scale 0.25 --fixed-horizon ${1##*_h} --state-bank" ;;
    cold75_h*) echo "--port $((8724 + PORT_OFFSET)) --select sample0 --noise-scale 0.75 --fixed-horizon ${1##*_h} --state-bank" ;;
    medoidn5_h*) echo "--port $((8728 + PORT_OFFSET)) --select medoid --n-samples 5 --fixed-horizon ${1##*_h} --state-bank" ;;
    medoidn3_h*) echo "--port $((8729 + PORT_OFFSET)) --select medoid --n-samples 3 --fixed-horizon ${1##*_h} --state-bank" ;;
    medoidn10_h*) echo "--port $((8730 + PORT_OFFSET)) --select medoid --n-samples 10 --fixed-horizon ${1##*_h} --state-bank" ;;
    medoidn40_h*) echo "--port $((8731 + PORT_OFFSET)) --select medoid --n-samples 40 --fixed-horizon ${1##*_h} --state-bank" ;;
    # medoid of 20 cold samples at s 0.25 / 0.75 (same servers as cold25 / cold75): T1, prospective test of the MBR-risk law
    cold25medoid_h*) echo "--port $((8723 + PORT_OFFSET)) --select medoid --noise-scale 0.25 --fixed-horizon ${1##*_h} --state-bank" ;;
    cold75medoid_h*) echo "--port $((8724 + PORT_OFFSET)) --select medoid --noise-scale 0.75 --fixed-horizon ${1##*_h} --state-bank" ;;
    # medoid of the 20 cold samples (s 0.5, same server as cold50): does consensus still pick the mode when noise is shrunk?
    cold50medoid_h*) echo "--port $((8725 + PORT_OFFSET)) --select medoid --noise-scale 0.5 --fixed-horizon ${1##*_h} --state-bank" ;;
    cold50_h*) echo "--port $((8725 + PORT_OFFSET)) --select sample0 --noise-scale 0.5 --fixed-horizon ${1##*_h} --state-bank" ;;
    cold0_h*)  echo "--port $((8726 + PORT_OFFSET)) --select sample0 --noise-scale 0.0 --fixed-horizon ${1##*_h} --state-bank" ;;
    # W1: medoid of the aac server's 20 samples with the rotation weight of d set to <mm/rad> / 1000 m/rad (paper: 0.05)
    # M2: the sample of rank k (0 = medoid) in the medoid's ordering of the aac server's 20 samples, e.g. rank17_h8
    # M3-B: sample 0 of an aac server with initial flow noise x s > 1 (port xx32, s = HOT_SCALE), e.g. hot150_h8
    hot*_h*) echo "--port $((8732 + PORT_OFFSET)) --select sample0 --noise-scale $HOT_SCALE --fixed-horizon ${1##*_h} --state-bank" ;;
    rank*_h*) k=${1%_h*}; echo "--port $((8720 + PORT_OFFSET)) --select rank --select-rank ${k#rank} --fixed-horizon ${1##*_h} --state-bank" ;;
    medoidw*_h*) w=${1%_h*}; w=${w#medoidw}; echo "--port $((8720 + PORT_OFFSET)) --select medoid --rot-weight $(awk "BEGIN{print $w/1000}") --fixed-horizon ${1##*_h} --state-bank" ;;
    *_h[0-9]*_rl)
               a=${1%_rl}; echo "--port $((8720 + PORT_OFFSET)) --select ${a%_h*} --fixed-horizon ${a##*_h} --smooth-pos-max 0.014 --state-bank --save-videos --video-episodes 2" ;;
    sample0_h*|ccs_h*|medoid_h*|egc_h*|xdc_h*|mcons_h*|keystone_h*|rejrand_h*|mean_h*|ampmedoid_h*|nmedoid_h*)
               echo "--port $((8720 + PORT_OFFSET)) --select ${1%_h*} --fixed-horizon ${1##*_h} --state-bank --save-videos --video-episodes 2" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}
server_of() { case $1 in vanilla) echo vanilla ;; hot*_h*) echo hot ;; cold50medoid_*) echo cold50 ;; cold25medoid_*) echo cold25 ;; cold75medoid_*) echo cold75 ;;
  cold50n1_*|cold25_*|cold75_*|cold50_*|cold0_*|medoidn5_*|medoidn3_*|medoidn10_*|medoidn40_*) echo "${1%_h*}" ;;
  aac|aac_*|*_h[0-9]*) echo aac ;; *) echo duac ;; esac; }

# hot arms (M3-B): one noise scale per run, from the arm name hot<100 s>_h<h> (e.g. hot150_h8 -> 1.5), for the xx32 server
hots=$(for a in $ARMS; do [[ $a == hot*_h* ]] && { s=${a%_h*}; echo "${s#hot}"; }; done | sort -u)
if [[ -n $hots ]]; then
  [[ $(echo "$hots" | wc -l) -eq 1 ]] || { echo "one hot noise scale per run, got: $hots" >&2; exit 2; }
  export HOT_SCALE=$(awk "BEGIN{print $hots/100}")
  awk "BEGIN{exit !($HOT_SCALE > 1)}" || { echo "hot arm needs a scale > 1, got $HOT_SCALE" >&2; exit 2; }
  echo "$(date '+%F %T') hot sampling: noise scale $HOT_SCALE (port $((8732 + ${PORT_OFFSET:-0})))"
fi

# 2. sequential phases: track x server
for tr in $TRACKS; do
  for srv in vanilla duac aac cold50 cold0 cold50n1 medoidn5 medoidn3 medoidn10 medoidn40 cold25 cold75 hot; do
    J="$OUT/jobs/${tr}_${srv}${TAG}.txt"
    { echo "# $tr, $srv server, generated $(date '+%F %T')"
      for t in $TASKS; do
        n=$N; [[ $tr == T2 && $t == insert_flower && $n -gt 10 ]] && n=10
        for a in $ARMS; do
          [[ $(server_of "$a") == "$srv" ]] || continue
          aa=$(arm_args "$a" "$tr" "$t")
          [[ ${VIDEOS:-1} == 0 ]] && aa=${aa/--save-videos --video-episodes 2/}      # cluster: no videos
          [[ ${STATE_BANK:-1} == 0 ]] && aa=${aa/--state-bank/}
          echo "--track $tr --tasks $t --episodes $n $aa --model ${VLA_MODEL:-pi05} --output-dir $OUT/$tr/$a/$t"
        done
      done; } > "$J"
    [[ $(grep -vc '^#' "$J") -eq 0 ]] && continue
    for attempt in $(seq 0 "$RETRIES"); do
      echo "$(date '+%F %T') PHASE $tr/$srv attempt $attempt: $(grep -vc '^#' "$J") jobs"
      bash tools/run_vlabench_jobs.sh "$J" "$OUT/logs" "$CONC" > "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt" 2>&1
      failed=$(grep -c "END rc=[1-9]" "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt")
      echo "$(date '+%F %T') PHASE $tr/$srv attempt $attempt done: $(grep -c 'END rc=0' "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt") ok, $failed failed"
      grep -q "died" "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt" && { echo "server died:"; tail -3 "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt"; }
      [[ $failed -eq 0 ]] && ! grep -q "died" "$OUT/logs/phase_${tr}_${srv}${TAG}_$attempt.txt" && break
      sleep 20
    done
  done
  # per-track analysis as soon as the track is done (partial report of all finished tracks)
  .venv-vlabench/bin/python analysis/vlabench_report.py "$OUT" --tracks $TRACKS > "$OUT/logs/report.log" 2>&1 \
    && echo "$(date '+%F %T') report updated -> $OUT/REPORT.md"
done

# 3. final analysis
.venv-vlabench/bin/python analysis/vlabench_report.py "$OUT" --tracks $TRACKS > "$OUT/logs/report.log" 2>&1 \
  && echo "$(date '+%F %T') report -> $OUT/REPORT.md" || { echo "report failed:"; tail -20 "$OUT/logs/report.log"; }

# 4. lightweight copy for sharing (CSV, json, report, figures; no state bank / videos / algo logs)
[[ ${COPY_RESULTS:-1} == 0 ]] && { echo "$(date '+%F %T') VLABENCH FULL DONE"; exit 0; }   # cluster: results are pulled by tools/cluster/sync_results.sh
DEST=${DEST:-results/vlabench/full}
mkdir -p "$DEST"
rsync -a --prune-empty-dirs --exclude="logs/***" --exclude="state_bank/***" --exclude="videos/***" --include="*/" \
  --include="episodes.csv" --include="decisions.csv" --include="summary.json" --include="args.json" --include="run_info.json" \
  --include="REPORT.md" --include="report.json" --include="*.png" --include="*.pdf" --include="jobs/*.txt" --exclude="*" "$OUT/" "$DEST/"
echo "$(date '+%F %T') results -> $DEST"
echo "$(date '+%F %T') VLABENCH FULL DONE"
