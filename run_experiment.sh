#!/bin/bash
# Runs every method at every communication reliability. Start the vLLM server first, then call this.
#
#   bash run_experiment.sh pilot        20 missions at q = 0, 0.4, 1
#   bash run_experiment.sh full         100 missions at q = 0, 0.2, 0.4, 0.6, 0.8, 1
#   bash run_experiment.sh during       does the during-mission LLM help? SPARTAN with and without it, 100 NEW missions
#                                       (seeds_during.txt) at q = 0.2, 0.4, 0.6; learned completions
#   bash run_experiment.sh nollm-full   only the two planners that need no LLM (no GPU); nollm-pilot likewise
#
# COMPLETIONS decides how a UAV finds out that a task is complete:
#   instant   every UAV knows at once, even with no communication (default; how the earlier results were made)
#   learned   only by being there or from a teammate's message
#   e.g.  COMPLETIONS=learned bash run_experiment.sh pilot      Each setting gets its own results folder.
#
# Results go to a "results" folder NEXT TO this repository (/home/jdmcfadd/results for /home/jdmcfadd/TUCLAR-Simulation).
# Set RESULTS to a full path to put them somewhere else.
#
# Other settings (environment variables): PARALLEL (missions at once), OUTAGE_ROUNDS, BRIEF, METHODS, RESULTS.
# Safe to stop and restart: missions already in the results are skipped, so running the same command again after a
# server crash runs only what is missing.
set -u
cd "$(dirname "$0")" || exit 1      # works from any folder
MODE=${1:-pilot}
PARALLEL=${PARALLEL:-20}
OUTAGE_ROUNDS=${OUTAGE_ROUNDS:-20}
BRIEF=${BRIEF:-sites}
SEEDS=seeds_100.txt
if [ "$MODE" = during ]; then COMPLETIONS=${COMPLETIONS:-learned}; METHODS=${METHODS:-"spartan spartan_pre"}; SEEDS=seeds_during.txt; fi
COMPLETIONS=${COMPLETIONS:-instant}
METHODS=${METHODS:-"htn htn_oracle llm spartan spartan_pre spartan_during"}
case "$MODE" in
  nollm-*) METHODS="htn htn_oracle"; MODE=${MODE#nollm-} ;;
esac
case "$MODE" in
  pilot) QS="0.0 0.4 1.0"; RUNS=20 ;;
  full)  QS="0.0 0.2 0.4 0.6 0.8 1.0"; RUNS=100 ;;
  during) QS="0.4 0.2 0.6"; RUNS=100 ;;
  *) echo "usage: bash run_experiment.sh pilot|full|during|nollm-pilot|nollm-full"; exit 2 ;;
esac
RESULTS=${RESULTS:-$(cd .. && pwd)/results/bursty_${MODE}_$COMPLETIONS}
export LOG_DIR=$RESULTS
echo "Results folder: $RESULTS"
mkdir -p "$RESULTS"
URL=${LLM_BASE_URL:-http://localhost:8000/v1}
missing=0

for q in $QS; do
  for m in $METHODS; do
    llm=1
    case "$m" in
      htn)            flags="--planner htn"; llm=0 ;;
      htn_oracle)     flags="--planner htn --type-prior oracle"; llm=0 ;;
      llm)            flags="--planner llm" ;;
      spartan)        flags="--planner hybrid --llm-stages both" ;;
      spartan_pre)    flags="--planner hybrid --llm-stages pre" ;;
      spartan_during) flags="--planner hybrid --llm-stages during" ;;
      *) echo "unknown method $m"; exit 2 ;;
    esac
    todo="$RESULTS/todo_${m}_q$q.txt"
    n=$(python3 analyze_results.py --remaining "$m" "$q" "$RUNS" "$SEEDS" "$RESULTS/summary_log.csv" "$todo")
    if [ "$n" -eq 0 ]; then echo "== $m q=$q: done"; rm -f "$todo"; continue; fi
    if [ $llm -eq 1 ] && ! curl -sf -m 20 -H "Authorization: Bearer ${NVIDIA_API_KEY:-EMPTY}" "$URL/models" > /dev/null; then
      echo "== $m q=$q: SKIPPED, no LLM server at $URL"; missing=$((missing + n)); continue
    fi
    echo "== $m q=$q: $n missions"
    # --parallel must stay above 1: that selects the headless batch mode
    python3 main.py $flags --channel bursty --outage-rounds "$OUTAGE_ROUNDS" --comms-quality "$q" --brief "$BRIEF" --completion-knowledge "$COMPLETIONS" \
      --seed-file "$todo" --parallel "$PARALLEL" 2>&1 | tail -n 4
    left=$(python3 analyze_results.py --remaining "$m" "$q" "$RUNS" "$SEEDS" "$RESULTS/summary_log.csv" "$todo")
    [ "$left" -eq 0 ] && rm -f "$todo" || echo "   $left missions did not finish"
    missing=$((missing + left))
  done
done
[ $missing -gt 0 ] && echo "INCOMPLETE: $missing missions missing. Run the same command again to fill them in."
python3 analyze_results.py "$RESULTS/summary_log.csv" | tee "$RESULTS/analysis.txt"
