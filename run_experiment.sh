#!/bin/bash
# Runs every method at every communication reliability, several settings at the same time.
# Start the vLLM server first, then call this.
#
#   bash run_experiment.sh pilot        20 missions at q = 0.2, 0.4, 1
#   bash run_experiment.sh full         100 missions at q = 0, 0.2, 0.4, 0.6, 0.8, 1
#   bash run_experiment.sh paper        the final test of the paper: 10 UAVs, 20 rounds of work, the 100 missions of seeds_final.txt, all six q.
#                                       Needs the fine-tuned model on the server as well; see README.md
#   bash run_experiment.sh nollm-full   only the two planners that need no LLM (no GPU); nollm-pilot likewise
#
# WORK (default 10): rounds of on-site work a task takes. Finished work leaves no visible trace, so a UAV that was not told
#   does the job again. WORK=0 is the earlier rule (arriving is enough, and an arriving UAV sees whether the task is done).
#
# UAVS (default 5): size of the team. The setup in which knowing what teammates did matters most is 10 UAVs with 20 rounds of work:
#      UAVS=10 WORK=20 bash run_experiment.sh pilot
#   SPARTAN's in-flight questions need coverage_examples_<WORK>.json, and the statistical control coverage_model_<WORK>.json.
#   Those for WORK=20 were made with 10 UAVs, those for WORK=10 with 5.
#
# How much runs at once: JOBS settings (method and q) x PARALLEL missions each. Default 4 x 12 = 48 missions. The planner's search
#   is limited by a count of steps, not by time, so a busy machine makes runs slower but does not change the plans. Raise JOBS
#   or PARALLEL if the GPU is not busy; lower them if the log shows LLM timeouts.
#
# Results go to a "results" folder NEXT TO this repository; set RESULTS to a full path to put them somewhere else.
# Other settings (environment variables): SEEDS (file), COMPLETIONS (instant|learned), OUTAGE_ROUNDS, BRIEF, METHODS, QS, RUNS,
#   COVER (in-flight question: examples|timeline|v1).
# spartan_ft and spartan_during_ft: SPARTAN with the fine-tuned model for the in-flight question (served as COVER_MODEL, default "cover"),
#   "covered" from FT_CHANCE percent up (default 90).
# Controls that are not in the default METHODS: spartan_oracle and spartan_during_oracle are spartan and spartan_during with
#   every in-flight coverage question answered correctly. spartan_oracle still needs the LLM to read the brief;
#   spartan_during_oracle needs no LLM.
#   spartan_stats and spartan_during_stats: a statistical model answers instead (WORK=20 only), "covered" from STATS_CHANCE percent up
#   (default 90). spartan_during_rule: always "not covered", without the brief. Both spartan_during_ versions need no LLM.
# Safe to stop and restart: finished missions are skipped, so running the same command again runs only what is missing.
set -u
cd "$(dirname "$0")" || exit 1      # works from any folder
MODE=${1:-pilot}
if [ "$MODE" = paper ]; then
  WORK=${WORK:-20}; UAVS=${UAVS:-10}; SEEDS=${SEEDS:-seeds_final.txt}
  METHODS=${METHODS:-"htn spartan_ft spartan_during_ft spartan_pre spartan spartan_during spartan_during_rule spartan_during_oracle llm"}
fi
WORK=${WORK:-10}
UAVS=${UAVS:-5}
STATS_CHANCE=${STATS_CHANCE:-90}
FT_CHANCE=${FT_CHANCE:-90}
JOBS=${JOBS:-4}
PARALLEL=${PARALLEL:-12}
OUTAGE_ROUNDS=${OUTAGE_ROUNDS:-20}
BRIEF=${BRIEF:-sites}
COMPLETIONS=${COMPLETIONS:-learned}
SEEDS=${SEEDS:-seeds_work.txt}
if [ "$WORK" -gt 0 ]; then COVER=${COVER:-examples}; else COVER=${COVER:-timeline}; fi
METHODS=${METHODS:-"spartan spartan_rule spartan_pre spartan_during htn htn_oracle llm"}
case "$MODE" in
  nollm-*) METHODS="htn htn_oracle"; MODE=${MODE#nollm-} ;;
esac
case "$MODE" in
  pilot) QS=${QS:-"0.2 0.4 1.0"}; RUNS=${RUNS:-20} ;;
  full|paper)  QS=${QS:-"0.4 0.2 0.6 0.0 0.8 1.0"}; RUNS=${RUNS:-100} ;;
  *) echo "usage: bash run_experiment.sh pilot|full|paper|nollm-pilot|nollm-full"; exit 2 ;;
esac
[ -f "$SEEDS" ] || { echo "seed file $SEEDS not found in $(pwd)"; exit 2; }
RESULTS=${RESULTS:-$(cd .. && pwd)/results/bursty_${MODE}_${COMPLETIONS}_work$WORK$([ "$UAVS" -eq 5 ] || echo "_uavs$UAVS")}
export LOG_DIR=$RESULTS
echo "Results folder: $RESULTS   ($JOBS settings at once, $PARALLEL missions each)"
mkdir -p "$RESULTS"
URL=${LLM_BASE_URL:-http://localhost:8000/v1}

remaining() { python3 analyze_results.py --remaining "$1" "$2" "$RUNS" "$SEEDS" "$RESULTS/summary_log.csv" "$RESULTS/todo_$1_q$2.txt"; }

run_setting() {      # method, q
  local m=$1 q=$2 llm=1 flags n left todo="$RESULTS/todo_$1_q$2.txt"
  case "$m" in
    htn)            flags="--planner htn"; llm=0 ;;
    htn_oracle)     flags="--planner htn --type-prior oracle"; llm=0 ;;
    llm)            flags="--planner llm" ;;
    spartan)        flags="--planner hybrid --llm-stages both --cover-prompt $COVER" ;;
    spartan_ft)     flags="--planner hybrid --llm-stages both --cover-prompt finetuned --cover-min-chance $FT_CHANCE" ;;
    spartan_during_ft) flags="--planner hybrid --llm-stages during --cover-prompt finetuned --cover-min-chance $FT_CHANCE" ;;
    spartan_rule)   flags="--planner hybrid --llm-stages both --cover-prompt never" ;;
    spartan_oracle) flags="--planner hybrid --llm-stages both --cover-prompt oracle" ;;
    spartan_during_oracle) flags="--planner hybrid --llm-stages during --cover-prompt oracle"; llm=0 ;;
    spartan_stats)  flags="--planner hybrid --llm-stages both --cover-prompt stats --cover-min-chance $STATS_CHANCE" ;;
    spartan_during_rule)  flags="--planner hybrid --llm-stages during --cover-prompt never"; llm=0 ;;
    spartan_during_stats) flags="--planner hybrid --llm-stages during --cover-prompt stats --cover-min-chance $STATS_CHANCE"; llm=0 ;;
    spartan_pre)    flags="--planner hybrid --llm-stages pre" ;;
    spartan_during) flags="--planner hybrid --llm-stages during --cover-prompt $COVER" ;;
    *) echo "unknown method $m"; return ;;
  esac
  n=$(remaining "$m" "$q")
  if [ "$n" -eq 0 ]; then echo "== $m q=$q: done"; rm -f "$todo"; return; fi
  if [ $llm -eq 1 ] && ! curl -sf -m 20 -H "Authorization: Bearer ${NVIDIA_API_KEY:-EMPTY}" "$URL/models" > /dev/null; then
    echo "== $m q=$q: SKIPPED, no LLM server at $URL"; return
  fi
  echo "== $m q=$q: $n missions started $(date +%H:%M)"
  # --parallel must stay above 1: that selects the headless batch mode
  python3 main.py $flags --channel bursty --outage-rounds "$OUTAGE_ROUNDS" --comms-quality "$q" --brief "$BRIEF" \
    --completion-knowledge "$COMPLETIONS" --work-rounds "$WORK" --num-agents "$UAVS" --seed-file "$todo" --parallel "$PARALLEL" > "$RESULTS/log_${m}_q$q.txt" 2>&1
  left=$(remaining "$m" "$q")
  if [ "$left" -eq 0 ]; then rm -f "$todo"; echo "== $m q=$q: finished $(date +%H:%M)"
  else echo "== $m q=$q: $left missions did not finish; see $RESULTS/log_${m}_q$q.txt"; fi
}

for q in $QS; do
  for m in $METHODS; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
    run_setting "$m" "$q" &
    sleep 1
  done
done
wait

missing=0
for q in $QS; do for m in $METHODS; do n=$(remaining "$m" "$q"); missing=$((missing + n)); [ "$n" -eq 0 ] && rm -f "$RESULTS/todo_${m}_q$q.txt"; done; done
[ $missing -gt 0 ] && echo "INCOMPLETE: $missing missions missing. Run the same command again to fill them in."
python3 analyze_results.py "$RESULTS/summary_log.csv" | tee "$RESULTS/analysis.txt"
