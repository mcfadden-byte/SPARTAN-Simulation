#!/bin/bash
# Flies the training settings of settings.csv. Run from the simulator's Python environment.
#
#   bash fine_tuning/run_settings.sh questions FOLDER   logs the training questions with their true answers (no LLM, no GPU)
#   bash fine_tuning/run_settings.sh cutoff FOLDER      flies the held-out settings with the fine-tuned model at cutoffs 65, 80 and 90, and
#                                                       with the "never covered" rule; then: python3 fine_tuning/choose_cutoff.py FOLDER
#
# JOBS (default 4) settings run at once, with PARALLEL (default 14) missions each. Finished runs are skipped.
set -u
MODE=${1:-}; [ $# -eq 2 ] || { echo "usage: bash fine_tuning/run_settings.sh questions|cutoff FOLDER"; exit 2; }
mkdir -p "$2"; OUT=$(cd "$2" && pwd); cd "$(dirname "$0")/.." || exit 1
JOBS=${JOBS:-4}; PARALLEL=${PARALLEL:-14}

fly() {      # folder, first seed, missions, uavs, work, outage, q, area, mix, further flags
  local d=$1 first=$2 n=$3 uavs=$4 work=$5 outage=$6 q=$7 area=$8 mix=$9; shift 9
  [ -f "$d/done" ] && return
  rm -rf "$d"; mkdir -p "$d"; seq "$first" $((first + n - 1)) > "$d/seeds.txt"
  LOG_DIR=$d python3 main.py --planner hybrid --llm-stages during "$@" --channel bursty --outage-rounds "$outage" --comms-quality "$q" \
    --brief sites --completion-knowledge learned --work-rounds "$work" --num-agents "$uavs" --area "$area" --task-mix "$mix" \
    --seed-file "$d/seeds.txt" --parallel "$PARALLEL" > "$d/log.txt" 2>&1
  if [ "$(($(wc -l < "$d/summary_log.csv") - 1))" -eq "$n" ]; then touch "$d/done"; echo "finished $d"; else echo "INCOMPLETE $d, see log.txt there"; fi
}
queue() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 1; done; fly "$@" & }

while IFS=, read -r name use uavs work outage q area mix first n cut; do
  case "$MODE" in
    questions)      # each mission twice, with two kinds of imperfect answers, so that the questions come from realistic flights
      for e in 0.2,0.2 0.5,0.05; do
        queue "$OUT/$name/$e" "$first" "$n" "$uavs" "$work" "$outage" "$q" "$area" "$mix" --cover-prompt oracle --answer-errors "$e" --log-questions "$OUT/$name/$e/questions"
      done ;;
    cutoff)
      [ "$use" = held_out ] || continue
      queue "$OUT/$name/never" "$cut" 10 "$uavs" "$work" "$outage" "$q" "$area" "$mix" --cover-prompt never
      for c in 65 80 90; do queue "$OUT/$name/$c" "$cut" 10 "$uavs" "$work" "$outage" "$q" "$area" "$mix" --cover-prompt finetuned --cover-min-chance $c; done ;;
    *) echo "unknown mode $MODE"; exit 2 ;;
  esac
done < <(tail -n +2 fine_tuning/settings.csv)
wait
