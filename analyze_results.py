"""Summary of a run_experiment.sh results folder.

    python3 analyze_results.py results/bursty_pilot/summary_log.csv

Durations and paired differences use the missions every method completed at that reliability; everything else uses all
missions. Intervals are 95%.
"""
import csv
import math
import os
import statistics as st
import sys

ORDER = ["htn", "htn_rule", "htn_oracle", "llm", "spartan_ft", "spartan_during_ft", "spartan", "spartan_rule", "spartan_stats", "spartan_oracle", "spartan_pre", "spartan_during",
         "spartan_during_rule", "spartan_during_stats", "spartan_during_oracle"]


def rows_of(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def remaining(method, q, runs, seed_file, summary, out):
    """Write the seeds this method still has to fly at this q; print how many."""
    with open(seed_file) as f:
        seeds = [x for x in (line.split("#")[0].strip() for line in f) if x][:int(runs)]
    done = {r["seed"] for r in rows_of(summary) if r.get("method") == method and float(r["comms_quality"]) == float(q)}
    todo = [s for s in seeds if s not in done]
    if todo:
        with open(out, "w") as f:
            f.write("\n".join(todo) + "\n")
    print(len(todo))


def num(r, c):
    try:
        return float(r[c])
    except (KeyError, ValueError, TypeError):
        return 0.0


def ci(v):
    if len(v) < 2:
        return "  n/a"
    t = 1.984 if len(v) >= 60 else 2.0 if len(v) >= 40 else 2.09 if len(v) >= 19 else 2.3
    return f"{st.mean(v):.1f}±{t * st.stdev(v) / math.sqrt(len(v)):.1f}"


def table(title, methods, qs, cell):
    print(f"\n{title}\n{'':22}" + "".join(f"{('q=' + q) if q != 'all' else 'all':>14}" for q in qs))
    for m in methods:
        print(f"{m:22}" + "".join(f"{cell(m, q):>14}" for q in qs))


def main(path):
    data = {}
    for r in rows_of(path):
        data[(r["method"], r["comms_quality"], r["seed"])] = r
    if not data:
        sys.exit(f"no rows in {path}")
    methods = [m for m in ORDER if any(k[0] == m for k in data)]
    levels = sorted({k[1] for k in data}, key=float)
    qs = levels + ["all"]
    pick = lambda m, q: [r for (mm, qq, _), r in data.items() if mm == m and q in (qq, "all")]
    common = {}
    for q in levels:
        ok = [{s for (m, qq, s), r in data.items() if m == mm and qq == q and r["success"] == "True"} for mm in methods]
        common[q] = set.intersection(*ok) if ok else set()
    pairs = lambda q: [(x, s) for x in levels if q in (x, "all") for s in common[x]]

    table("Missions flown (failed)", methods, qs,
          lambda m, q: f"{len(pick(m, q))} ({sum(r['success'] != 'True' for r in pick(m, q))})")
    print("\nBelow: missions completed by every method.")
    for col, name in (("tasks_done_round", "ALL TASKS COMPLETE"), ("num_rounds", "MISSION DURATION (until every UAV is home)")):
        if not any(r.get(col) for r in data.values()):
            continue
        table(f"{name}, rounds", methods, qs, lambda m, q: ci([num(data[(m, x, s)], col) for x, s in pairs(q)]))
        for base in ("htn", "llm"):
            if base in methods and len(methods) > 1:
                table(f"  paired difference from {base} (negative = faster)", [m for m in methods if m != base], qs,
                      lambda m, q: ci([num(data[(m, x, s)], col) - num(data[(base, x, s)], col) for x, s in pairs(q)]))
        stages = [m for m in ("spartan_rule", "spartan_stats", "spartan_oracle", "spartan_pre", "spartan_during") if m in methods]
        if "spartan" not in methods or not stages:
            continue
        table("  what each stage adds: SPARTAN minus the version without it", stages, qs,
              lambda m, q: ci([num(data[("spartan", x, s)], col) - num(data[(m, x, s)], col) for x, s in pairs(q)]))
        print("  (spartan_pre row: value of the during-mission stage; spartan_rule row: value of the LLM's answers over always "
              "answering 'not covered'; spartan_stats row: over a statistical model's answers; spartan_during row: value of the brief; spartan_oracle row: what wrong coverage answers cost)")

    mean = lambda m, q, f: st.mean([f(r) for r in pick(m, q)]) if pick(m, q) else float("nan")
    table("Missed deadlines per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'deadlines_missed')):.2f}")
    if any(num(r, "work_rounds") for r in data.values()):
        table("Work redone on finished tasks, UAV-rounds per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'redone_rounds')):.0f}")
    table("UAVs lost per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'drones_lost')):.2f}")
    table("LLM calls per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'num_llm_calls')):.1f}")
    table("Failed LLM calls per mission (timeouts, malformed)", methods, qs, lambda m, q: "%.2f" % mean(
        m, q, lambda r: num(r, "num_llm_calls") * (num(r, "timeout_rate") + num(r, "invalid_json_rate"))))
    table("Messages per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'messages_sent') or num(r, 'messages_attempted')):.1f}")
    table("Bits per mission", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'message_bits_sent')):.0f}")
    table("Share of time a UAV was connected", methods, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'connected_share')):.2f}")

    total = lambda m, q, c: sum(num(r, c) for r in pick(m, q))
    share = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"
    readers = [m for m in methods if total(m, "all", "type_total_1") and m != "htn_oracle"]
    if readers:
        table("BRIEF: task types right", readers, qs, lambda m, q: share(
            sum(total(m, q, f"type_right_{n}") for n in (1, 2, 3)), sum(total(m, q, f"type_total_{n}") for n in (1, 2, 3))))
        table("  same tasks if all were assumed to need one UAV", readers, qs, lambda m, q: share(
            total(m, q, "type_total_1"), sum(total(m, q, f"type_total_{n}") for n in (1, 2, 3))))
        for n, name in ((2, "Joint"), (3, "Sequential")):
            table(f"  {name} tasks recognized", readers, qs, lambda m, q: share(total(m, q, f"type_right_{n}"), total(m, q, f"type_total_{n}")))
    askers = [m for m in methods if total(m, "all", "cover_answers")]
    if askers:
        table("DURING MISSION: coverage answers right", askers, qs, lambda m, q: share(
            total(m, q, "cover_tp") + total(m, q, "cover_tn"), total(m, q, "cover_answers")))
        table("  what the planner assumed before asking, right", askers, qs, lambda m, q: share(
            total(m, q, "cover_assumed_right"), total(m, q, "cover_answers")))
        table("  covered tasks recognized", askers, qs, lambda m, q: share(
            total(m, q, "cover_tp"), total(m, q, "cover_tp") + total(m, q, "cover_fn")))
        table("  'covered' answers that were right", askers, qs, lambda m, q: share(
            total(m, q, "cover_tp"), total(m, q, "cover_tp") + total(m, q, "cover_fp")))
        table("  answers per mission", askers, qs, lambda m, q: f"{mean(m, q, lambda r: num(r, 'cover_answers')):.1f}")


if __name__ == "__main__":
    if len(sys.argv) == 8 and sys.argv[1] == "--remaining":
        remaining(*sys.argv[2:])
    elif len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        sys.exit(__doc__)
