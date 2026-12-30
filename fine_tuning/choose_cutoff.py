"""The cutoff: lowest mission time relative to the "never covered" rule, averaged over the held-out training settings.

    python3 fine_tuning/choose_cutoff.py FOLDER      (the folder of run_settings.sh cutoff)
"""
import csv
import os
import statistics as st
import sys

from common import settings


def times(name, method):
    with open(os.path.join(sys.argv[1], name, method, "summary_log.csv")) as f:
        return [float(r["tasks_done_round"] or 500) for r in csv.DictReader(f)]


names = [s["setting"] for s in settings() if s["use"] == "held_out"]
change = {}
for cutoff in ("65", "80", "90"):
    d = [100 * (st.mean(times(n, cutoff)) / st.mean(times(n, "never")) - 1) for n in names]
    change[cutoff] = st.mean(d)
    print(f"{cutoff}%: {st.mean(d):+.1f}% (±{2.2 * st.stdev(d) / len(d) ** .5:.1f}, {len(d)} settings)")
print("chosen:", min(change, key=change.get))
