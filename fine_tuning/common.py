"""Shared by the fine-tuning scripts: the question's prompt, loading the logged questions, sampling, AUC."""
import ast
import csv
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
# The prompt itself, read from the planner's source (importing it would need the simulator's packages)
with open(os.path.join(HERE, "..", "hybrid_planner.py")) as _f:
    _C = {x.targets[0].id: ast.literal_eval(x.value) for x in ast.parse(_f.read()).body
          if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") in ("CASE_SYSTEM_PROMPT", "CASE_WORK")}


def system_prompt(row):
    return _C["CASE_SYSTEM_PROMPT"].format(work=_C["CASE_WORK"].format(rounds=row["work"]))      # the work time is in the prompt


def settings():
    with open(os.path.join(HERE, "settings.csv")) as f:
        return list(csv.DictReader(f))


def load(data, use):
    """Every logged question of the settings with this use ("train" or "held_out")."""
    out = []
    for s in settings():
        if s["use"] != use:
            continue
        for errors in ("0.2,0.2", "0.5,0.05"):
            for path in sorted(glob.glob(os.path.join(glob.escape(data), s["setting"], errors, "questions", "*.jsonl"))):
                with open(path) as f:
                    out += [dict(json.loads(line), q=s["q"], source=f"{s['setting']}err@{errors}", work=int(s["work_rounds"])) for line in f]
    out.sort(key=lambda r: (r["q"], r["source"], r["mission"], r["round"], r["drone"], r["target"]))
    return out


def pick(rows, n, seed):
    """n questions spread over missions: take them in turn from every mission."""
    rng, by = random.Random(seed), {}
    for r in rows:
        by.setdefault((r["q"], r["source"], r["mission"]), []).append(r)
    for v in by.values():
        rng.shuffle(v)
    keys, out = sorted(by), []
    while len(out) < n and keys:
        for k in rng.sample(keys, len(keys)):
            if by[k] and len(out) < n:
                out.append(by[k].pop())
        keys = [k for k in keys if by[k]]
    return out


def auc(p, y):
    import numpy as np
    p, y = np.asarray(p, float), np.asarray(y, bool)
    _, inv, c = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(c) - (c - 1) / 2)[inv]
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
