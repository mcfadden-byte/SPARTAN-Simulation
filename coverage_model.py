"""Statistical control for the in-flight coverage question (--cover-prompt stats): a logistic regression, no LLM.

It answers the question the LLM gets, "is this target taken care of without me?", from the same text (HybridPlanner.case_text), so the
comparison with the LLM is about judgment and not about information. The weights are in coverage_model_<W>.json, W being the rounds of
on-site work. They were fitted on solved questions from simulated missions that no experiment uses; see the note in that file. A model
only fits the team size and work time it was fitted on.
"""
import json
import math
import os
import re

_models = {}


def model(work_rounds):
    if work_rounds not in _models:
        path = model_path(work_rounds)
        with open(path) as f:
            _models[work_rounds] = json.load(f)
    return _models[work_rounds]


def model_path(work_rounds):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"coverage_model_{work_rounds}.json")


def _number(pattern, text, default=0):
    found = re.search(pattern, text)
    return int(found.group(1)) if found else default


def features(case, work_rounds):
    """The facts in a coverage question as named numbers."""
    need, rnd = _number(r"needs (\d)", case), _number(r"^Round (\d+)", case)
    named = []          # rounds since each silent teammate that last named this target said so
    others = []         # (rounds to spare after flying here, -1 if it cannot be here yet; open targets nearer to it)
    default_split = never_heard = 0
    for line in case.split("\n"):
        if not line.startswith("- Teammate"):
            continue
        ago = _number(r"last heard (\d+) rounds? ago, going to THIS", line, None)
        if ago is not None:
            named.append(ago)
        else:
            others.append((_number(r"has had (\d+) rounds? to spare", line, -1), _number(r"; (\d+) other open target", line)))
        default_split += "default split" in line
        never_heard += "since launch" in line
    # Rough number of visits the others had time for: spare time over about 30 rounds per task, shared with the nearer targets
    visits = sum(max(spare, 0) / 30 / (1 + nearer) for spare, nearer in others)
    unfinished, finished = _number(r"not known to be complete: (\d+)", case), _number(r"Known to be complete: (\d+)", case)
    deadline = re.search(r"deadline (was|is in) \d+", case)
    joint, sequential = need == 2, need == 3
    return {
        "needs_2": joint, "needs_3": sequential, "need_is_estimated": "(estimated)" in case,
        "round": rnd / 100, "sqrt_round": min(rnd, 300) ** .5 / 10,
        "named_it": len(named), "named_it_and_had_time_to_work": sum(ago >= work_rounds for ago in named),
        "anyone_named_it": bool(named), "enough_named_it": len(named) >= need,
        "possible_visits": visits, "possible_visits_max_3": min(visits, 3),
        "could_be_here": sum(spare >= 0 for spare, _ in others),
        "could_have_worked": sum(spare >= work_rounds for spare, _ in others),
        "default_split": default_split, "never_heard": never_heard,
        "unfinished": unfinished / 10, "finished": finished / 10, "share_unfinished": unfinished / (unfinished + finished + 1),
        "heard_on_the_way": _number(r"(\d+) that you can hear", case),
        "flight_from_base": _number(r"It is (\d+) rounds of flight from the base", case) / 10,
        "flight_from_me": _number(r"from the base and (\d+)", case) / 10,
        "has_deadline": bool(deadline), "deadline_passed": bool(deadline) and deadline.group(1) == "was",
        "needs_3_x_possible_visits": sequential * visits, "needs_2_x_possible_visits": joint * visits,
        "needs_3_x_round": sequential * rnd / 100, "needs_2_x_round": joint * rnd / 100,
        "needs_3_x_named_it": sequential * len(named), "needs_2_x_named_it": joint * len(named),
    }


def chance(case, work_rounds):
    """Probability that the target is taken care of."""
    m, x = model(work_rounds), features(case, work_rounds)
    z = m["intercept"] + sum(f["weight"] * (x[name] - f["mean"]) / f["sd"] for name, f in m["features"].items())
    return 1 / (1 + math.exp(-z))
