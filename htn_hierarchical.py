"""Hierarchical task network (HTN) planner in the layered style of the paper's task tree (Fig. 2).

Where htn_planner.py searches a flat STRIPS state space, this planner decomposes tasks level by level:

    mission                                  goal task (the paper's rescue(hikers))
      serve(t)                               intermediate task (confirm(P1)), one per open target
        fly_to(t), clear/join/hold/visit/scout(t)     primitive actions the drone executes (fly_to(P1))
      return_home                            closes every plan

Compound tasks are refined by methods. A method applies only if its precondition holds, and a task may
have several methods; the planner searches over the alternatives (depth-first, ordered nearest-first,
with branch-and-bound and memoisation) and keeps the cheapest complete decomposition. Constraints
live at the primitive level: an action enters a plan only if its preconditions hold in the state left
by the actions before it, including the time-horizon check "enough time remains to fly home afterwards"
(the analogue of the paper's battery reserve for the flight home).

Mission constraints (all optional; the scene says which are in force):
  * battery     every flight leg draws energy (measured in rounds of flight); a leg is allowed only if enough
                energy remains afterwards to fly home. mission(rem) may refine into recharge, mission(rem): fly
                home, charge, continue. It is offered only once some remaining target is out of reach on the
                current charge, which keeps the search small.
  * deadlines   finishing the service action at t after its deadline adds deadline_weight x (rounds late) to the
                plan's cost, so the planner serves deadline tasks first when that costs little, and never gives up on
                a task whose deadline has passed.

The blanks of the tree are filled from outside (see hybrid_planner.py):
  * which targets are open        teammates' claims set options aside (a covered target is not in `mission`)
  * which method serves a Joint   a believed partner at the target selects `join`, otherwise `hold`
  * target types                  known types select the method; unknown types use `scout`

plan() has the same interface and return values as AStarHTNPlanner.plan, so it is a drop-in backend.
The decomposition of the last plan is kept as an indented tree in `last_tree`.
"""
import ctypes
import math
import os
import shutil
import subprocess
import tempfile
from collections import Counter, namedtuple

from environment import REQUIRED_DRONES
from htn_planner import (
    UNKNOWN_SLOT_GUESS,
    PlanningBudgetExceeded,
    PlanningFailed,
    _BudgetedPlanner,
)

# pos: "cur" | target index | "home"; cost: the objective (rounds elapsed + deadline penalties);
# time: rounds elapsed; energy: battery left, in rounds of flight (math.inf with no battery constraint)
State = namedtuple("State", "pos cost time energy")


# ---------------------------------------------------------------------------
# The same search in C (fast_search.c), compiled on first use; the Python engine below is the fallback
# ---------------------------------------------------------------------------
FAST_SEARCH = os.environ.get("FAST_SEARCH", "1") != "0"   # 0: always use the Python search
FAST_NODES_PER_SECOND = 1_000_000                         # the time budget becomes this many nodes per second allowed
_fast = None


def _fast_library():
    """The compiled search, or None if it is switched off or there is no C compiler."""
    global _fast
    if _fast is None:
        _fast = False
        compiler = next((c for c in ("cc", "gcc", "clang") if shutil.which(c)), None)
        if FAST_SEARCH and compiler:
            try:
                folder = tempfile.mkdtemp(prefix="spartan_")
                lib = os.path.join(folder, "fast_search.so")
                source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast_search.c")
                subprocess.run([compiler, "-O2", "-shared", "-fPIC", "-o", lib, source, "-lm"], check=True, capture_output=True)
                fn = ctypes.CDLL(lib).solve
                shutil.rmtree(folder, ignore_errors=True)       # stays loaded
                arr, num = ctypes.POINTER(ctypes.c_double), ctypes.c_double
                fn.argtypes = [ctypes.c_int, arr, arr, arr, arr, num, num, num, num, num, num, ctypes.c_int, ctypes.c_long,
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long)]
                _fast = fn
            except (OSError, subprocess.CalledProcessError, AttributeError) as e:
                print(f"NOTE: fast_search.c could not be compiled ({e}); using the slower Python search.")
    return _fast or None


# ---------------------------------------------------------------------------
# Generic HTN engine
# ---------------------------------------------------------------------------
# A task is a tuple (name, *args) with hashable args. Methods and operators are registered by task name.
#   method:   fn(state, *args) -> iterable of subtask lists (each one is an alternative refinement)
#   operator: fn(state, *args) -> new State, or None if the action is not permitted in `state`
class Method:
    def __init__(self, task_name, name, fn):
        self.task_name, self.name, self.fn = task_name, name, fn


class HTNSolver:
    def __init__(self, methods, operators, heuristic=None, check_budget=None):
        self.methods = {}
        for m in methods:
            self.methods.setdefault(m.task_name, []).append(m)
        self.operators = operators
        self.heuristic = heuristic or (lambda state, tasks: 0.0)
        self.check_budget = check_budget      # called once per expanded node; may raise
        self.expanded = 0

    def solve(self, state, tasks):
        """Cheapest complete decomposition of `tasks` from `state` -> (final_state, steps) or None.
        steps is the ordered list of ("D", task, method, subtasks) and ("P", task, cost) records.
        If the budget runs out after a first plan has been found, the best plan so far is returned."""
        self._best_cost, self._best_trace = math.inf, None
        self._best_state = None
        self._memo = {}
        self.expanded = 0
        try:
            self._dfs(state, tuple(tasks), None)
        except PlanningBudgetExceeded:
            if self._best_trace is None:
                raise
        if self._best_trace is None:
            return None
        steps = []
        trace = self._best_trace
        while trace is not None:
            step, trace = trace
            steps.append(step)
        steps.reverse()
        return self._best_state, steps

    def _dfs(self, state, tasks, trace):
        if self.check_budget:
            self.check_budget()
        self.expanded += 1
        if not tasks:
            if state.cost < self._best_cost:
                self._best_cost, self._best_trace, self._best_state = state.cost, trace, state
            return
        if state.cost + self.heuristic(state, tasks) >= self._best_cost:
            return
        key = (state.pos, tasks)
        seen = self._memo.setdefault(key, [])
        for c, t, e in seen:                # reached this situation before, at least as cheaply, early and charged
            if c <= state.cost and t <= state.time and e >= state.energy:
                return
        seen[:] = [x for x in seen if not (state.cost <= x[0] and state.time <= x[1] and state.energy >= x[2])]
        seen.append((state.cost, state.time, state.energy))

        task, rest = tasks[0], tasks[1:]
        name, args = task[0], task[1:]
        if name in self.operators:
            nxt = self.operators[name](state, *args)
            if nxt is not None:
                self._dfs(nxt, rest, ((("P", task, nxt.cost - state.cost)), trace))
            return
        for method in self.methods.get(name, ()):
            for subtasks in method.fn(state, *args):
                self._dfs(state, tuple(subtasks) + rest, ((("D", task, method.name, tuple(subtasks))), trace))


# ---------------------------------------------------------------------------
# Decomposition tree (for logging)
# ---------------------------------------------------------------------------
class _Node:
    def __init__(self, task):
        self.task, self.method, self.cost, self.children = task, None, None, []


def build_tree(root_task, steps):
    root = _Node(root_task)
    pending = [root]
    for step in steps:
        node = pending.pop(0)               # decomposition is depth-first, left to right
        if step[0] == "D":
            node.method = step[2]
            node.children = [_Node(t) for t in step[3]]
            pending = node.children + pending
        else:
            node.cost = step[2]
    return root


def _label(task):
    name, args = task[0], task[1:]
    shown = []
    for a in args:
        shown.append("{" + ",".join(str(x) for x in sorted(a)) + "}" if isinstance(a, frozenset) else str(a))
    return f"{name}({','.join(shown)})" if shown else name


def render_tree(node, depth=0):
    label = _label(node.task)
    if node.method:
        label += f"  [{node.method}]"
    if node.cost:
        label += f"  ({node.cost:.1f} rounds)"
    lines = ["  " * depth + label]
    children = []

    def flatten(n):                         # mission(rem) refines into serve(t), mission(rem - t): show them as siblings
        for c in n.children:
            if c.task[0] == n.task[0]:
                flatten(c)
            else:
                children.append(c)
    flatten(node)
    for c in children:
        lines += render_tree(c, depth + 1)
    return lines


# ---------------------------------------------------------------------------
# The drone's task tree
# ---------------------------------------------------------------------------
def build_domain(open_targets, kind, partner_at, visited_by_me, dist, hold_cost, horizon,
                 battery_full=math.inf, recharge_rounds=0.0, airtime_drain=False,
                 deadlines=None, now=0, deadline_weight=0.0, service=None):
    """service: target -> rounds of work left for this drone there (absent: 1). kind: target -> 1, 2, 3 or None (unknown). partner_at: targets a teammate is believed to be at.
    dist(a, b): travel time in rounds between "cur", "home" and target indices.
    battery_full: a full charge in rounds of flight (inf = no battery constraint). recharge_rounds: rounds to charge
    from empty to full (charging time is proportional to the energy put back). airtime_drain: hovering at a target
    drains the battery as fast as flying. deadlines: target -> round by which it should be complete; now: the
    current round."""
    deadlines, service = deadlines or {}, service or {}

    # -- compound task: mission(rem) ------------------------------------------------------------
    def finish(state, rem):
        if not rem:
            yield [("return_home",)]

    def next_target(state, rem):            # one alternative per target, nearest first
        for t in sorted(rem, key=lambda t: (dist(state.pos, t), t)):
            yield [("serve", t), ("mission", rem - {t})]

    def recharge_first(state, rem):         # fly home and charge, then carry on
        if (rem and state.pos != "home" and state.energy < battery_full
                and any(state.energy - dist(state.pos, t) < dist(t, "home") for t in rem)):
            yield [("recharge",), ("mission", rem)]

    # -- compound task: serve(t), refined according to what is known about t -----------------------
    def serve_exclusive(state, t):
        if kind[t] == 1:
            yield [("fly_to", t), ("clear", t)]

    def serve_joint_with_partner(state, t):
        if kind[t] == 2 and t in partner_at:
            yield [("fly_to", t), ("join", t)]

    def serve_joint_hold(state, t):
        if kind[t] == 2:
            yield [("fly_to", t), ("hold", t)]

    def serve_sequential(state, t):
        if kind[t] == 3 and t not in visited_by_me:     # a drone cannot count twice toward a Sequential
            yield [("fly_to", t), ("visit", t)]

    def serve_unknown(state, t):
        if kind[t] is None:
            yield [("fly_to", t), ("scout", t)]

    methods = [
        Method("mission", "finish", finish),
        Method("mission", "next_target", next_target),
        Method("mission", "recharge_first", recharge_first),
        Method("serve", "serve_exclusive", serve_exclusive),
        Method("serve", "serve_joint_with_partner", serve_joint_with_partner),
        Method("serve", "serve_joint_hold", serve_joint_hold),
        Method("serve", "serve_sequential", serve_sequential),
        Method("serve", "serve_unknown", serve_unknown),
    ]

    # -- primitive actions, with their constraints ------------------------------------------------
    def fly_to(state, t):
        d = dist(state.pos, t)
        time_, energy = state.time + d, state.energy - d
        if time_ + dist(t, "home") > horizon:           # must still be able to fly home afterwards
            return None
        if energy < dist(t, "home"):                    # battery reserve for the flight home
            return None
        return State(t, state.cost + d, time_, energy)

    def at_target(extra):
        def op(state, t):
            if state.pos != t:
                return None
            c = service.get(t, 1.0) + extra
            time_ = state.time + c
            energy = state.energy - c if airtime_drain else state.energy
            if energy < dist(t, "home"):
                return None
            late = max(0.0, now + time_ - deadlines[t]) if t in deadlines else 0.0
            return State(t, state.cost + c + deadline_weight * late, time_, energy)
        return op

    def return_home(state):
        d = dist(state.pos, "home")
        time_ = state.time + d
        if time_ > horizon or state.energy < d:
            return None
        return State("home", state.cost + d, time_, state.energy - d)

    def recharge(state):
        d = dist(state.pos, "home")
        left = state.energy - d
        if left < 0:
            return None
        charge = recharge_rounds * (battery_full - left) / battery_full
        time_ = state.time + d + charge
        if time_ > horizon:
            return None
        return State("home", state.cost + d + charge, time_, battery_full)

    operators = {
        "fly_to": fly_to,
        "clear": at_target(0.0),
        "join": at_target(0.0),
        "hold": at_target(hold_cost - 1.0),
        "visit": at_target(0.0),
        "scout": at_target(0.0),
        "return_home": return_home,
        "recharge": recharge,
    }

    # Admissible bound: each pending target costs at least its cheapest incoming flight plus one service step
    wait = min(0.0, hold_cost - 1.0)
    nodes = ["cur"] + list(open_targets)
    min_in = {t: min((dist(u, t) for u in nodes if u != t), default=0.0) + service.get(t, 1.0) + wait for t in open_targets}

    def heuristic(state, tasks):
        h = 0.0
        for task in tasks:
            if task[0] == "serve":
                h += min_in[task[1]]
            elif task[0] == "mission":
                h += sum(min_in[t] for t in task[1])
        return h

    return methods, operators, heuristic


class HierarchicalHTNPlanner(_BudgetedPlanner):
    """Plans a route over every target this drone believes still needs someone by decomposing
    mission -> serve(t) -> primitives, then returns the first leg. Replans each time the drone is prompted."""

    def __init__(self, time_budget_seconds, home=(0, 0, 0), horizon_rounds=None, hold_cost=1.0, deadline_weight=5.0):
        super().__init__(time_budget_seconds)
        self.deadline_weight = deadline_weight   # cost of finishing a task one round after its deadline, in rounds
        self.home = tuple(home)
        self.horizon_rounds = horizon_rounds      # total rounds available; None disables the time constraint
        self.hold_cost = hold_cost
        self.last_tree = ""                       # decomposition of the most recent plan
        self.last_plan = []                       # its primitive actions, e.g. ["fly_to(3)", "clear(3)", ...]
        self.expanded = 0                         # search nodes expanded by the most recent plan

    def plan(self, agent_index, num_agents, targets, scene):
        # scene: location, velocity, teammate_targets, type_known (optionally round, need_override, and the
        # constraints battery_m, battery_full_m, recharge_rounds, battery_drain, deadlines)
        # Returns ("RECALL", None) | ("IDLE", None) | ("FLY", target_index) | ("RECHARGE", None)
        self._start_round()
        self.last_tree, self.last_plan = "", []

        if all(t.visited for t in targets):
            return "RECALL", None

        me = agent_index
        known = scene["type_known"]
        # Unknown types: an estimated need from the hybrid planner (type prior / LLM), else None (one drone, scouted)
        override = scene.get("need_override") or {}
        kind = {i: (REQUIRED_DRONES[t.target_type] if known(t) else override.get(i)) for i, t in enumerate(targets)}
        visited_by_me = {i for i, t in enumerate(targets) if me in t.visitors}

        # Teammate beliefs: an int is a believed target; None, -1 and "blocked" carry no claim
        predicted = {p: t for p, t in scene["teammate_targets"].items()
                     if isinstance(t, int) and t >= 0 and not targets[t].cleared}
        claims = Counter(predicted.values())

        # Blanks filled by teammates' claims: covered targets are set aside; the rest go into the mission
        open_targets = []
        for i, t in enumerate(targets):
            if t.cleared:
                continue
            k = kind[i]
            if k == 3 and i in visited_by_me:
                continue
            need = k if k is not None else UNKNOWN_SLOT_GUESS
            if claims[i] >= need:
                continue
            open_targets.append(i)
        pos = {"cur": tuple(scene["location"]), "home": self.home}
        if not open_targets:
            # Idling in the air costs a round of charge under airtime drain: go home while that is still possible
            if (scene.get("battery_full_m") and scene.get("battery_drain") == "airtime"
                    and scene["battery_m"] - scene["velocity"] < math.dist(pos["cur"], self.home)
                    and math.dist(pos["cur"], self.home) >= 1):
                return "RECHARGE", None
            return "IDLE", None

        pos.update({i: targets[i].get_location() for i in open_targets})
        speed = scene["velocity"]

        def dist(a, b):
            return 0.0 if a == b else math.dist(pos[a], pos[b]) / speed   # rounds

        horizon = math.inf
        if self.horizon_rounds is not None:
            horizon = max(0.0, self.horizon_rounds - scene.get("round", 0))

        energy, full = math.inf, math.inf
        if scene.get("battery_full_m"):
            energy, full = scene["battery_m"] / speed, scene["battery_full_m"] / speed
            if energy < dist("cur", "home"):            # cannot happen if every plan kept its reserve; go home now
                return "RECHARGE", None
        deadlines = {i: d for i, d in (scene.get("deadlines") or {}).items() if i in pos}

        service = {i: float(r) for i, r in (scene.get("service") or {}).items() if i in pos}
        fast = _fast_library()
        if fast is not None and len(open_targets) <= 32:
            return self._plan_fast(fast, open_targets, kind, set(predicted.values()), dist, horizon, energy, full, scene,
                                   deadlines, service)

        methods, operators, heuristic = build_domain(
            open_targets, kind, set(predicted.values()), visited_by_me, dist, self.hold_cost, horizon,
            battery_full=full, recharge_rounds=scene.get("recharge_rounds", 0.0),
            airtime_drain=scene.get("battery_drain") == "airtime",
            deadlines=deadlines, now=scene.get("round", 0), deadline_weight=self.deadline_weight, service=service)
        solver = HTNSolver(methods, operators, heuristic, check_budget=self._remaining)
        root = ("mission", frozenset(open_targets))
        try:
            result = solver.solve(State("cur", 0.0, 0.0, energy), [root])
        finally:
            self.expanded = solver.expanded
        if result is None:
            raise PlanningFailed("no decomposition satisfies the constraints")
        _, steps = result

        self.last_tree = "\n".join(render_tree(build_tree(root, steps)))
        self.last_plan = [_label(s[1]) for s in steps if s[0] == "P"]
        first = next(s[1] for s in steps if s[0] == "P")       # from "cur": fly_to, or recharge
        if first[0] == "recharge":
            return "RECHARGE", None
        return "FLY", first[1]

    def _plan_fast(self, fn, open_targets, kind, partner_at, dist, horizon, energy, full, scene, deadlines, service):
        n, nodes = len(open_targets), list(open_targets) + ["cur", "home"]
        array = lambda values: (ctypes.c_double * len(values))(*values)
        work = [service.get(t, 1.0) + (self.hold_cost - 1.0 if kind[t] == 2 and t not in partner_at else 0.0)
                for t in open_targets]
        starts = ["cur"] + list(open_targets)
        bound = [min((dist(u, t) for u in starts if u != t), default=0.0) + c for t, c in zip(open_targets, work)]
        out, expanded = (ctypes.c_int * (2 * n + 4))(), ctypes.c_long()
        limit = max(1000, int(self.time_budget * FAST_NODES_PER_SECOND))
        k = fn(n, array([dist(a, b) for a in nodes for b in nodes]), array(work),
               array([float(deadlines.get(t, 1e18)) for t in open_targets]), array(bound), horizon, energy, full,
               float(scene.get("recharge_rounds", 0.0)), float(scene.get("round", 0)), float(self.deadline_weight),
               int(scene.get("battery_drain") == "airtime"), limit, out, ctypes.byref(expanded))
        self.expanded = expanded.value
        if k == -2:
            raise PlanningBudgetExceeded(f"no plan within {limit} search nodes")
        if k < 0:
            raise PlanningFailed("no decomposition satisfies the constraints")
        verb = {1: "clear", 2: "hold", 3: "visit", None: "scout"}
        steps = []
        for x in out[:k]:
            if x < 0:
                steps.append("recharge()")
            else:
                t = open_targets[x]
                steps += [f"fly_to({t})", f"{'join' if kind[t] == 2 and t in partner_at else verb[kind[t]]}({t})"]
        self.last_plan = steps + ["return_home()"]
        self.last_tree = "plan: " + ", ".join(self.last_plan)
        return ("RECHARGE", None) if out[0] < 0 else ("FLY", open_targets[out[0]])
