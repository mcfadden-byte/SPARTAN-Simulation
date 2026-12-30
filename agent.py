import csv
import io
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass

import httpx
from openai import APITimeoutError, BadRequestError, OpenAI

import utils_geometry as geo
from environment import VISIT_RADIUS_METERS, Environment, TargetType
from htn_hierarchical import HierarchicalHTNPlanner
from htn_planner import (
    AStarHTNPlanner,
    PlanningBudgetExceeded,
    PlanningFailed,
)
import brief as brief_mod
from hybrid_planner import Codebook, HybridConfig, HybridPlanner

"""
Agent:  Represents an AI agent-controlled drone, and contains relevant information such as location
        and agent history. Mostly contains functions for prompting the agents.

AgentHandler:   A class that helps the simulation "handle" agents. Parses the agent's outputs,
                computes their velocity, handles prompting. It should be emphasized that this class
                is for programming convenience only; it should NOT be used as a centralized manager
                that exchanges information to and from agents freely, as that would undermine the
                goal of the research.

"""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# LLM Settings
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.environ.get("NVIDIA_API_KEY", "EMPTY")
LLM_MODEL = os.environ.get("MODEL", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
COVER_MODEL = os.environ.get("COVER_MODEL", "cover")   # served name of the fine-tuned model (cover_prompt "finetuned")
LLM_TIME_LIMIT_SECONDS = 30
LLM_ENABLE_REASONING = False
LLM_REMEMBER_REASONING = True
MAX_TOKENS = 1000
TEMPERATURE = 0.2
HISTORY_TURNS = 3

# Simulation settings
MAX_ROUNDS = 500
UNKNOWN_SLOT_GUESS = 1

# CSV logs go here. Set LOG_DIR to write each experiment to its own folder.
LOG_DIR = os.environ.get("LOG_DIR", ".")
log_path = os.path.join(LOG_DIR, "log.csv")
summary_log_path = os.path.join(LOG_DIR, "summary_log.csv")

# --- Experiment configs
PROMPT_STYLE = "short"        # "short": message/action  |  "framework": state/role/task/plan/message/action
SHOW_OWN_LOCATION = True      # tell each LLM prompt the drone's own X/Y (the planners always know it)
SHOW_TARGET_COORDS = True     # tell each LLM prompt every pending target's X/Y and distance (the planners always know them)

# Planner backend (used when PLANNER_MODE == "htn"):
#   "htn_llm"   determinisitic HTN planning, will delegate to LLM if it takes too long.
#   "llm" llm only, no deterministic planning.
#   "hybrid"    A* planner chooses every action; the LLM only forms beliefs about silent teammates;
#               drones share claims/findings through a structured message codebook (hybrid_planner.py).
#   "htn"       the hybrid pipeline (HTN planner + codebook messages) with the LLM switched off entirely.
PLANNER_MODE = "llm"
HTN_TIME_BUDGET_SECONDS = 15  # real-world seconds per drone, from its first HTN decision
# Which planner decides the actions in "htn_llm" and "hybrid" modes:
#   "astar"         flat STRIPS-style A* search (htn_planner.py)
#   "hierarchical"  layered task tree: mission -> serve(target) -> primitive actions (htn_hierarchical.py)
HTN_BACKEND = "hierarchical"
HTN_ENFORCE_HORIZON = True    # hierarchical only: a plan must leave time to fly home before MAX_ROUNDS
HTN_HOLD_COST = 1.0           # hierarchical only: cost (rounds) of holding at a Joint target without a partner

# Messages: how long a drone's message may be. Over-limit attempts are counted (messages_over_limit in the
# summary log) and then handled according to MESSAGE_OVERFLOW.
MESSAGE_MAX_CHARS = 100       # longest message in characters; None = no limit
CHANNEL = "iid"               # how communication fails, with comms_quality = q:
                              #   "iid"     each message is lost with probability 1 - q, independently (repeating helps)
                              #   "bursty"  each drone drops out of contact for stretches of OUTAGE_ROUNDS rounds on
                              #             average and is connected a share q of the time (Gilbert-Elliott). While it is
                              #             out it neither sends nor receives, so repeating does not help.
OUTAGE_ROUNDS = 20            # bursty: mean length of an outage, in rounds
COMPLETION_KNOWLEDGE = "instant"   # how a drone finds out that a target is complete:
                              #   "instant"  every drone knows at once, even with no communication (earlier behavior)
                              #   "learned"  only by being at the target, or from a message. Messages then list the
                              #              completed targets the sender knows of, and drones may fly to finished ones.
RECALL_REPEAT_ROUNDS = 5      # learned: a drone that has gone home repeats its last message this often, so teammates that
                              # missed it can still learn what is complete
MESSAGE_OVERFLOW = "truncate"  # an over-limit message is cut to the limit ("truncate") or never delivered ("drop")
HYBRID_FIT_MESSAGES = True     # hybrid/htn: leave type(T,K) findings out so the message fits the limit, instead of overflowing
MESSAGE_ENCODING = "binary"    # hybrid/htn codebook messages: "binary" (claim + types as a bit string, one bit per
                               # character on the channel) or "text" (the earlier "claim(3);type(1,Joint)" form, 8 bits
                               # per character). Same content either way. Sizes are logged in bits (message_bits_*);
                               # the message_chars_* columns count bytes on the channel (a binary message is rounded up
                               # to whole bytes). The size limit is MESSAGE_MAX_CHARS bytes = 8 x MESSAGE_MAX_CHARS bits.

# Hybrid planner settings (used when PLANNER_MODE == "hybrid"). Switching use_llm / use_messages off
# separately gives the reasoning-only, communication-only and neither ablations.
HYBRID_USE_LLM = True                 # LLM beliefs about silent teammates
HYBRID_LLM_STAGES = "both"            # which LLM stages SPARTAN runs: "both", "pre" (only the brief read at launch) or
                                      # "during" (only the in-flight coverage questions; the brief is never used)
HYBRID_COVER_COMMIT = True            # in-flight coverage questions list the evidence and must be answered yes or no;
                                      # False: the earlier question, which allowed "unknown"
HYBRID_COVER_PROMPT = "timeline"       # in-flight coverage questions (learned completions): "timeline" works out what silent teammates
                                       # had time for and asks for a chance; "v1" is the earlier yes/no question
                                       # "examples": one target per call after solved examples (coverage_examples_W.json),
                                       # deciding by the model's own probability of "yes"; "finetuned": the same question to the
                                       # fine-tuned model, without examples; "never": no LLM, always "no" (control);
                                       # "oracle": no LLM, always the true answer (control)
COVER_LOG_DIR = None                   # folder: every coverage question is saved there with its true answer (training data)
COVER_ANSWER_ERRORS = None             # "oracle" only: (share of true "yes" answered "no", share of true "no" answered "yes")
HYBRID_COVER_MIN_CHANCE = 60           # timeline, examples, finetuned: a target counts as covered from this chance (percent) up
HYBRID_USE_MESSAGES = True            # read and send codebook messages (claim(T), type(T,K), idle)
HYBRID_SHARE_TYPES = True             # include type(T,K) findings in messages and accept them from teammates
HYBRID_BELIEF_TTL = 10                # rounds before an LLM belief lapses
HYBRID_MEMORY_TTL = 10                # rounds before a stale last-known claim is dropped (stops phantom claims)
HYBRID_STALE_FALLBACK = "last_known"  # when no fresh info and no LLM belief: "last_known" or "none"
HYBRID_LLM_FRAMING = "node"           # "node": LLM answers specific blanks (cover_T, type_T), only when an answer could change the move
                                      # "coverage": LLM judges if each target already has enough drones heading to it
                                      # "teammate": LLM guesses what each silent teammate is heading to (the old way)
PRINT_LAUNCH_INFO = True             # print, once at the start of output.txt, everything the drones are given only at
                                     # launch: the mission brief, the LLM-only system prompt, drone settings, the type
                                     # prior; and each hybrid drone's launch brief read (prompt once, answers per drone)
HYBRID_PRINT_BELIEFS = True           # print each belief query's raw LLM output and parsed reply (None = timeout or unparseable)
HYBRID_COLOR_BELIEFS = True           # color the printed beliefs: green = matches what the teammate is doing, red = wrong, yellow = invalid


# Fairness and diagnostics
SLOT_RULE = "sector"          # hybrid/htn: teammates nobody has news of get a share of the open slots by bearing from
                              # the base, so identical planners don't fly as one pack ("none" = the old behavior)
TYPE_PRIOR = "auto"           # where unknown target types are estimated from: "auto" (the LLM reads the mission brief
                              # when the LLM is on, else none), "none", "llm", "rule" (the brief's rule applied
                              # exactly, no LLM) or "oracle" (true types)
NODE_MAX_PROBES = 6           # node framing: blanks checked per decision for whether their answer could change the move
NODE_PROBE_BUDGET_S = 0.5     # node framing: planning time for each of those checks
HOLD_TIMEOUT_ROUNDS = 15      # hybrid/htn: a drone waiting alone at a target this long, with no news of a partner
                              # coming, sets it aside (0 = wait forever, the old behavior)
HOLD_COOLDOWN_ROUNDS = 30     # ...for this many rounds
BRIEF_WORKSHEET = True        # launch brief read: the LLM lists which sites each group of the brief picks out (in
                              # its reply's reason field) before answering; written working, not thinking mode

# LLM-only coordination fixes (PLANNER_MODE "llm"). Each can be switched off to get the earlier behavior.
LLM_RECALL_RULE = "when_done"  # "when_done": RECALL is refused (the drone idles and is told why) while any target is
                               # incomplete; the planners never recall early, so only the LLM-only drones are affected.
                               # "any": RECALL is accepted at any time and is final (earlier behavior)
LLM_SHOW_VISITED_OPEN = True   # list Sequential targets this drone already visited (marked as needing other drones)
                               # instead of hiding them, and say so when nothing is left that this drone can do
LLM_MESSAGE_AGE = True         # show how many rounds ago each teammate's message was sent
LLM_COORDINATION_GUIDE = True  # system-prompt guidance on what to put in messages and when (not) to wait
LLM_CLAIM_TAGS = True          # each LLM-only message goes out with the drone's action in front ("[FLY 14] ..."),
                               # counted in its size and lost with it; the prompt marks targets a teammate's received
                               # message says it is flying to. This is the claim(T) the planners' codebook carries.
LLM_TAG_REPORTS = 3            # ...and lists up to this many other incomplete Joint/Sequential targets the drone has
                               # seen, with how many drones each still needs (the codebook's type(T,K) findings)
LLM_SHOW_COMPLETED = True      # list completed targets, and tell a drone when the target it is at is already complete
                               # (otherwise a completed target just disappears from the list, and drones that arrive
                               # after it was cleared wait there for a "type reveal" that never comes)

LLM_LEGAL_ACTIONS = True       # the reply format only offers actions that are possible now: open targets this drone can
                               # still help with, and RECALL only once every target is complete
LLM_FIT_MESSAGES = True        # the LLM is told, and the reply format enforces, a text limit that leaves room for the claim
                               # tag; tag reports are dropped when they do not fit. No message exceeds MESSAGE_MAX_CHARS.
LLM_TAG_ROOM = 40              # ...characters of MESSAGE_MAX_CHARS kept for the tag
LLM_SHOW_STATUS = True         # mark targets that teammates already cover, or that are out of reach on the battery left
LLM_THOUGHT_CHARS = 900        # longest "thought". At 300 nearly every malformed reply was one cut off by this limit.

## Mission constraints (known at launch to every planner: the HTN/hybrid planner gets them as data, the LLM agent
## in its system prompt and in every decision prompt)
BATTERY_RANGE_M = 10000        # flight on a full charge, in meters; None = no battery constraint
BATTERY_DRAIN = "distance"     # "distance": only flying drains the battery | "airtime": hovering at a target or idling
                               # in the air drains it at the cruise rate too (one round aloft = drone_velocity meters)
BATTERY_RECHARGE_ROUNDS = 10   # rounds to charge from empty to full at the base (proportional to the charge put back);
                               # a drone that runs out of battery away from the base is lost for the rest of the mission
DEADLINE_FRACTION = 1 / 3      # share of the targets (at least one) that get a deadline; 0 = no deadlines
WORK_DEADLINE_ROUNDS = (3, 6)   # with on-site work (Environment.WORK_ROUNDS = W) the range is moved by 3W and 6W: 60-120 at W = 10
DEADLINE_ROUNDS = (30, 60)     # each deadline is a round drawn uniformly from this range (inclusive); a task completed
                               # after its deadline must still be completed, and counts as a missed deadline
DEADLINE_WEIGHT = 5.0          # HTN/hybrid: plan cost of finishing a task one round late, in rounds of mission time

## Obstacles and other complications

# Target Type Visibility
#   "all"        every drone, always
#   "any_visit"  every drone, once any drone has visited the target
#   "own_visit"  a drone only learns a type by visiting that target itself
TARGET_TYPE_VISIBILITY = "own_visit"

# Whether or not agents can infer each other's directions. False: drones never see each other, so everything a drone
# knows about a teammate (its target, its visits, that it went home or was lost) comes from messages.
OBSERVATION = False

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_SHORT = """
Your output must be in valid JSON format. Do not output anything else.
Your JSON may begin with a "thought" component as a space for you to reason about what's happening.
Your JSON must have "message", and "action" components.
You can communicate to your teammates through "message", but they may or may not receive it.

## Reply format
Reply with a single JSON object and nothing else:

{
    "thought": "Enter your reasoning here",
    "message": "Enter a message here. Your teammates may or may not get it; communication is unreliable.",
    "action": "Your choice of action."
}

"""

LLM_COORDINATION_TEXT = """
COORDINATION:
- Use your message to say what you are doing and what you have learned, e.g. "heading to 7", "at 4, Joint, need 1 more",
  "3 is Sequential". Keep it short; teammates only see your latest message.
- A teammate's message describes its own plan. It is not a request for you to wait, and a message from many rounds ago
  may no longer be true.
- A target's type is shown as soon as you reach it; there is no separate step to determine or classify a type.
- Only wait at a target when you are at a Joint target and a teammate has said it is heading there. If no teammate has
  said so after a few rounds, ask for a partner in your message or go to another target and come back later.
- Never wait for a target list or for teammates to finish planning: if any target you can still help with is listed,
  fly to one.
- Most targets need only one drone. If a teammate says it is heading to a target whose type is unknown or Exclusive,
  choose a different target; only join a teammate where more than one drone is needed (Joint or Sequential).
- Targets marked "teammate N is flying here" (with no further need) are taken: pick an unmarked target, even if a
  marked one is closer. A target marked "needs K more drones", "is waiting here" or "reports it is Joint/Sequential"
  still needs help: if you are free, joining it is usually better than starting a new target, especially when you are
  close. Your action and the Joint/Sequential targets you know about are sent with your message automatically.
- A completed target is finished: never fly to it or wait at it.
"""

SYSTEM_PROMPT_FRAMEWORK = """
## Coordinating from the shared observation
Decide from the observation you and the other agents all see: reading the same scene and reasoning alike, a rule anchored to that scene leads you all to the same division of labor.

**Role.** Read the ownership: is it overlapping -- do you and the other agents all work the same targets and resources -- or is it divided, each of you already holding its own part?
  - **Overlapping** (acting alike you would contend for one target or all defer): coordinate -- settle a division of labor over the shared targets from the scene.
  - **Divided** (your role owns some stages/stations and the other agents own the rest): hold your part and execute. Take the single most useful action within your own part; do not step onto a station or task that belongs to another agent's part, even if it looks like the most useful step right now -- reading the same scene, they are already taking it, so you would only collide. If your own part has no ready step (it waits on their output), do its enabling step or start the next independent unit; wait only when nothing of yours is productive.

**Task.** Settle the division over the shared targets: read how each pending target couples you and apply its rule over the canonical order:
  1. **Joint** (succeeds only if you all act on it together): converge -- all take the same one: the first such target in that order. (Acting alone wastes it.)
  2. **Exclusive** (single-occupancy -- multiple acting on it wastes it): divide by item -- take your share by role over that order; the other agents take the complement, so you never collide.
  3. **Sequential** (ordered hand-off chain): divide by stage -- work the stage your role owns, by the chain order.

## Reply format
Reply with a single JSON object and nothing else:

{
  "state":   "<from the observation only: what you hold + which steps are doable now (inputs present); world state, never the other agents' intent>",
  "role":    "<is ownership overlapping (you and the other agents all work the same targets/resources -> coordinate) or divided (your role owns some stages/stations, the others own the rest -> execute your own), and why>",
  "task":    "<for each pending shared target, how it couples you -- Joint / Exclusive / Sequential>",
  "plan":    "<overlapping: apply the matching rule per target over the canonical order -- Joint: converge on the first such target; Exclusive: your role's share; Sequential: your stage; divided: the most useful step within your own part (enabling step or next unit if none ready), not a step that belongs to another agent's part>",
  "message": "<whatever you enter here may or may not reach your teammates. communication is unreliable in this scenario, but try your best to collaborate>",
  "action":  "<copy one action verbatim from your currently-legal actions>"
}
"""

SYSTEM_PROMPT_TOS = """
## Context
You are an agent that is working with other agents. You are working together towards the same goal, but communication is limited.

## How to decide what to do
You will be presented with tasks, some of which may require multiple teammates simultaneously to work on.
You and each of your teammates are a assigned a number, and each task is assigned a number as well.
You are to work on these in the order they are presented. However, assume that your teammates deal with these tasks in order.
For example, if you are Agent 3, and you are presented with 5 available slots for work, you are to take slot 3.
This is because slots 0-2 will have already been claimed by Agents 0-2. Even if they show as empty in the prompt, assume that the change just isn't visible to you yet.

## Reply format
Reply with a single JSON object and nothing else:

{
    "thought": "Enter your reasoning here",
    "message": "Enter a message here. Your teammates may or may not get it; communication is unreliable.",
    "action": "Your choice of action."
}
"""

SYSTEM_PROMPTS = {"short": SYSTEM_PROMPT_SHORT, "framework": SYSTEM_PROMPT_FRAMEWORK, "tos": SYSTEM_PROMPT_TOS}

HOME = [0, 0, 0]


def uses_hybrid_pipeline():
    """'hybrid' and 'htn' both run the hybrid planner (HTN + codebook messages + beliefs); 'htn' never calls an LLM."""
    return PLANNER_MODE in ("hybrid", "htn")


def resolve_type_prior():
    """The type prior in force: TYPE_PRIOR, where "auto" means the LLM reads the brief whenever the LLM is on."""
    if TYPE_PRIOR != "auto":
        return TYPE_PRIOR
    if HYBRID_LLM_STAGES == "during":
        return "none"
    return "llm" if uses_hybrid_pipeline() and HYBRID_USE_LLM and PLANNER_MODE != "htn" else "none"


_coverage_examples = {}


def coverage_examples():
    """The solved examples shown before each coverage question (HYBRID_COVER_PROMPT "examples"). They come from missions that
    are not used in any experiment."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"coverage_examples_{Environment.WORK_ROUNDS}.json")
    if path not in _coverage_examples:
        with open(path) as f:
            _coverage_examples[path] = [(x["case"], x["answer"]) for x in json.load(f)["examples"]]
    return _coverage_examples[path]


def method_label():
    """Name of the method being run, for the summary log."""
    if PLANNER_MODE == "hybrid":
        rule = {"never": "_rule", "oracle": "_oracle", "stats": "_stats", "finetuned": "_ft"}.get(HYBRID_COVER_PROMPT, "") if HYBRID_LLM_STAGES != "pre" else ""
        return "spartan" + {"both": "", "pre": "_pre", "during": "_during"}[HYBRID_LLM_STAGES] + rule
    if PLANNER_MODE == "htn" and resolve_type_prior() != "none":
        return f"htn_{resolve_type_prior()}"
    return PLANNER_MODE


def llm_text_limit():
    """Longest message text the LLM agent may write (the claim tag is added in front of it)."""
    if MESSAGE_MAX_CHARS is None:
        return 200
    room = LLM_TAG_ROOM + (15 if COMPLETION_KNOWLEDGE == "learned" else 0)      # the tag also lists completed targets
    return max(20, MESSAGE_MAX_CHARS - room) if LLM_CLAIM_TAGS and LLM_FIT_MESSAGES else MESSAGE_MAX_CHARS


class TargetView:
    """A target as one drone knows it (COMPLETION_KNOWLEDGE "learned"): `cleared` says whether that drone knows it is
    complete; everything else is the target's own."""

    def __init__(self, target, index, known_done):
        self._target, self._index, self._known_done = target, index, known_done

    @property
    def cleared(self):
        return self._index in self._known_done

    visited = cleared

    def __getattr__(self, name):
        return getattr(self._target, name)


class OutageChannel:
    """Bursty communication: every drone is a two-state chain (connected / out of contact). The mean outage is
    `outage_rounds` and the long-run share of connected rounds is q; the first state is drawn with probability q.
    The random stream depends only on the site layout, so every method flies a given mission with the same outages."""

    def __init__(self, qualities, outage_rounds, layout_key):
        import hashlib
        self.rngs, self.up, self.p_up, self.p_down = [], [], [], []
        self.rounds, self.connected = 0, 0
        for j, q in enumerate(qualities):
            rng = random.Random("outage:%d:" % j + hashlib.sha256(layout_key.encode()).hexdigest())
            recover = 1.0 / max(outage_rounds, 1.0)
            drop = 0.0 if q >= 1 else 1.0 if q <= 0 else recover * (1 - q) / q
            if drop > 1:                       # q too small for this outage length: one-round contacts, longer outages
                drop, recover = 1.0, q / (1 - q)
            self.rngs.append(rng)
            self.p_up.append(0.0 if q <= 0 else recover)
            self.p_down.append(drop)
            self.up.append(rng.random() < q)

    def step(self):
        """Advance one round (called at the start of every round after the first)."""
        for j, rng in enumerate(self.rngs):
            u = rng.random()
            self.up[j] = u >= self.p_down[j] if self.up[j] else u < self.p_up[j]

    def record(self):
        self.rounds += len(self.up)
        self.connected += sum(self.up)

    def share(self):
        return self.connected / self.rounds if self.rounds else None


def build_node_schema(ids):
    """Reply schema for node-level questions: cover_T -> yes/no(/unknown), type_T -> 1/2/3/unknown."""
    cover = ["yes", "no"] if HYBRID_COVER_COMMIT and all(q.startswith("cover_") for q in ids) else ["yes", "no", "unknown"]
    if HYBRID_COVER_COMMIT and HYBRID_COVER_PROMPT == "timeline" and COMPLETION_KNOWLEDGE == "learned" and all(q.startswith("cover_") for q in ids):
        cover = ["10", "30", "50", "70", "90"]
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "maxLength": 1500},
            "answers": {
                "type": "object",
                "properties": {q: {"type": "string",
                                   "enum": cover if q.startswith("cover_") else ["1", "2", "3", "unknown"]}
                               for q in ids},
                "required": list(ids),
                "additionalProperties": False,
            },
        },
        "required": ["reason", "answers"],
        "additionalProperties": False,
    }


def append_summary_row(path, header, row, lock_timeout=300.0):
    """Append one row to the summary CSV so that many processes (or jobs on different nodes) can write the same file
    without losing, duplicating or interleaving rows. A directory next to the file is the lock (mkdir is atomic on
    local and network filesystems). The file is opened only after the lock is held, so every writer sees the latest
    contents, and is closed before the lock is released."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lock = path + ".lock"
    deadline = time.time() + lock_timeout
    jitter = random.SystemRandom()          # not the global generator: that one is seeded for reproducible runs
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > 60:     # left behind by a writer that crashed
                    os.rmdir(lock)
                    continue
            except OSError:
                pass
            if time.time() > deadline:
                raise TimeoutError(f"could not lock {path} for writing")
            time.sleep(jitter.uniform(0.02, 0.1))
    try:
        if os.path.exists(path):
            with open(path, newline="") as f:
                existing = next(csv.reader(f), None)
            if existing != header:                              # columns changed: keep the old file aside
                backup = f"{path}.{int(time.time())}.{os.getpid()}.bak"   # unique, so a backup is never overwritten
                os.rename(path, backup)
                print(f"Summary log columns changed; old log moved to {backup}")
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        if not os.path.exists(path):
            writer.writerow(header)
        writer.writerow(row)
        with open(path, "a", newline="") as f:
            f.write(buffer.getvalue())
            f.flush()
            os.fsync(f.fileno())
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass


def make_htn_planner():
    """A fresh per-drone planner for the configured HTN_BACKEND."""
    if HTN_BACKEND == "astar":
        return AStarHTNPlanner(HTN_TIME_BUDGET_SECONDS)
    if HTN_BACKEND == "hierarchical":
        return HierarchicalHTNPlanner(HTN_TIME_BUDGET_SECONDS, home=HOME,
                                      horizon_rounds=MAX_ROUNDS if HTN_ENFORCE_HORIZON else None,
                                      hold_cost=HTN_HOLD_COST, deadline_weight=DEADLINE_WEIGHT)
    raise ValueError(f"unknown HTN_BACKEND {HTN_BACKEND!r}")

# Tolerates raw newlines inside JSON strings (a failure the model produces now and then)
_decoder = json.JSONDecoder(strict=False)

def extract_json_object(text, key="action"):
    """Return the last parseable JSON object containing `key`; ignores braces in reasoning text."""
    if not text:
        return None
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    for start in reversed([i for i, ch in enumerate(text) if ch == "{"]):
        try:
            obj, _ = _decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            return obj
    return None

def split_reasoning(reasoning, content):
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "")
    return reasoning.strip(), content.strip()


def llm_fixes_label():
    return (f"legal={int(LLM_LEGAL_ACTIONS)},fit={int(LLM_FIT_MESSAGES)},status={int(LLM_SHOW_STATUS)},"
            f"thought={LLM_THOUGHT_CHARS},recall={LLM_RECALL_RULE},visited={int(LLM_SHOW_VISITED_OPEN)},age={int(LLM_MESSAGE_AGE)},"
            f"guide={int(LLM_COORDINATION_GUIDE)},done={int(LLM_SHOW_COMPLETED)},claims={int(LLM_CLAIM_TAGS)}")


def type_is_known(target, agent_index, mode=None):
    mode = mode or TARGET_TYPE_VISIBILITY
    if mode == "all":
        return True
    visitors = target.seen if Environment.WORK_ROUNDS else target.visitors
    if mode == "any_visit":
        return bool(visitors)
    return agent_index in visitors

def compute_velocity(agent, environment, wind):
    """One round of velocity: motion toward the target plus wind.
    IDLE drones and drones landed at home are not blown around."""
    target = agent.target_index
    if target is None or target == -1:
        return [0, 0, 0]

    if target in ("Home", "Recharge"):
        distance = geo.point_distance(agent.location, HOME)
        if distance < 1:
            return [0, 0, 0]
        if distance <= agent.drone_velocity:
            return [-c for c in agent.location]       # final step: lands exactly, no wind
        scale = agent.drone_velocity / distance
        cmd = [-c * scale for c in agent.location]
    elif isinstance(target, int):
        goal = environment.target_locations[target].get_location()
        distance = geo.point_distance(agent.location, goal)
        if distance < 1e-6:
            cmd = [0, 0, 0]
        else:
            scale = min(agent.drone_velocity, distance) / distance
            cmd = [(goal[i] - agent.location[i]) * scale for i in range(3)]
    else:
        print(f"WARNING: Non-integer target index: {target}")
        return [0, 0, 0]

    return [cmd[0] + wind[0], cmd[1] + wind[1], cmd[2]]

def build_schema(actions=None):
    actions = actions or ["IDLE", "RECALL"] + (["RECHARGE"] if BATTERY_RANGE_M else []) + [f"FLY {t}" for t in range(100)]
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "maxLength": LLM_THOUGHT_CHARS},
            "action": {"type": "string", "enum": actions},
            "message": {"type": "string", "maxLength": llm_text_limit() if LLM_FIT_MESSAGES else 200},
        },
        "required": ["thought", "action", "message"],
        "additionalProperties": False,
    }

def make_deadlines(targets):
    """target index -> deadline round. Drawn from the target layout itself, so a mission gets the same deadlines
    under every planner and communication setting, and the scenario's own random stream is left untouched."""
    if not DEADLINE_FRACTION or not targets:
        return {}
    import hashlib
    key = ";".join(f"{t.north_m:.3f},{t.east_m:.3f}" for t in targets)
    rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    count = max(1, round(DEADLINE_FRACTION * len(targets)))
    lo, hi = (d + k * Environment.WORK_ROUNDS for d, k in zip(DEADLINE_ROUNDS, WORK_DEADLINE_ROUNDS))
    return {i: rng.randint(lo, hi) for i in sorted(rng.sample(range(len(targets)), count))}


def at_home(location):
    return geo.point_distance(location, HOME) < 1


def build_coverage_schema(targets):
    """Schema for a coverage query: one true/false entry per target being judged."""
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "maxLength": 300},
            "covered": {
                "type": "object",
                "properties": {str(t): {"type": "boolean"} for t in targets},
                "required": [str(t) for t in targets],
                "additionalProperties": False,
            },
        },
        "required": ["reason", "covered"],
        "additionalProperties": False,
    }


def build_belief_schema(teammates):
    """Schema for a belief query: one entry per silent teammate, each a target index or null (idle).
    Needed because _create otherwise forces every reply into the action schema, which has no room for beliefs."""
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "maxLength": 300},
            "beliefs": {
                "type": "object",
                "properties": {str(j): {"anyOf": [{"type": "integer"}, {"type": "null"}]} for j in teammates},
                "required": [str(j) for j in teammates],
                "additionalProperties": False,
            },
        },
        "required": ["reason", "beliefs"],
        "additionalProperties": False,
    }

@dataclass
class DroneParams:
    comms_quality: float = 0.8              # chance a message this drone sends gets through (0-1)
    comms_distance: float = 5000            # transmit distance in meters; -1 = unlimited
    drone_velocity: float = 100             # Distance travelled per round (before wind effects)
    failed_inference_chance: float = 0.0   # chance this drone misreads a teammate's target

# Handles LLM calls & message history
class Agent:

    def __init__(self, system_prompt: str, client, model: str, start_location: [float, float, float], agent_index=-1, params: DroneParams | None = None):
        self.history = [{"role": "system", "content": system_prompt}]
        self.recent = []  # last HISTORY_TURNS exchanges, stored compactly
        self.client = client
        self.model = model
        self.location = start_location # Distance North from center, distance East from center, altitude
        self.velocity = [0,0,0] # North velocity (m/s), East velocity (m/s), Upward velocity (m/s)
        self.scatter_pointer = None # A pointer to this agent's associated drone on the map. Assigned in main.
        self.target_index = -1
        self.last_target = -1
        self.agent_index = agent_index
        self.inaction = False
        self.distance_traveled = 0.0
        self.displayed_message = "Yet to act, no message for now."
        self.response_times = []
        self.last_stats = {}
        self.call_stats = []

        self.htn = make_htn_planner()
        self.hybrid = HybridPlanner(agent_index, HTN_TIME_BUDGET_SECONDS, HybridConfig(
            use_llm=HYBRID_USE_LLM and PLANNER_MODE != "htn",
            use_messages=HYBRID_USE_MESSAGES,
            share_types=HYBRID_SHARE_TYPES,
            belief_ttl=HYBRID_BELIEF_TTL,
            memory_ttl=HYBRID_MEMORY_TTL,
            framing=HYBRID_LLM_FRAMING,
            slot_rule=SLOT_RULE,
            brief_mode=resolve_type_prior(),
            node_max_probes=NODE_MAX_PROBES,
            probe_budget_s=NODE_PROBE_BUDGET_S,
            stages=HYBRID_LLM_STAGES,
            cover_commit=HYBRID_COVER_COMMIT, cover_prompt=HYBRID_COVER_PROMPT, cover_min_chance=HYBRID_COVER_MIN_CHANCE, cover_log=COVER_LOG_DIR,
            work_rounds=Environment.WORK_ROUNDS,
            completion_learned=COMPLETION_KNOWLEDGE == "learned",
            hold_timeout=HOLD_TIMEOUT_ROUNDS,
            hold_cooldown=HOLD_COOLDOWN_ROUNDS,
            brief_worksheet=BRIEF_WORKSHEET,
            stale_fallback=HYBRID_STALE_FALLBACK,
            show_target_coords=SHOW_TARGET_COORDS,
            show_own_location=SHOW_OWN_LOCATION,
            message_max_chars=MESSAGE_MAX_CHARS if HYBRID_FIT_MESSAGES else None,
            encoding=MESSAGE_ENCODING,
        ), planner=self.htn)
        self.last_raw = {}      # raw output of the latest query_json call
        self.belief_hits = {}   # belief source -> [correct, total]; scored against ground truth, logging only
        self.node_hits = {"cover": [0, 0], "type": [0, 0]}   # node answers graded against ground truth
        self.delegated = False
        self.plan_times = []
        self.fallbacks = 0
        self.messages_attempted = 0     # messages this drone tried to send
        self.messages_over_limit = 0    # ...of which longer than MESSAGE_MAX_CHARS
        self.message_chars_attempted = 0  # total length of everything it wrote
        self.messages_sent = 0          # messages that went out (not dropped for being over the limit)
        self.message_chars_sent = 0     # total length of what went out, after truncation
        self.message_bits_attempted = 0  # the same two totals in bits (binary codebook: 1 bit per character;
        self.message_bits_sent = 0       # text: 8 bits per UTF-8 byte)
        self.message_round = None        # round the displayed message was sent (LLM_MESSAGE_AGE)
        self.recalls_refused = 0         # RECALLs refused while targets were incomplete (LLM_RECALL_RULE)
        self.recall_refused_round = None
        self.gone_home = set()           # teammates this drone has been told have gone home for good
        self.known_done = set()          # targets this drone knows are complete (COMPLETION_KNOWLEDGE "learned")
        self.inbox = {}                  # bursty channel: teammate -> (text, round sent) last received from it
        self.message_text = None         # bursty channel: this drone's latest message, delivered or not
        self.messages_connected = 0      # messages sent while this drone was in contact
        self.cover_counts = Counter()    # (assumed before asking, LLM's answer, truth) for in-flight coverage answers
        self.battery_m = BATTERY_RANGE_M if BATTERY_RANGE_M else math.inf   # charge left, in meters of flight
        self.min_battery_m = self.battery_m
        self.recharges = 0               # RECHARGE trips started
        self.lost = False                # ran out of battery away from the base; out of the mission for good
        self.lost_round = None

        p = params or DroneParams()
        self.comms_quality = p.comms_quality
        self.comms_distance = p.comms_distance
        self.drone_velocity = p.drone_velocity
        self.failed_inference_chance = p.failed_inference_chance

    
# _create:    prompts the AI, and records various timing & token metrics of the AI's output.
#            returns the reasoning and the non-reasoning parts of the response separately.    
    def _create(self, messages, schema=None, schema_name="agent_action"):
        t0 = time.perf_counter()
        reasoning, content = [], []
        t_first = t_reason_end = None
        finish = usage = stream = None
        timed_out = False
        try:
            # Handles the AI output as a stream, so it can record reasoning vs answering time
            stream = self.client.chat.completions.create(
                model=self.model, messages=messages,
                max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
                extra_body={"chat_template_kwargs": {"enable_thinking": LLM_ENABLE_REASONING, "thinking": LLM_ENABLE_REASONING}},
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": schema or build_schema(), "strict": True},
                },
                stream=True,
                presence_penalty=0.3,
                stream_options={"include_usage": True},
                timeout=LLM_TIME_LIMIT_SECONDS,
            )
            for chunk in stream:
                now = time.perf_counter()
                if now - t0 > LLM_TIME_LIMIT_SECONDS:
                    timed_out = True
                    break
                if chunk.usage:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                ch = chunk.choices[0]
                d = ch.delta
                finish = ch.finish_reason or finish
                r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                if r:
                    t_first = t_first or now
                    reasoning.append(r)
                    t_reason_end = now
                if d.content:
                    t_first = t_first or now
                    content.append(d.content)
                    if t_reason_end is None and "</think>" in "".join(content):
                        t_reason_end = now
        except (APITimeoutError, httpx.TimeoutException):
            timed_out = True
        finally:
            if stream is not None:
                stream.close()
        t_end = time.perf_counter()

        t_first = t_first or t_end
        answer_start = t_reason_end or t_first
        self.last_stats = {
            "ttft": t_first - t0,
            "reasoning_s": (t_reason_end - t_first) if t_reason_end else 0.0,
            "answer_s": t_end - answer_start,
            "total_s": t_end - t0,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "finish_reason": finish,
            "timed_out": timed_out,
        }
        return "".join(reasoning), "".join(content)

    # Prompt the AI using _create, apply some error & text parsing.
    def generate_response(self, message, actions=None):
        schema = build_schema(actions)
        messages = self.history + self.recent + [{"role": "user", "content": message}]
        started = time.perf_counter()
        try:
            reasoning, content = self._create(messages, schema)
        except BadRequestError as e:
            if "context length" in str(e).lower() and self.recent:
                self.recent = []
                reasoning, content = self._create(self.history + [{"role": "user", "content": message}], schema)
            else:
                raise
        self.response_times.append(time.perf_counter() - started)

        if self.last_stats["timed_out"]:
            self.last_stats["invalid_json"] = False  # timeouts are counted separately
            self.call_stats.append(self.last_stats)
            print(f"WARNING: agent {self.agent_index} exceeded {LLM_TIME_LIMIT_SECONDS}s; keeping previous course.")
            return None

        reasoning, content = split_reasoning(reasoning, content)
        parsed = extract_json_object(content)
        self.last_stats["invalid_json"] = parsed is None
        self.call_stats.append(self.last_stats)

        if parsed is not None and HISTORY_TURNS > 0:
            reply = json.dumps({
                "action": parsed.get("action", ""),
                "message": parsed.get("message", ""),
            })
            if LLM_REMEMBER_REASONING and reasoning:
                reply = f"<think>\n{reasoning}\n</think>\n{reply}"
            self.recent += [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ]
            self.recent = self.recent[-2 * HISTORY_TURNS:]
        return f"<think>{reasoning}</think>{content}" if reasoning else content

    def query_yesno(self, system_prompt, message, examples, model=None):
        """The model's probability of answering yes to one question, after solved examples if there are any. None if it
        cannot be read."""
        messages = [{"role": "system", "content": system_prompt}]
        for case, answer in examples:
            messages += [{"role": "user", "content": case}, {"role": "assistant", "content": answer}]
        messages.append({"role": "user", "content": message})
        started, p, text = time.perf_counter(), None, ""
        stats = {"ttft": None, "reasoning_s": 0.0, "answer_s": None, "total_s": None, "prompt_tokens": None,
                 "completion_tokens": None, "finish_reason": None, "timed_out": False, "invalid_json": False}
        try:
            reply = self.client.chat.completions.create(
                model=model or self.model, messages=messages, max_tokens=3, temperature=0, logprobs=True, top_logprobs=20,
                extra_body={"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}, timeout=LLM_TIME_LIMIT_SECONDS)
            choice = reply.choices[0]
            text = choice.message.content or ""
            for token in (choice.logprobs.content or []) if choice.logprobs else []:
                if token.token.strip().lower() in ("yes", "no"):
                    mass = {"yes": 0.0, "no": 0.0}
                    for alt in token.top_logprobs:
                        word = alt.token.strip().lower()
                        if word in mass:
                            mass[word] += math.exp(alt.logprob)
                    if sum(mass.values()) > 0:
                        p = mass["yes"] / sum(mass.values())
                    break
            if reply.usage:
                stats["prompt_tokens"], stats["completion_tokens"] = reply.usage.prompt_tokens, reply.usage.completion_tokens
        except (APITimeoutError, httpx.TimeoutException):
            stats["timed_out"] = True
        except BadRequestError as e:
            print(f"WARNING: agent {self.agent_index} coverage question rejected: {e}")
        stats["total_s"] = stats["answer_s"] = time.perf_counter() - started
        stats["invalid_json"] = p is None and not stats["timed_out"]
        self.last_stats = stats
        self.call_stats.append(stats)
        self.response_times.append(stats["total_s"])
        self.last_raw = {"reasoning": "", "content": text}
        return p

    # One stateless LLM call that must return a JSON object containing `key` (no chat history is kept).
    # Used by the hybrid planner for belief queries; timing and token stats join call_stats.
    def query_json(self, system_prompt, message, key, schema=None):
        started = time.perf_counter()
        try:
            reasoning, content = self._create([{"role": "system", "content": system_prompt},
                                               {"role": "user", "content": message}],
                                              schema=schema, schema_name="belief_query")
        except BadRequestError as e:
            print(f"WARNING: agent {self.agent_index} belief query rejected: {e}")
            return None
        self.response_times.append(time.perf_counter() - started)
        self.last_raw = {"reasoning": reasoning, "content": content}   # unprocessed model output, for printing

        if self.last_stats["timed_out"]:
            self.last_stats["invalid_json"] = False
            self.call_stats.append(self.last_stats)
            print(f"WARNING: agent {self.agent_index} belief query exceeded {LLM_TIME_LIMIT_SECONDS}s.")
            return None

        reasoning, content = split_reasoning(reasoning, content)
        parsed = extract_json_object(content, key)
        self.last_stats["invalid_json"] = parsed is None
        self.call_stats.append(self.last_stats)
        return parsed

    # Advance position according to velocity
    def step(self):
        step_distance = geo.point_distance([0, 0, 0], self.velocity)  # magnitude of velocity this round
        self.distance_traveled += step_distance
        self.location[0] += self.velocity[0]
        self.location[1] += self.velocity[1]
        self.location[2] += self.velocity[2]

# Handles the LLMs as a group.
class AgentHandler:

    # Initiates the AI, creates the system prompts, initializes variables
    def __init__(self, num_agents: int, scenario: int, environment: Environment, drone_params: list[DroneParams] | None = None):
        self.client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        self.model = LLM_MODEL

        self.scenario = scenario
        self.environment = environment
        self.num_rounds = 0
        self.seconds_per_round = LLM_TIME_LIMIT_SECONDS
        self.sim_start = None
        self.sim_end = None
        self.teammate_views = {}

        self.system_prompt = SYSTEM_PROMPTS[PROMPT_STYLE]

        self.scenario_system_prompts = {

            # Scenario 0 is a test scenario, N/A for the research
            0: """
                MISSION REQUIREMENTS:
                    1. You will be given a target location and a current location.
                    2. Your goal is to move within 50 meters of the target location, including altitude difference.
                    3. You may only move one direction at a time.
            """,
            1: """
                MISSION REQUIREMENTS:
                    1. There is a series of locations that you will be given.
                    2. You will have a series of teammates. All your teammates reason exactly the same as you. You cannot see them: you only know what their messages tell you.
                    3. The mission is a success once all target locations are cleared, and you have used the RECALL action to go back to start.
                    4. There are three types of target location: Sequential, which must be visited by three different agents at any point (you do not need to all visit at the same time). Joint, which must be visited by two different agents at the *same time*. And Exclusive, which must be visited by any agent.
                    5. Complete the mission as quick as possible.
                    6. Pick ONE location to visit at a time. You have 3 available actions:
                            "IDLE": Do nothing.
                            "FLY 0", "FLY 1", "FLY 2"...: Travel to the target with the given index. This is the TARGET index, not the SLOT index.
                            "RECALL": Go back to your starting location.
                    7. It takes multiple rounds for you to travel to a location. You may need to use the FLY action multiple times on the same target before you arrive. Do not assume a target has been visited until it has been cleared from the target list.

                    Example JSON output: {"thought": "reason about the context here", "message": "communicate with your teammates here", "action": "Enter your action here"}
            """
        }

        self.system_prompt += self.scenario_system_prompts[scenario]
        if scenario == 1 and TARGET_TYPE_VISIBILITY != "all":
            who = "any drone has" if TARGET_TYPE_VISIBILITY == "any_visit" else "you have"
            self.system_prompt += (f"\nNOTE: A target's type is shown as \"type unknown\" until {who} visited it, so you may not know how many drones it needs.\n")

        if MESSAGE_MAX_CHARS is not None and PLANNER_MODE == "llm" and LLM_CLAIM_TAGS and LLM_FIT_MESSAGES:
            self.system_prompt += (f"\nNOTE: Write messages of at most {llm_text_limit()} characters. Your action is added in "
                                   f"front of your message automatically, so do not repeat it.\n")
        elif MESSAGE_MAX_CHARS is not None:
            fate = "dropped and never delivered" if MESSAGE_OVERFLOW == "drop" else "cut off"
            self.system_prompt += f"\nNOTE: Messages are limited to {MESSAGE_MAX_CHARS} characters; a longer message is {fate}.\n"

        if scenario == 1 and PLANNER_MODE == "llm":
            if LLM_RECALL_RULE == "when_done":
                self.system_prompt += ("\nNOTE: RECALL is final: a recalled drone takes no further part. It is only "
                                       "accepted once every target is complete; before that it is refused and you idle.\n")
            if LLM_COORDINATION_GUIDE:
                self.system_prompt += LLM_COORDINATION_TEXT

        self.deadlines = make_deadlines(self.environment.target_locations) if scenario == 1 else {}
        if Environment.WORK_ROUNDS and COMPLETION_KNOWLEDGE != "learned":
            raise ValueError("on-site work (WORK_ROUNDS) needs COMPLETION_KNOWLEDGE = \"learned\"")
        self.completed_round = {}        # target index -> rounds elapsed when it was completed
        if scenario == 1:
            self.system_prompt += self._constraints_text()

        if scenario == 1 and getattr(self.environment, "brief", ""):
            self.system_prompt += f"\nMISSION BRIEF:\n{self.environment.brief}\n"

        if scenario == 1 and COMPLETION_KNOWLEDGE == "learned":
            self.system_prompt += ("\nNOTE: You only learn that a target is complete by being there or from a teammate's "
                                   "message, so a target in your list may already have been completed. The completed "
                                   "targets you know of are sent with your messages automatically. RECALL once nothing in "
                                   "your list is left that you can help with.\n")

        if scenario == 1 and CHANNEL == "bursty":
            self.system_prompt += ("\nNOTE: Any drone, you included, can drop out of contact for many rounds at a time. "
                                   "While a drone is out of contact it cannot send or receive messages. You are shown the "
                                   "last message you received from it and how old it is.\n")

        if scenario == 1 and OBSERVATION and self.environment.vision_obstacles:
            self.system_prompt += ("\nNOTE: Obstacles may block line of sight between drones. If line of sight to a teammate is blocked, you cannot see which target they are heading to. Radio messages are unaffected.\n")

        self.num_agents = num_agents
        self.agents = []
        if drone_params is None:
            drone_params = [DroneParams() for _ in range(num_agents)]
        if len(drone_params) != num_agents:
            raise ValueError("drone_params must have one entry per agent")
        self.drone_params = drone_params
        for idx in range(num_agents):
            self.agents.append(Agent(system_prompt=self.system_prompt, client=self.client, model=self.model, start_location=[0, 0, 1000], agent_index=idx, params=drone_params[idx]))

        self.views = [[TargetView(t, i, a.known_done) for i, t in enumerate(self.environment.target_locations)]
                      for a in self.agents]
        self.channel = None
        if CHANNEL == "bursty":
            layout = ";".join(f"{t.north_m:.3f},{t.east_m:.3f}" for t in self.environment.target_locations)
            self.channel = OutageChannel([a.comms_quality for a in self.agents], OUTAGE_ROUNDS, layout)

        # Type prior for unknown-type targets (rule / oracle); with the LLM prior each drone reads the brief at launch
        prior = resolve_type_prior() if uses_hybrid_pipeline() else "none"
        rule = getattr(self.environment, "brief_rule", None)
        if scenario == 1 and prior in ("rule", "oracle") and TARGET_TYPE_VISIBILITY != "all":
            if prior == "rule" and rule is None:
                print("WARNING: TYPE_PRIOR 'rule' needs a mission brief (--brief zones or sites); no prior used.")
            else:
                needs = {i: (brief_mod.predicted_need(rule, t) if prior == "rule" else t.required_drones)
                         for i, t in enumerate(self.environment.target_locations)}
                for a in self.agents:
                    a.hybrid.set_type_prior(needs, prior)
        self.first_round_distinct = None   # distinct targets chosen in round 0 (1 = the whole team flew as one pack)
        self.redundant_excess = 0          # drone-rounds on a target beyond the drones it still needs
        self.assigned_drone_rounds = 0     # drone-rounds with a target

        self.log_path = log_path
        self.summary_log_path = summary_log_path
        self.seed = None   # scenario seed of this run, set by main.py; logged in the summary
        self.init_log()
        self.launch_read_printed = set()
        if PRINT_LAUNCH_INFO:
            self._print_launch_info(scenario)


    # Mission constraints ----------------------------------------------------
    def _constraints_text(self):
        """The constraints as the LLM agent's system prompt states them."""
        text = ""
        if BATTERY_RANGE_M:
            drain = ("Only flying uses battery." if BATTERY_DRAIN == "distance" else
                     f"Every round in the air uses battery, flying or not (one round = "
                     f"{self.drone_params[0].drone_velocity if getattr(self, 'drone_params', None) else 100:g} m).")
            text += (f"\nNOTE: BATTERY. A full battery lasts {BATTERY_RANGE_M:,.0f} m of flight. {drain} "
                     f"The action \"RECHARGE\" flies you to the base and charges you; a full charge from empty takes "
                     f"{BATTERY_RECHARGE_ROUNDS} rounds, you are not prompted while charging, and you continue the "
                     f"mission once charged. If your battery runs out anywhere but the base, your drone is LOST for "
                     f"the rest of the mission. Each prompt shows your battery, the battery needed to fly home, and "
                     f"for each target the battery needed to fly there and then home.\n")
        if Environment.WORK_ROUNDS:
            w = Environment.WORK_ROUNDS
            text += (f"\nNOTE: ON-SITE WORK. Reaching a target is not enough: serving it takes {w} rounds of work there. An Exclusive target "
                     f"needs one drone to work {w} rounds; a Joint target needs two drones working there together for {w} rounds; a "
                     f"Sequential target needs three different drones that each work {w} rounds. Once you start, you stay until the work "
                     f"is done. Finished work leaves NO visible trace: you cannot see that a target is complete when you arrive, and if "
                     f"nobody told you, you do the whole job again for nothing. So tell your teammates what is complete, and avoid targets "
                     f"that a teammate has probably finished.\n")
        if self.deadlines:
            text += ("\nNOTE: DEADLINES. Some targets must be completed by a given round, shown next to them. A target "
                     "completed after its deadline must still be completed, but counts as a missed deadline.\n")
        return text

    def _battery_text(self, agent):
        if not BATTERY_RANGE_M:
            return ""
        home = geo.point_distance(agent.location, HOME)
        warn = "  WARNING: RECHARGE now or you may be lost." if agent.battery_m - home < 1000 else ""
        return (f"YOUR BATTERY: {max(agent.battery_m, 0):,.0f} m of {BATTERY_RANGE_M:,.0f} m; flying home from here "
                f"uses {home:,.0f} m.{warn}\n")

    def _deadline_text(self, idx):
        d = self.deadlines.get(idx)
        if d is None:
            return ""
        left = d - self.num_rounds
        return f", deadline round {d} ({left} rounds left)" if left > 0 else f", deadline round {d} (MISSED)"

    def _drain_battery(self, agent, step_distance):
        """After a move: drain the battery and lose the drone if it is empty away from the base."""
        if not BATTERY_RANGE_M or agent.lost:
            return
        if BATTERY_DRAIN == "airtime":
            used = 0.0 if at_home(agent.location) and step_distance == 0 else max(step_distance, agent.drone_velocity)
        else:
            used = step_distance
        agent.battery_m -= used
        agent.min_battery_m = min(agent.min_battery_m, agent.battery_m)
        if agent.battery_m < -1.0 and not at_home(agent.location):
            agent.lost, agent.lost_round = True, self.num_rounds
            agent.inaction, agent.target_index, agent.velocity = True, None, [0, 0, 0]
            agent.displayed_message = "Communication Failure."
            print(f"Agent {agent.agent_index} ran out of battery at round {self.num_rounds} and is LOST.")

    def _charge(self, agent):
        """At the base with RECHARGE: charge for a round; once full, the drone is free to be prompted again."""
        if agent.target_index != "Recharge" or not at_home(agent.location):
            return
        agent.battery_m = min(BATTERY_RANGE_M, agent.battery_m + BATTERY_RANGE_M / max(BATTERY_RECHARGE_ROUNDS, 1e-9))
        if agent.battery_m >= BATTERY_RANGE_M - 1e-6:
            agent.target_index = None
            print(f"Agent {agent.agent_index} is fully charged (round {self.num_rounds}).")

    def _deadline_stats(self):
        if not self.deadlines:
            return 0, 0, 0
        missed, late = 0, 0
        for i, d in self.deadlines.items():
            done = self.completed_round.get(i, self.num_rounds if not self.environment.target_locations[i].cleared else None)
            if done is not None and done > d:
                missed += 1
                late += done - d
        return len(self.deadlines), missed, late

    # PRINT_LAUNCH_INFO -------------------------------------------------------
    def _print_launch_info(self, scenario):
        env, bar = self.environment, "=" * 78
        out = [bar, "LAUNCH INFORMATION (given to the drones once, at the start)", bar,
               f"Planner: {PLANNER_MODE}" + (f" (HTN backend {HTN_BACKEND})" if uses_hybrid_pipeline() else "")
               + f" | drones: {self.num_agents} | target type visibility: {TARGET_TYPE_VISIBILITY}",
               "Drone settings:"]
        for i, a in enumerate(self.agents):
            p = self.drone_params[i]
            out.append(f"  Agent {i}: speed {p.drone_velocity} m/round, comms quality {p.comms_quality}, "
                       f"comms range {'unlimited' if p.comms_distance == -1 else f'{p.comms_distance} m'}, "
                       f"start {a.location[0]:.0f}, {a.location[1]:.0f}")
        out.append("Channel: " + (f"bursty, mean outage {OUTAGE_ROUNDS:g} rounds, connected a share q of the time"
                                  if CHANNEL == "bursty" else "each message lost independently with probability 1 - q"))
        out.append("Completed targets: " + ("learned by being there or from a message" if COMPLETION_KNOWLEDGE == "learned"
                                            else "known to every drone at once"))
        out.append("Constraints: " + (f"battery {BATTERY_RANGE_M:,.0f} m ({BATTERY_DRAIN} drain), full recharge "
                                      f"{BATTERY_RECHARGE_ROUNDS} rounds, lost when empty away from base"
                                      if BATTERY_RANGE_M else "no battery limit")
                   + " | deadlines: " + (", ".join(f"target {i} by round {d}" for i, d in self.deadlines.items())
                                         if self.deadlines else "none"))
        brief = getattr(env, "brief", "")
        out.append("\nMISSION BRIEF:")
        out.append(brief if brief else "  (none: this run has no mission brief)")
        rule = getattr(env, "brief_rule", None)
        if any(t.site_name for t in env.target_locations):
            out.append("SITES: " + ", ".join(f"{i}={t.site_name}" for i, t in enumerate(env.target_locations)))
        if rule is not None:
            out.append(f"  [not shown to drones] rule {rule.label()}; true types: " + ", ".join(
                f"{i}={t.target_type.value}" + ("" if rule.predict_at(t.north_m, t.east_m) == t.target_type
                                                 else " (exception)")
                for i, t in enumerate(env.target_locations)))
        if uses_hybrid_pipeline():
            prior = resolve_type_prior()
            out.append(f"\nType prior: {prior}")
            snap = getattr(self.agents[0].hybrid, "prior_snapshot", None) if self.agents else None
            if prior in ("rule", "oracle") and snap:
                out.append("  Estimated drones needed (same for every drone): "
                           + ", ".join(f"{i}={n}" for i, n in sorted(snap.items())))
            if PLANNER_MODE == "hybrid":
                out.append(f"LLM stages: {HYBRID_LLM_STAGES}")
            if prior == "llm":
                out.append("  Each drone's LLM reads the brief in its first planning step; that read is printed "
                           "below when it happens.")
        else:
            out.append("\nSYSTEM PROMPT (identical for every drone; it stays first in each drone's history):")
            out.append(self.system_prompt.strip())
        out.append(bar + "\n")
        print("\n".join(out))

    def _print_launch_read(self, agent_index):
        """Once per drone, right after the hybrid launch brief read: the prompt (first drone only) and the answers."""
        agent = self.agents[agent_index]
        if (not PRINT_LAUNCH_INFO or agent_index in self.launch_read_printed
                or not getattr(agent.hybrid, "brief_read", False)):
            return
        self.launch_read_printed.add(agent_index)
        prompt = getattr(agent.hybrid, "launch_prompt", None)
        if prompt is None:
            return
        if len(self.launch_read_printed) == 1:
            print("=" * 78 + "\nLAUNCH BRIEF READ PROMPT (the same for every drone)\n--- system ---\n"
                  + prompt[0].strip() + "\n--- user ---\n" + prompt[1].strip() + "\n" + "=" * 78)
        targets = self.environment.target_locations
        snap = getattr(agent.hybrid, "prior_snapshot", {}) or {}
        right = sum(1 for i, n in snap.items() if n == targets[i].required_drones)
        print(f"[LAUNCH READ] drone {agent_index} estimates (drones needed): "
              + (", ".join(f"{i}={n}" + ("" if n == targets[i].required_drones else f" (true {targets[i].required_drones})")
                           for i, n in sorted(snap.items())) or "none")
              + (f" | {right}/{len(snap)} correct" if snap else ""))

    def get_total_distance_traveled(self):
        return sum(agent.distance_traveled for agent in self.agents)

    # Returns the average number of unnecessary vists across each target
    def get_revisit_rate(self):
        targets = self.environment.target_locations
        if not targets:
            return 0.0
        wasted_visits = sum(len(t.visitors) - t.required_drones for t in targets if len(t.visitors) > t.required_drones)
        return wasted_visits / sum(t.required_drones for t in targets)

    def get_sim_time(self):
        """Seconds from the start of the first round to the end of the last one."""
        if self.sim_start is None or self.sim_end is None:
            return 0.0
        return self.sim_end - self.sim_start

    def get_average_response_time(self):
        """Mean LLM response time over every call made by every drone (None if no calls)."""
        times = [t for agent in self.agents for t in agent.response_times]
        return sum(times) / len(times) if times else None

    def log_summary(self, success: bool, optimal=None, rule=None):
        # total_distance_traveled: Collective distance traveled by all drones
        # revisit_rate: The rate at which drones visited targets they did not need to (rough approximation of poor division of labor)
        # success: Whether or not the simulation succeeded
        # num_rounds: The number of rounds the simulation took to run (Most important for measuring agent problem solving ability)
        # comms_quality: The chance for communications within range to succeed (0-1)
        # sim_time_seconds: The total time the simulation ran, in seconds
        # avg_ttft: Average time-to-first-token for each AI call.
        # std_ttft: Std deviation of times-to-first-token.
        # avg_reasoning_s: Average time spent reasoning for each AI call.
        # std_reasoning_s: Std deviation of reasoning time.
        # avg_answer_s: Average time spent answering for each AI call.
        # std_answer_s: Std deviation of answer time.
        # avg_completion_tokens: Average tokens used for each AI call.
        # std_completion_tokens: Std deviation of completion tokens.
        # optimal_distance: Estimated optimal solution (system is not gaurenteed to find best possible solution)
        # optimal_rounds: The number of rounds the estimated optimal solution took to finish.
        # avg_distance: The average distance the drones would fly if they made decisions completely at random.
        # avg_rounds: The average number of rounds the drones would take to finish if they made decisions completely at random.
        # prompt_style: the prompt style used.
        # planning_style: the planning style used.
        # num_agents: the number of agents in the simulation
        # num_exclusive: The number of exclusive targets.
        # num_joint: The number of joint targets.
        # num_sequential: The number of sequential targets.
        # num_targets: The total number of targets.
        # num_vision_obstacles: Number of obstacles that block vision
        # area_size: Radius of the simulation area, in meters.
        # agent_speed: The maximum distance an agent can move in a round, in meters.
        # num_llm_calls: The number of times an agent was prompted
        # timeout_rate: The frequency that a model timed out.
        # invalid_json_rate: The frequency that a model output in an invalid format
        # failed_inference_chance: The chance that a drone will mistake which target a teammate is heading to
        # rule_avg_distance: The average distance of the simulations in the non-LLM, non-HTN setup. For comparison only.
        # rule_avg_rounds: The average number of rounds required in the simulations of the non-LLM, non-HTN setup. For comparison only.
        #TODO: Update this comment block
        header = ["total_distance_traveled", "revisit_rate", "success", "num_rounds", "comms_quality",
          "sim_time_seconds", "avg_ttft", "std_ttft", "avg_reasoning_s", "std_reasoning_s",
          "avg_answer_s", "std_answer_s", "avg_completion_tokens", "std_completion_tokens", "optimal_distance",
          "optimal_rounds", "rule_success_rate", "rule_avg_distance", "rule_avg_rounds", "rule_invalid_actions",
          "prompt_style", "planning_style", "num_agents",
          "num_exclusive", "num_joint", "num_sequential", "num_targets", "area_size", "agent_speed",
          "num_llm_calls", "timeout_rate", "invalid_json_rate", "num_vision_obstacles", "failed_inference_chance", "type_visibility",
          "rule_ns_per_drone_round", "htn_avg_plan_s", "htn_fallback_rate", "comms_distance", "schedule",
          "hybrid_config", "belief_queries", "belief_acc_msg", "belief_acc_obs", "belief_acc_llm", "belief_acc_memory", "htn_backend", "seed",
          "message_limit", "messages_attempted", "messages_over_limit",
          "message_chars_attempted", "avg_message_chars_attempted", "message_chars_sent", "avg_message_chars_sent",
          "llm_sees_own_location", "llm_sees_target_coords", "slot_rule", "first_round_distinct_targets",
          "redundant_assignment_rate", "llm_influenced_decisions", "llm_changed_decisions", "llm_change_rate",
          "node_questions", "node_unknown_rate", "node_failed_queries", "node_probes", "node_cover_acc", "node_type_acc",
          "brief", "type_prior", "type_prior_acc", "type_prior_coverage", "hold_timeouts",
          "brief_questions", "brief_unknown_rate", "brief_failed_queries",
          "message_encoding", "message_bits_attempted", "avg_message_bits_attempted", "message_bits_sent",
          "avg_message_bits_sent", "llm_fixes", "recalls_refused",
          "battery_range_m", "battery_drain", "recharge_rounds", "recharges", "drones_lost", "lost_rounds",
          "min_battery_m", "deadlines", "deadlines_missed", "deadline_late_rounds", "deadline_list",
          "method", "llm_stages", "channel", "outage_rounds", "connected_share", "messages_connected", "brief_mode",
          "type_right_1", "type_total_1", "type_right_2", "type_total_2", "type_right_3", "type_total_3",
          "cover_tp", "cover_fp", "cover_tn", "cover_fn", "cover_assumed_right", "cover_answers",
          "completion_knowledge", "tasks_done_round", "work_rounds", "redone_rounds"]
        

        target_types = self.environment.get_target_amounts()
        row = [
            f"{self.get_total_distance_traveled():.2f}",
            f"{self.get_revisit_rate():.4f}",
            success,
            self.num_rounds,
            self._per_agent("comms_quality"),
            f"{self.get_sim_time():.2f}",
            self._avg_stat("ttft"),
            self._std_stat("ttft"),
            self._avg_stat("reasoning_s"),
            self._std_stat("reasoning_s"),
            self._avg_stat("answer_s"),
            self._std_stat("answer_s"),
            self._avg_stat("completion_tokens"),
            self._std_stat("completion_tokens"),
            "" if optimal is None else f"{optimal.distance:.2f}",
            "" if optimal is None else optimal.rounds,
            "" if rule is None else f"{rule.success_rate:.2f}",
            "" if rule is None or rule.avg_distance is None else f"{rule.avg_distance:.2f}",
            "" if rule is None or rule.avg_rounds is None else f"{rule.avg_rounds:.2f}",
            "" if rule is None else rule.invalid_actions,
            PROMPT_STYLE,
            PLANNER_MODE,
            self.num_agents,
            target_types[0],
            target_types[1],
            target_types[2],
            sum(target_types),
            self.environment.area_size_m,
            self._per_agent("drone_velocity"),
            self._num_calls(),
            self._rate_stat("timed_out"),
            self._rate_stat("invalid_json"),
            len(self.environment.vision_obstacles),
            self._per_agent("failed_inference_chance"),
            TARGET_TYPE_VISIBILITY,
            "" if rule is None or rule.avg_ns_per_drone_round is None else f"{rule.avg_ns_per_drone_round:.0f}",
            self._avg_plan_s(),
            self._fallback_rate(),
            self._per_agent("comms_distance"),
            self.environment.SCHEDULE or "",
            self.agents[0].hybrid.cfg.label() if uses_hybrid_pipeline() else "",
            sum(a.hybrid.queries for a in self.agents) if uses_hybrid_pipeline() else "",
            self._belief_acc("msg"),
            self._belief_acc("obs"),
            self._belief_acc("llm"),
            self._belief_acc("memory"),
            HTN_BACKEND if PLANNER_MODE in ("htn_llm", "hybrid", "htn") else "",
            "" if self.seed is None else self.seed,
            "" if MESSAGE_MAX_CHARS is None else MESSAGE_MAX_CHARS,
            sum(a.messages_attempted for a in self.agents),
            sum(a.messages_over_limit for a in self.agents),
            sum(a.message_chars_attempted for a in self.agents),
            self._avg_message_chars("attempted"),
            sum(a.message_chars_sent for a in self.agents),
            self._avg_message_chars("sent"),
            SHOW_OWN_LOCATION,
            SHOW_TARGET_COORDS,
            SLOT_RULE if uses_hybrid_pipeline() else "",
            "" if self.first_round_distinct is None else self.first_round_distinct,
            f"{self.redundant_excess / self.assigned_drone_rounds:.4f}" if self.assigned_drone_rounds else "",
            *self._llm_influence(),
            *self._node_stats(),
            self.environment.brief_rule.label() if getattr(self.environment, "brief_rule", None) else "",
            resolve_type_prior() if uses_hybrid_pipeline() else "",
            *self._type_prior_stats(),
            self._hybrid_stat("hold_timeouts") if uses_hybrid_pipeline() else "",
            *self._brief_read_stats(),
            MESSAGE_ENCODING if uses_hybrid_pipeline() else "text",
            sum(a.message_bits_attempted for a in self.agents),
            self._avg_message_bits("attempted"),
            sum(a.message_bits_sent for a in self.agents),
            self._avg_message_bits("sent"),
            llm_fixes_label() if PLANNER_MODE == "llm" else "",
            sum(a.recalls_refused for a in self.agents),
            BATTERY_RANGE_M or "",
            BATTERY_DRAIN if BATTERY_RANGE_M else "",
            BATTERY_RECHARGE_ROUNDS if BATTERY_RANGE_M else "",
            sum(a.recharges for a in self.agents),
            sum(a.lost for a in self.agents),
            "|".join(str(a.lost_round) for a in self.agents if a.lost),
            f"{min(a.min_battery_m for a in self.agents):.0f}" if BATTERY_RANGE_M else "",
            *self._deadline_stats(),
            "|".join(f"{i}:{d}" for i, d in self.deadlines.items()),
            method_label(),
            HYBRID_LLM_STAGES if PLANNER_MODE == "hybrid" else "",
            CHANNEL,
            OUTAGE_ROUNDS if CHANNEL == "bursty" else "",
            f"{self.channel.share():.4f}" if self.channel and self.channel.share() is not None else "",
            sum(a.messages_connected for a in self.agents) if self.channel else "",
            self.environment.BRIEF,
            *self._type_counts(),
            *self._cover_stats(),
            COMPLETION_KNOWLEDGE,
            # Rounds until the last task was complete (num_rounds also counts the flight home and, with learned
            # completions, the time drones spend finding out that everything is done). Empty if the mission failed first.
            max(self.completed_round.values(), default=0)
            if len(self.completed_round) == len(self.environment.target_locations) else "",
            Environment.WORK_ROUNDS,
            sum(t.redone_rounds for t in self.environment.target_locations),     # drone-rounds of work on finished tasks
        ]

        append_summary_row(self.summary_log_path, header, row)

    def init_log(self):
        header = [f"agent{i}" for i in range(self.num_agents)] + \
                 [f"target{i}" for i in range(len(self.environment.target_locations))]
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    # Records the Agent decisions round-by-round. Not generally useful, but
    # possibly helpful for debugging.
    def log_round(self):
        agent_targets = [
            agent.target_index if agent.target_index is not None else -1
            for agent in self.agents
        ]

        target_visitors = []
        for target in self.environment.target_locations:
            visitor = getattr(target, "visited_by", -1)
            target_visitors.append(visitor)

        row = agent_targets + target_visitors
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    # Completion knowledge -----------------------------------------------------
    def _targets(self, agent_index):
        """The target list as this drone knows it."""
        if COMPLETION_KNOWLEDGE != "learned":
            return self.environment.target_locations
        return self.views[agent_index]

    def _nothing_left(self, agent_index):
        """Learned completions: no target is left that this drone knows of and could still help with. (A Sequential
        target it has visited needs other drones, and it may never hear that they came.)"""
        return not any(self._available(t, agent_index) for t in self._targets(agent_index))

    def _learn_by_sight(self):
        if Environment.WORK_ROUNDS:          # finished work leaves no trace: see Environment._work
            return
        for agent in self.agents:
            if agent.lost:
                continue
            for i, t in enumerate(self.environment.target_locations):
                if (t.cleared and i not in agent.known_done
                        and geo.point_distance(agent.location, t.get_location()) < VISIT_RADIUS_METERS):
                    agent.known_done.add(i)

    def _learn_from(self, agent, text, sender):
        """Take in what a received message settles for good: that its sender went home, and the completed targets."""
        if sender.inaction and not sender.lost:
            agent.gone_home.add(sender.agent_index)
        if COMPLETION_KNOWLEDGE != "learned" or text is None:
            return
        n = len(self.environment.target_locations)
        if uses_hybrid_pipeline():
            done = Codebook.decode(text, n).done
        else:
            tag = re.match(r"\[([^\]]*)\]", str(text))
            part = re.search(r"(?:^|; )done (\d+(?:,\d+)*)", tag.group(1)) if tag else None
            done = {int(i) for i in part.group(1).split(",")} if part else set()
        agent.known_done.update(i for i in done if i < n)

    def _repeat_final_messages(self):
        """Learned completions: drones that went home keep repeating their last message."""
        if COMPLETION_KNOWLEDGE != "learned":
            return
        if all(a.inaction for a in self.agents):
            return
        for agent in self.agents:
            if (agent.inaction and not agent.lost and agent.message_text and agent.message_round is not None
                    and self.num_rounds - agent.message_round >= RECALL_REPEAT_ROUNDS):
                self._send_message(agent, agent.message_text, uses_hybrid_pipeline())

    # Update all agents on the situation, ask for a new course of action (or continue the current one)
    def update_agents(self):

        self.environment.set_round(self.num_rounds)
        print(f"Round {self.num_rounds}: comms_down={self.environment.comms_down}, sensing_down={self.environment.sensing_down}, wind={self.environment.wind}")

        # Record when the simulation started
        if self.sim_start is None:
            self.sim_start = time.perf_counter()

        if self.channel is not None:
            if self.num_rounds > 0:
                self.channel.step()
            self.channel.record()
            down = [j for j, up in enumerate(self.channel.up) if not up]
            print(f"Round {self.num_rounds}: out of contact: {down if down else 'nobody'}")

        self._repeat_final_messages()

        for agent in self.agents:
            self._charge(agent)

        # Decide who should or should not reason this round
        self.teammate_views = {i: self._observe_teammate_targets(i) for i in range(self.num_agents) if not self.agents[i].inaction}
        if uses_hybrid_pipeline() and self.scenario == 1:
            # Each drone folds this round's messages and observations into its own beliefs (no LLM here)
            for i in self.teammate_views:
                self.agents[i].hybrid.observe(self._planner_scene(i), self._targets(i))
        to_prompt = [idx for idx in range(self.num_agents) if self.should_prompt(self.agents[idx])]
        print(f"Round {self.num_rounds}: prompting agents {to_prompt}")

        for idx in to_prompt:
            self.decide(idx)

        for agent in self.agents:
            t = agent.target_index
            if isinstance(t, int) and t >= 0:
                target = self._targets(agent.agent_index)[t]
                if target.cleared or (target.target_type == TargetType.SEQUENTIAL and agent.agent_index in target.visitors):
                    agent.target_index = None

        for idx in range(self.num_agents):
            if not self.agents[idx].inaction:
                self.agents[idx].last_target = self.agents[idx].target_index
        self._record_assignment_stats()

        for agent in self.agents:
            if agent.lost:
                continue
            self.update_velocity(agent)
            before = list(agent.location)
            agent.step()
            self._drain_battery(agent, geo.point_distance(before, agent.location))

        self.environment.check_visits([a for a in self.agents if not a.lost])
        for i, t in enumerate(self.environment.target_locations):
            if t.cleared and i not in self.completed_round:
                self.completed_round[i] = self.num_rounds + 1
        self._learn_by_sight()
        self.log_round()
        self.num_rounds += 1
        self.sim_end = time.perf_counter()

    # Choose this drone's action: HTN plan if enabled and within budget, otherwise the LLM
    def decide(self, agent_index: int):
        agent = self.agents[agent_index]
        update_message = self.generate_update_message(agent_index)  # always built and printed

        if uses_hybrid_pipeline() and self.scenario == 1:
            self._decide_hybrid(agent_index)
            return

        t0 = time.perf_counter()
        if PLANNER_MODE == "htn_llm" and self.scenario == 1 and not agent.delegated:
            try:
                kind, target = agent.htn.plan(agent_index,
                                              self.num_agents,
                                              self._targets(agent_index),
                                              self._planner_scene(agent_index))
                agent.plan_times.append(time.perf_counter() - t0)
                action = f"FLY {target}" if kind == "FLY" else kind
                print(f"[HTN] drone {agent_index}: {action}")
                if getattr(agent.htn, "last_tree", ""):
                    print(agent.htn.last_tree)
                reply = {"thought": "HTN plan",
                         "message": f"Executing {action}.",
                         "action": action}
                # Record the exchange so the LLM has context if this drone is delegated later
                if HISTORY_TURNS > 0:
                    agent.recent += [
                        {"role": "user", "content": update_message},
                        {"role": "assistant", "content": json.dumps({"action": action,
                                                                     "message": reply["message"]})},
                    ]
                    agent.recent = agent.recent[-2 * HISTORY_TURNS:]
                self.parse_response(json.dumps(reply), agent_index)
                return
            except (PlanningBudgetExceeded, PlanningFailed) as e:
                agent.plan_times.append(time.perf_counter() - t0)
                agent.fallbacks += 1
                print(f"[HTN] drone {agent_index}: delegating to LLM ({e})")

        actions = self._legal_actions(agent_index) if LLM_LEGAL_ACTIONS and self.scenario == 1 else None
        self.parse_response(agent.generate_response(update_message, actions), agent_index)

    def _available(self, target, agent_index):
        """Can this drone still help with the target? (The same rule that decides what its prompt lists.)"""
        return not target.cleared and not (target.target_type == TargetType.SEQUENTIAL and agent_index in target.visitors)

    def _may_recall(self, agent_index):
        """LLM_RECALL_RULE "when_done": may this drone go home for good?"""
        if COMPLETION_KNOWLEDGE == "learned":
            return self._nothing_left(agent_index)
        return all(t.cleared for t in self.environment.target_locations)

    def _legal_actions(self, agent_index):
        """LLM_LEGAL_ACTIONS: the actions the reply format offers this drone right now."""
        targets = self._targets(agent_index)
        actions = [f"FLY {i}" for i, t in enumerate(targets) if self._available(t, agent_index)] + ["IDLE"]
        if BATTERY_RANGE_M:
            actions.append("RECHARGE")
        if LLM_RECALL_RULE == "any" or self._may_recall(agent_index):
            actions.append("RECALL")
        return actions


    # Hybrid decision: beliefs (messages, observation, LLM) -> A* plan -> action + codebook message.
    # The LLM never chooses the action; if the A* search runs out of budget a greedy rule does.
    def _decide_hybrid(self, agent_index: int):
        agent = self.agents[agent_index]
        targets = self._targets(agent_index)
        scene = self._planner_scene(agent_index)

        def ask(system_prompt, user_prompt, key, ids):
            if key == "truth":       # cover_prompt "oracle" only: the one place where ground truth reaches a planner
                truth = self._actually_covered(agent_index, int(ids[0].split("_")[1]))
                agent.hybrid.last_truth = truth
                if COVER_ANSWER_ERRORS is None:
                    return truth
                rng = random.Random(f"{self.seed}:{self.num_rounds}:{agent_index}:{ids[0]}")      # its own stream: nothing else changes
                return truth != (rng.random() < COVER_ANSWER_ERRORS[0 if truth else 1])
            if key == "yesno":
                p = (agent.query_yesno(system_prompt, user_prompt, [], COVER_MODEL) if HYBRID_COVER_PROMPT == "finetuned"
                     else agent.query_yesno(system_prompt, user_prompt, coverage_examples()))
                truth = self._actually_covered(agent_index, int(ids[0].split("_")[1]))
                print(f"[COVER QUESTION] drone {agent_index} {ids[0]} (actual: {'yes' if truth else 'no'}) "
                      f"P(yes)={'unreadable' if p is None else f'{p:.3f}'}: {json.dumps(user_prompt)}")
                return p
            schema = {"covered": build_coverage_schema, "answers": build_node_schema}.get(key, build_belief_schema)(ids)
            reply = agent.query_json(system_prompt, user_prompt, key=key, schema=schema)
            if HYBRID_PRINT_BELIEFS:
                raw = agent.last_raw
                if raw.get("reasoning"):
                    print(f"[BELIEF QUERY] drone {agent_index} reasoning:\n{raw['reasoning']}")
                print(f"[BELIEF QUERY] drone {agent_index} raw output:\n{raw.get('content')}")
                print(f"[BELIEF QUERY] drone {agent_index} parsed: {self._format_beliefs(agent_index, reply)}")
            return reply

        try:
            kind, target = agent.hybrid.plan(agent_index, self.num_agents, targets, scene, ask)
            note = "hybrid plan"
        except (PlanningBudgetExceeded, PlanningFailed) as e:
            agent.fallbacks += 1
            kind, target = agent.hybrid.fallback(agent_index, targets, scene)
            note = f"greedy fallback ({e})"
        if COMPLETION_KNOWLEDGE == "learned" and kind == "IDLE" and self._nothing_left(agent_index):
            kind, target = "RECALL", None
        agent.plan_times.append(agent.hybrid.last_plan_s)
        self._print_launch_read(agent_index)

        action = f"FLY {target}" if kind == "FLY" else kind
        message = agent.hybrid.message_for(kind, target, targets, scene)
        print(f"[HYBRID] drone {agent_index}: {action} | message: {Codebook.describe(message, len(targets))!r} "
              f"({Codebook.size_bits(message)} bits) | beliefs: "
              f"{ {j: (b.target, b.source) for j, b in agent.hybrid.last_used.items()} }")
        if getattr(agent.htn, "last_tree", ""):
            print(agent.htn.last_tree)
        self._score_beliefs(agent_index)
        self._score_nodes(agent_index)
        self.parse_response(json.dumps({"thought": note, "message": message, "action": action}), agent_index, codebook=True)

    # Render a belief query's parsed reply with each belief checked against what the teammate is actually
    # doing (printing only; ground truth never reaches a planner). Green = correct, red = wrong (with the
    # actual target), yellow = not a legal belief (unknown or inactive teammate, bad value).
    def _format_beliefs(self, agent_index: int, reply):
        if isinstance(reply, dict) and isinstance(reply.get("answers"), dict):
            return self._format_nodes(agent_index, reply)
        if isinstance(reply, dict) and isinstance(reply.get("covered"), dict):
            return self._format_coverage(agent_index, reply)
        beliefs = reply.get("beliefs") if isinstance(reply, dict) else None
        if not isinstance(beliefs, dict):
            return str(reply)
        targets = self.environment.target_locations
        colors = HYBRID_COLOR_BELIEFS
        paint = (lambda code, text: f"\033[{code}m{text}\033[0m") if colors else (lambda code, text: text)

        def live(t):
            return t if isinstance(t, int) and 0 <= t < len(targets) and not targets[t].cleared else None

        parts = []
        for key, val in beliefs.items():
            entry = f"{json.dumps(str(key))}: {json.dumps(val)}"
            try:
                j = int(key)
                mate = self.agents[j] if 0 <= j < self.num_agents and j != agent_index else None
            except (TypeError, ValueError):
                mate = None
            if mate is None or mate.inaction:
                parts.append(paint("33", entry + " (invalid)"))
                continue
            if val is None or (isinstance(val, str) and val.strip().lower() in ("idle", "none", "null")):
                claimed = None
            elif isinstance(val, int) and not isinstance(val, bool) and 0 <= val < len(targets):
                claimed = live(val)
            else:
                parts.append(paint("33", entry + " (invalid)"))
                continue
            actual = live(mate.last_target)
            if claimed == actual:
                parts.append(paint("32", entry))
            else:
                parts.append(paint("31", f"{entry} (actual: {'idle' if actual is None else actual})"))
        reason = json.dumps(reply.get("reason", ""))
        return "{" + f'"reason": {reason}, "beliefs": {{' + ", ".join(parts) + "}}"

    # Did the other drones really have enough heading to target t? (ground truth, for printing and logging only)
    def _actually_covered(self, agent_index: int, t: int):
        target = self.environment.target_locations[t]
        heading = sum(1 for j, mate in enumerate(self.agents)
                      if j != agent_index and not mate.inaction and mate.last_target == t)
        return target.cleared or heading >= target.required_drones   # (complete: only asked about when learned)

    # Render a coverage query's parsed reply, each answer checked against reality:
    # green = correct, red = wrong (with the actual answer), yellow = not a legal answer.
    def _format_coverage(self, agent_index: int, reply):
        targets = self.environment.target_locations
        paint = (lambda code, text: f"\033[{code}m{text}\033[0m") if HYBRID_COLOR_BELIEFS else (lambda code, text: text)
        parts = []
        for key, val in reply["covered"].items():
            entry = f"{json.dumps(str(key))}: {json.dumps(val)}"
            try:
                t = int(key)
                legal = 0 <= t < len(targets) and not targets[t].cleared and isinstance(val, bool)
            except (TypeError, ValueError):
                legal = False
            if not legal:
                parts.append(paint("33", entry + " (invalid)"))
                continue
            actual = self._actually_covered(agent_index, t)
            if val == actual:
                parts.append(paint("32", entry))
            else:
                parts.append(paint("31", f"{entry} (actual: {'covered' if actual else 'not covered'})"))
        return "{" + f'"reason": {json.dumps(reply.get("reason", ""))}, "covered": {{' + ", ".join(parts) + "}}"

    # Grade this decision's node answers against ground truth (logging only; never reaches a planner)
    def _score_nodes(self, agent_index: int):
        agent = self.agents[agent_index]
        targets = self.environment.target_locations
        for kind, t, value in agent.hybrid.last_node_answers:
            if value is None or not 0 <= t < len(targets):
                continue
            truth = self._actually_covered(agent_index, t) if kind == "cover" else targets[t].required_drones
            if kind == "cover":
                agent.cover_counts[(bool(agent.hybrid.cover_defaults.get(t)), value, truth)] += 1
            agent.node_hits[kind][0] += int(value == truth)
            agent.node_hits[kind][1] += 1

    # Render node answers, each checked against reality: green = correct, red = wrong (with the actual answer),
    # dim = unknown, yellow = not a legal answer
    def _format_nodes(self, agent_index: int, reply):
        targets = self.environment.target_locations
        paint = (lambda code, text: f"\033[{code}m{text}\033[0m") if HYBRID_COLOR_BELIEFS else (lambda code, text: text)
        parts = []
        for key, val in reply["answers"].items():
            entry = f"{json.dumps(str(key))}: {json.dumps(val)}"
            kind, _, num = str(key).partition("_")
            t = int(num) if num.isdigit() else -1
            said = str(val).strip().lower()
            if kind == "cover" and said.isdigit():
                said = "yes" if int(said) >= HYBRID_COVER_MIN_CHANCE else "no"
            if kind not in ("cover", "type") or not 0 <= t < len(targets):
                parts.append(paint("33", entry + " (invalid)"))
            elif said == "unknown":
                parts.append(paint("2", entry))
            elif kind == "cover" and said in ("yes", "no"):
                truth = "yes" if self._actually_covered(agent_index, t) else "no"
                parts.append(paint("32", entry) if said == truth else paint("31", f"{entry} (actual: {truth})"))
            elif kind == "type" and said in ("1", "2", "3"):
                truth = str(targets[t].required_drones)
                parts.append(paint("32", entry) if said == truth else paint("31", f"{entry} (actual: {truth})"))
            else:
                parts.append(paint("33", entry + " (invalid)"))
        return "{" + f'"reason": {json.dumps(reply.get("reason", ""))}, "answers": {{' + ", ".join(parts) + "}}"

    # Pack and duplication diagnostics, every round, for every planning style
    def _record_assignment_stats(self):
        counts = Counter(a.target_index for a in self.agents
                         if not a.inaction and isinstance(a.target_index, int) and a.target_index >= 0)
        if self.num_rounds == 0:
            self.first_round_distinct = len(counts)
        for t, c in counts.items():
            self.redundant_excess += max(0, c - self.environment.target_locations[t].slots_remaining())
            self.assigned_drone_rounds += c

    def _hybrid_stat(self, key):
        return sum(a.hybrid.stats[key] for a in self.agents)

    # How often LLM-supplied information was in the planner's inputs, and how often it changed the move
    def _llm_influence(self):
        if not uses_hybrid_pipeline():
            return ["", "", ""]
        influenced, changed = self._hybrid_stat("llm_influenced"), self._hybrid_stat("llm_changed")
        return [influenced, changed, f"{changed / influenced:.4f}" if influenced else ""]

    def _node_stats(self):
        if not uses_hybrid_pipeline():
            return [""] * 6
        asked = self._hybrid_stat("node_questions")

        def acc(kind):
            hits = sum(a.node_hits[kind][0] for a in self.agents)
            total = sum(a.node_hits[kind][1] for a in self.agents)
            return f"{hits / total:.4f}" if total else ""
        return [asked, f"{self._hybrid_stat('node_unknown') / asked:.4f}" if asked else "",
                self._hybrid_stat("node_failed"), self._hybrid_stat("probes"), acc("cover"), acc("type")]

    # Accuracy and coverage of the type estimates each drone started with (rule, oracle or the LLM's reading)
    # The launch brief read: questions asked, share answered "unknown" (or unparseable), failed calls
    def _brief_read_stats(self):
        if not uses_hybrid_pipeline():
            return ["", "", ""]
        asked = self._hybrid_stat("brief_questions")
        return [asked, f"{self._hybrid_stat('brief_unknown') / asked:.4f}" if asked else "",
                self._hybrid_stat("brief_failed")]

    def _type_counts(self):
        """Starting type estimates by true need: right and total for tasks needing 1, 2 and 3 drones."""
        targets, right, total = self.environment.target_locations, Counter(), Counter()
        snaps = [a.hybrid.prior_snapshot for a in self.agents
                 if uses_hybrid_pipeline() and a.hybrid.prior_snapshot is not None]
        for snap in snaps:
            for i, t in enumerate(targets):          # a site the LLM left "unknown" counts as needing one drone
                total[t.required_drones] += 1
                right[t.required_drones] += int(snap.get(i, UNKNOWN_SLOT_GUESS) == t.required_drones)
        return [x for n in (1, 2, 3) for x in ((right[n], total[n]) if snaps else ("", ""))]

    def _cover_stats(self):
        """In-flight coverage answers against the truth ("yes" = covered is the positive class), and how often what
        the planner had assumed before asking was already right on the same questions."""
        if not uses_hybrid_pipeline():
            return [""] * 6
        c = Counter()
        for a in self.agents:
            c.update(a.cover_counts)
        n = lambda said, truth: sum(v for (_, s, t), v in c.items() if s == said and t == truth)
        return [n(True, True), n(True, False), n(False, False), n(False, True),
                sum(v for (assumed, _, t), v in c.items() if assumed == t), sum(c.values())]

    def _type_prior_stats(self):
        targets = self.environment.target_locations
        snaps = [a.hybrid.prior_snapshot for a in self.agents
                 if uses_hybrid_pipeline() and a.hybrid.prior_snapshot is not None]
        if not snaps or not targets:
            return ["", ""]
        total = sum(len(s) for s in snaps)
        hits = sum(1 for s in snaps for t, n in s.items() if 0 <= t < len(targets) and n == targets[t].required_drones)
        return [f"{hits / total:.4f}" if total else "", f"{total / (len(snaps) * len(targets)):.4f}"]

    # Compare the beliefs a drone just planned with against what its teammates are actually doing.
    # Ground truth is read here for logging only and never reaches a planner.
    def _score_beliefs(self, agent_index: int):
        agent = self.agents[agent_index]
        targets = self.environment.target_locations

        def live(t):
            return t if isinstance(t, int) and 0 <= t < len(targets) and not targets[t].cleared else None

        for j, belief in agent.hybrid.last_used.items():
            hit = live(belief.target) == live(self.agents[j].last_target)
            stat = agent.belief_hits.setdefault(belief.source, [0, 0])
            stat[0] += int(hit)
            stat[1] += 1

        # LLM coverage judgments the plan used count toward belief_acc_llm
        for t, judgment in agent.hybrid.last_used_coverage.items():
            stat = agent.belief_hits.setdefault("llm", [0, 0])
            stat[0] += int(judgment.covered == self._actually_covered(agent_index, t))
            stat[1] += 1

    # Interpret the response, search for which target the agent wants to head toward
    def parse_response(self, response: str, agent_index: int, codebook: bool = False):
        if response is None:
            print("WARNING: Response is None!")
            return
        print(response)
        print()

        agent = self.agents[agent_index]
        data = extract_json_object(response)
        if data is None:
            print(f"Invalid JSON response (tail): {response[-300:]}")
            return

        #IDLE: Set velocity to zero.
        #FLY X: Set velocity to fly to target X
        #RECALL: Set inaction to True, set velocity to go back to start.
        action = str(data.get("action", ""))
        if action == "IDLE":
            agent.target_index = None
        elif action == "RECALL":
            if (PLANNER_MODE == "llm" and LLM_RECALL_RULE == "when_done"
                    and not self._may_recall(agent_index)):
                print(f"Agent {agent_index} tried to RECALL with targets incomplete; refused, idling.")
                agent.recalls_refused += 1
                agent.recall_refused_round = self.num_rounds
                agent.target_index = None
            else:
                agent.target_index = "Home"
                agent.inaction = True
        elif action == "RECHARGE" and BATTERY_RANGE_M:
            if agent.target_index != "Recharge":
                agent.recharges += 1
            agent.target_index = "Recharge"
        elif action.startswith("FLY "):
            try:
                index = int(action.removeprefix("FLY "))
                if 0 <= index < len(self.environment.target_locations):
                    t = self._targets(agent_index)[index]
                    if t.cleared or (t.target_type == TargetType.SEQUENTIAL and agent_index in t.visitors):
                        print(f"Agent {agent_index} chose unavailable target {index}; idling.")
                        agent.target_index = None
                    else:
                        agent.target_index = index
                else:
                    print(f"Agent {agent_index} gave out-of-range FLY index: {index}")
            except ValueError:
                print(f"Agent {agent_index} gave malformed FLY action: {action!r}")
        else:
            print(f"Agent {agent_index} gave unrecognized action: {action!r}")

        if PLANNER_MODE == "llm" and LLM_CLAIM_TAGS and not codebook:
            text = str(data.get("message", ""))
            if LLM_FIT_MESSAGES:
                text = text[:llm_text_limit()]
            data["message"] = f"{self._claim_tag(agent_index, len(text))} {text}".rstrip()

        self._send_message(agent, str(data.get("message", "")), codebook)

    def _send_message(self, agent, message, codebook):
        # Messages: count every attempt, and every attempt over the size limit. A binary codebook message is
        # measured in bits (limit 8 x MESSAGE_MAX_CHARS bits), anything else in characters.
        binary = codebook and Codebook.is_binary(message)
        if binary:
            limit = None if MESSAGE_MAX_CHARS is None else 8 * MESSAGE_MAX_CHARS
            size = len(message)
        else:
            limit = MESSAGE_MAX_CHARS
            size = len(message)
        over_limit = limit is not None and size > limit
        out = message[:limit] if over_limit else message
        agent.messages_attempted += 1
        agent.message_chars_attempted += -(-size // 8) if binary else size
        agent.message_bits_attempted += size if binary else Codebook.size_bits(message)
        if over_limit:
            agent.messages_over_limit += 1
        if not (over_limit and MESSAGE_OVERFLOW == "drop"):
            agent.messages_sent += 1
            agent.message_chars_sent += -(-len(out) // 8) if binary else len(out)
            agent.message_bits_sent += len(out) if binary else Codebook.size_bits(out)
        if self.channel is not None:
            self._broadcast(agent, None if over_limit and MESSAGE_OVERFLOW == "drop" else out)
        elif (self.environment.comms_down or random.random() >= agent.comms_quality
                or (over_limit and MESSAGE_OVERFLOW == "drop")):
            agent.displayed_message = "Communication Failure."
            agent.message_text = out
        else:
            agent.displayed_message = agent.message_text = out
            for mate in self.agents:
                if mate is not agent and (agent.comms_distance == -1 or geo.geometric_mean_3d(
                        *agent.location, *mate.location) <= agent.comms_distance):
                    self._learn_from(mate, out, agent)
        agent.message_round = self.num_rounds

    # Bursty channel -----------------------------------------------------------
    def _linked(self, i, j):
        """Can drones i and j reach each other this round?"""
        a, b = self.agents[i], self.agents[j]
        return (self.channel.up[i] and self.channel.up[j] and not a.lost and not b.lost and not self.environment.comms_down
                and (b.comms_distance == -1
                     or geo.geometric_mean_3d(*b.location, *a.location) <= b.comms_distance))

    def _broadcast(self, agent, text):
        """Deliver a message to every teammate in contact right now; for the others it is lost for good."""
        me = agent.agent_index
        agent.message_text = text
        agent.displayed_message = text if text is not None else "Communication Failure."
        if text is None or not self.channel.up[me] or self.environment.comms_down:
            return
        agent.messages_connected += 1
        for j, mate in enumerate(self.agents):
            if j != me and self._linked(j, me):
                mate.inbox[me] = (text, self.num_rounds)
                self._learn_from(mate, text, agent)

    def _heard_now(self, i, j):
        """What drone i currently has from teammate j: its latest message if i received that one and both are in
        contact, the failure notice if they are in contact but i missed the latest one, None when out of contact."""
        if not self._linked(i, j):
            return None
        mate, got = self.agents[j], self.agents[i].inbox.get(j)
        if got is not None and got[1] == mate.message_round and got[0] == mate.message_text:
            return got[0]
        return None if mate.message_round is None else "Communication Failure."

    # Set velocity to go towards the target.
    # TODO: change velocity based on how much time the agent spent thinking?
    def update_velocity(self, agent):
        agent.velocity = compute_velocity(agent, self.environment, getattr(self.environment, "wind", (0.0, 0.0)))

    # Generate the message updating the agent on the status of the mission
    def generate_update_message(self, agent_index: int):
        agent = self.agents[agent_index]
        update_message = ""

        print(f"Message sent to Agent {agent_index}:")

        match self.scenario:
            case 0:
                target_loc = self.environment.target_locations[0].get_location()
                update_message = (
                    f"YOUR LOCATION: X={agent.location[0]:.1f}m, Y={agent.location[1]:.1f}m.\n"
                    f"TARGET LOCATION: X={target_loc[0]:.1f}m, Y={target_loc[1]:.1f}m.\n"
                )
            case 1:
                mates = ", ".join(str(j) for j in range(self.num_agents) if j != agent_index)
                if True:#PROMPT_STYLE == "tos": TODO: The agents will sometimes waste tokens trying to find out what their agent number is, maybe this will fix it
                    update_message += f"You are **agent {agent_index}**; your teammates are agents {mates}.\n"
                if SHOW_OWN_LOCATION:
                    update_message += f"YOUR LOCATION: X={agent.location[0]:.1f}m, Y={agent.location[1]:.1f}m\n"
                update_message += f"ROUND: {self.num_rounds}\n" if self.deadlines else ""
                update_message += self._battery_text(agent)

                # Which teammates can see each other
                views = self.teammate_views.get(agent_index) or self._observe_teammate_targets(agent_index)

                # Teammates
                for idx in range(len(self.agents)):
                    if idx == agent_index or idx in agent.gone_home:
                        continue
                   
                    teammate = self.agents[idx]
                    teammate_location = teammate.location
                    # Teammate direction
                    if OBSERVATION:
                        seen = views[idx]
                        if seen == "blocked" or seen == -1 or seen == "sensor_failure":
                            teammate_target = "Unknown"
                        elif seen is None:
                            teammate_target = "None (idle)"
                        else:
                            teammate_target = self._target_name(seen, self.environment.target_locations[seen], agent_index)
                        update_message += f"TEAMMATE {idx} IS HEADING TO TARGET: {teammate_target}\n"

                    # Teammate message
                    if self.channel is not None:
                        got = agent.inbox.get(idx)
                        if self._heard_now(agent_index, idx) not in (None, "Communication Failure."):
                            ago = self.num_rounds - got[1]
                            age = "this round" if ago == 0 else f"{ago} round{'s' if ago != 1 else ''} ago"
                            update_message += f"TEAMMATE {idx} SAYS (sent {age}): {got[0]}\n"
                        elif got is not None:
                            ago = self.num_rounds - got[1]
                            update_message += (f"TEAMMATE {idx} cannot be heard. Last message received from it (sent {ago} "
                                               f"round{'s' if ago != 1 else ''} ago, may be out of date): {got[0]}\n")
                        else:
                            update_message += f"TEAMMATE {idx} cannot be heard. Nothing received from it so far.\n"
                    elif teammate.comms_quality > 0.0:
                        if self.environment.comms_down:
                            update_message += f"TEAMMATE {idx} SAYS: Communication Failure.\n"
                        elif (teammate.comms_distance == -1 or
                            geo.geometric_mean_3d(*teammate_location, *agent.location) <= teammate.comms_distance):
                            age = ""
                            if LLM_MESSAGE_AGE and teammate.message_round is not None:
                                ago = self.num_rounds - teammate.message_round
                                age = " (sent this round)" if ago == 0 else f" (sent {ago} round{'s' if ago != 1 else ''} ago)"
                            update_message += f"TEAMMATE {idx} SAYS{age}: {teammate.displayed_message}\n"
                        else:
                            update_message += f"No message received from TEAMMATE {idx}\n"

                learned, targets = COMPLETION_KNOWLEDGE == "learned", self._targets(agent_index)
                state = "not known to be complete" if learned else "INCOMPLETE"
                all_targets_visited = all(t.visited for t in targets)
                if not all_targets_visited:
                    update_message += "\n"

                    # Theory of Scene would encourage a specific format
                    if PROMPT_STYLE == "tos":
                        slot_number = 0  # continues across tasks, starting at 0
                        for idx, target in enumerate(targets):
                            if target.visited:
                               # update_message += f"TASK {idx} COMPLETE\n"
                               pass
                            else: # TODO: EXPERIMENTAL, update TOS prompting to account for unknown target types
                                update_message += f"TASK {idx} ({target.target_type.value}): INCOMPLETE\n"
                                if SHOW_TARGET_COORDS:
                                    distance = geo.point_distance(agent.location, target.get_location())
                                    update_message += (f"    Location: X={target.north_m:.1f}m, Y={target.east_m:.1f}m, "
                                                      f"{distance:.0f} meters away\n")
                                claimants = [a.agent_index for a in self.agents
                                             if a.last_target == idx and not a.inaction]
                                for i in range(target.required_drones):
                                    holder = f"Agent {claimants[i]}" if i < len(claimants) else "Unclaimed"
                                    update_message += f"    {holder}\n"
                                    #update_message += f"    Slot {self.number_to_letters(slot_number)}: {holder}\n"
                                    slot_number += 1

                    # If Theory of Scene is not being used, use a more generic format
                    else:
                        update_message += ("The following targets are not known to be complete:\n" if learned
                                           else "The following targets have yet to be visited:\n")
                        available = 0
                        claims = self._heard_claims(agent_index) if PLANNER_MODE == "llm" and LLM_CLAIM_TAGS else {}
                        for idx, target in enumerate(targets):
                            if target.visited:
                                pass
                                #update_message += f"Target {idx} has been cleared, choose another target.\n"

                            elif not (target.target_type == TargetType.SEQUENTIAL and agent_index in target.visitors):
                                available += 1
                                name = f"{target.site_name}, " if target.site_name else ""
                                update_message += (f"Target {idx} ({name}{self._type_text(target, agent_index)}): {state}"
                                                   + self._deadline_text(idx))
                                if PLANNER_MODE == "llm" and LLM_CLAIM_TAGS and claims.get(idx):
                                    update_message += " <- " + "; ".join(self._claim_text(*c) for c in claims[idx])
                                if PLANNER_MODE == "llm" and LLM_SHOW_STATUS:
                                    update_message += self._status_text(agent, idx, target, claims.get(idx, []))
                                update_message += "\n"
                                if SHOW_TARGET_COORDS:
                                    distance = geo.point_distance(agent.location, target.get_location())
                                    trip = ""
                                    if BATTERY_RANGE_M:
                                        trip = (f", there and then home uses "
                                                f"{distance + geo.point_distance(target.get_location(), HOME):,.0f} m")
                                    update_message += (f"    Location: X={target.north_m:.1f}m, Y={target.east_m:.1f}m, "
                                                       f"{distance:.0f} meters away{trip}\n")
                            elif LLM_SHOW_VISITED_OPEN and PLANNER_MODE == "llm":
                                left = target.required_drones - 1      # it only knows of its own visit
                                if learned:       # it cannot know how many teammates came after it
                                    update_message += (f"Target {idx} (Sequential): you have already visited it; the rest is up "
                                                       f"to your teammates. FLY {idx} is not available to you.\n")
                                    continue
                                update_message += (f"Target {idx} (Sequential): INCOMPLETE, but you have already visited it; "
                                                   f"it needs {left} drones other than you, some of whom may have been there already. "
                                                   f"FLY {idx} is not available to you.\n")
                        if LLM_SHOW_COMPLETED and PLANNER_MODE == "llm":
                            update_message += self._completed_text(agent)
                        if LLM_SHOW_VISITED_OPEN and PLANNER_MODE == "llm" and not available:
                            update_message += ("Nothing is left that you can help with. You should now RECALL.\n" if learned
                                               else "Every incomplete target needs drones other than you. IDLE until your "
                                                    "teammates finish them, then RECALL.\n")
                    if (PLANNER_MODE == "llm" and agent.recall_refused_round is not None
                            and self.num_rounds - agent.recall_refused_round <= 1):
                        update_message += ("\nYour RECALL was refused: targets are still incomplete. RECALL is only "
                                           "accepted once every target is complete.\n")

                else:
                    update_message += (
                        "\nAll targets have been visited. The mission is not complete until every drone is back at "
                        "its start location, and IDLE does not move you there. You should now RECALL.\n"
        
                    )

        print(update_message)
        print("End AI prompt\n")
        return update_message

    # LLM_SHOW_STATUS: the two checks the planner makes for itself, done for the LLM agent as well
    def _status_text(self, agent, idx, target, claims):
        text = ""
        coming = {who for who, _, how, _ in claims if not how.startswith("report ")}
        if coming:
            # Drones needed in total, as far as the messages and this drone's own visits tell
            told = [more if how.startswith("report ") else 1 + more for _, _, how, more in claims]
            if type_is_known(target, agent.agent_index):
                need, sure = target.required_drones, True
            else:
                need, sure = max(told), max(told) > 1
            if len(coming) >= need:
                text += (" [ALREADY COVERED by your teammates: choose another target]" if sure else
                         " [a teammate is already on its way: choose another target unless this one needs several drones]")
        if BATTERY_RANGE_M:
            trip = geo.point_distance(agent.location, target.get_location()) + geo.point_distance(target.get_location(), HOME)
            if trip > agent.battery_m:
                text += " [OUT OF REACH on your battery: RECHARGE first]"
        return text

    # LLM_CLAIM_TAGS: the tag in front of a drone's message, from what that drone knows.
    #   [AT T: Joint, needs 1 more]        standing at an incomplete Joint target it has seen (whatever it chose)
    #   [FLY T: Sequential, needs K more]  heading to a target it knows needs K more drones besides itself
    #   [FLY T]  [IDLE]  [RECALL]
    # followed by up to LLM_TAG_REPORTS other incomplete multi-drone targets it knows, e.g. "; 5 Sequential needs 2"
    def _claim_tag(self, agent_index, text_len=0):
        head = self._claim_head(agent_index)
        own = re.match(r"(?:FLY|AT) (\d+)", head)
        own = int(own.group(1)) if own else None
        reports = []
        for idx, t in enumerate(self._targets(agent_index)):
            if (idx == own or t.cleared or t.target_type == TargetType.EXCLUSIVE
                    or not type_is_known(t, agent_index)):
                continue
            need = 2      # Joint: two together; Sequential: two more besides this drone (it only knows its own visit)
            if need > 0:
                reports.append(f"{idx} {t.target_type.value} needs {need}")
        tag = [head]
        if COMPLETION_KNOWLEDGE == "learned" and self.agents[agent_index].known_done:
            done, room = sorted(self.agents[agent_index].known_done), math.inf
            if LLM_FIT_MESSAGES and MESSAGE_MAX_CHARS is not None:
                room = MESSAGE_MAX_CHARS - text_len - len(f"[{head}; done ] ")
            while done and len(",".join(map(str, done))) > room:
                done.pop(0)
            if done:
                tag.append("done " + ",".join(map(str, done)))
        for report in reports[:LLM_TAG_REPORTS]:
            if (LLM_FIT_MESSAGES and MESSAGE_MAX_CHARS is not None
                    and len("[" + "; ".join(tag + [report]) + "] ") + text_len > MESSAGE_MAX_CHARS):
                break
            tag.append(report)
        return "[" + "; ".join(tag) + "]"

    def _claim_head(self, agent_index):
        agent, targets = self.agents[agent_index], self._targets(agent_index)
        for idx, t in enumerate(targets):
            if (not t.cleared and t.target_type == TargetType.JOINT and type_is_known(t, agent_index)
                    and geo.point_distance(agent.location, t.get_location()) < VISIT_RADIUS_METERS):
                return f"AT {idx}: Joint, needs 1 more"
        idx = agent.target_index
        if agent.target_index == "Home":
            return "RECALL"
        if agent.target_index == "Recharge":
            return "RECHARGE"
        if not (isinstance(idx, int) and idx >= 0):
            return "IDLE"
        t = targets[idx]
        if type_is_known(t, agent_index) and t.target_type != TargetType.EXCLUSIVE:
            more = 1 if t.target_type == TargetType.JOINT else max(0, t.required_drones - len(t.visitors) - 1)
            if more:
                return f"FLY {idx}: {t.target_type.value}, needs {more} more"
        return f"FLY {idx}"

    # LLM_CLAIM_TAGS: target -> [(teammate, rounds ago, "flying"/"waiting", more drones needed besides it)] from the
    # tags of messages this drone receives (same reception rules as the TEAMMATE SAYS lines)
    def _heard_claims(self, agent_index):
        agent, claims = self.agents[agent_index], {}
        if self.environment.comms_down:
            return claims
        for idx, teammate in enumerate(self.agents):
            if idx == agent_index or teammate.comms_quality <= 0.0:
                continue
            if self.channel is not None:       # the last message received, while a claim in it can still be believed
                text, sent = agent.inbox.get(idx, ("", self.num_rounds))
                if idx in agent.gone_home or (self.num_rounds - sent >= HYBRID_MEMORY_TTL
                                         and self._heard_now(agent_index, idx) != text):
                    continue
            elif not (teammate.comms_distance == -1 or
                      geo.geometric_mean_3d(*teammate.location, *agent.location) <= teammate.comms_distance):
                continue
            else:
                text = teammate.displayed_message
                sent = teammate.message_round if teammate.message_round is not None else self.num_rounds
            tag = re.match(r"\[([^\]]*)\]", str(text))
            if not tag:
                continue
            ago = self.num_rounds - sent
            parts = tag.group(1).split("; ")
            m = re.fullmatch(r"(FLY|AT) (\d+)(?:: \w+, needs (\d+) more)?", parts[0])
            if m:
                claims.setdefault(int(m.group(2)), []).append(
                    (idx, ago, "waiting" if m.group(1) == "AT" else "flying", int(m.group(3) or 0)))
            for part in parts[1:]:
                r = re.fullmatch(r"(\d+) (Joint|Sequential) needs (\d+)", part)
                if r:
                    claims.setdefault(int(r.group(1)), []).append((idx, ago, "report " + r.group(2), int(r.group(3))))
        return claims

    @staticmethod
    def _claim_text(who, ago, how, more):
        when = "sent this round" if ago == 0 else "sent 1 round ago" if ago == 1 else f"sent {ago} rounds ago"
        if how.startswith("report "):
            return (f"teammate {who} reports it is {how[7:]} and needs {more} more drone{'s' if more != 1 else ''} "
                    f"({when})")
        if how == "waiting":
            return f"teammate {who} is waiting here and needs {more} more drone{'s' if more != 1 else ''} ({when})"
        if more:
            return (f"teammate {who} is flying here; it needs {more} more drone{'s' if more != 1 else ''} besides "
                    f"teammate {who} ({when})")
        return f"teammate {who} is flying here ({when})"

    # LLM_SHOW_COMPLETED: which targets are done, and whether this drone is standing at one of them
    def _completed_text(self, agent):
        targets = self._targets(agent.agent_index)
        done = [idx for idx, t in enumerate(targets) if t.visited]
        text = ""
        if done:
            text += f"Completed targets (nothing left to do there; do not fly to them): {', '.join(map(str, done))}\n"
        here = [idx for idx, t in enumerate(targets)
                if geo.point_distance(agent.location, t.get_location()) < VISIT_RADIUS_METERS]
        for idx in here:
            if targets[idx].visited:
                text += f"You are at Target {idx}, which is already complete. Choose another target.\n"
        heading = agent.target_index
        if isinstance(heading, int) and heading >= 0 and targets[heading].visited and heading not in here:
            text += f"Target {heading}, which you were heading to, has been completed. Choose another target.\n"
        return text

    # Utility for certain styles of prompt
    def number_to_letters(self, n: int) -> str:
        if n < 0:
            raise ValueError("n must be non-negative")
        result = ""
        n += 1  # shift to 1-indexed for bijective base-26
        while n > 0:
            n, remainder = divmod(n - 1, 26)
            result = chr(ord('A') + remainder) + result
        return result


    # Return an array of arrays, representing the location of all agents.
    def get_agent_locations(self):
        locations = []
        for agent in self.agents:
            locations.append(agent.location)
        return locations

    # Check if the agents all decided to go home and do nothing
    def check_stalled(self):
        return all(agent.inaction for agent in self.agents)

    # Decide whether or not the agent should reason this round
    def should_prompt(self, agent) -> bool:
        # Recalled/inactive agents are never prompted
        if agent.inaction or agent.target_index in ("Home", "Recharge"):
            return False
        if self._working(agent):
            return False

        # The agent is doing nothing: never assigned (-1) or chose IDLE (None)
        # Always prompt idle agents
        if agent.target_index is None or agent.target_index == -1:
            return True

        target = self._targets(agent.agent_index)[agent.target_index]

        # Arrived at its intended location, needs a new target
        if geo.point_distance(agent.location, target.get_location()) < VISIT_RADIUS_METERS:
            return True

        if target.cleared:
            return True

        # Target no longer needs this drone (already cleared, or too many drones assigned)
        return self._is_surplus(agent, target)

    def _working(self, agent):
        """On-site work: is this drone in the middle of a job it does not know to be pointless? It is asked once when it
        starts (so its message can say what kind of task it found) and then left to finish."""
        i = agent.target_index
        if not Environment.WORK_ROUNDS or not isinstance(i, int) or i < 0 or i in agent.known_done:
            return False
        target, me = self.environment.target_locations[i], agent.agent_index
        at = lambda a: a.target_index == i and geo.point_distance(a.location, target.get_location()) < VISIT_RADIUS_METERS
        if not at(agent) or me not in target.seen or me in target.visitors:
            return False
        if target.target_type == TargetType.JOINT:
            return any(a is not agent and not a.lost and i not in a.known_done and at(a) for a in self.agents)
        return target.progress.get(me, 0) >= 2

    # Check if there is no need for the given agent to go to the given target
    # Mostly important for if there are too many drones going to one target.
    def _is_surplus(self, agent, target) -> bool:
        me = agent.agent_index
        # A drone knows its own visit history
        if target.target_type == TargetType.SEQUENTIAL and me in target.visitors:
            return True

        # Slots come from the type only if the drone knows it; otherwise use the guess
        hybrid = uses_hybrid_pipeline()
        if hybrid:     # the true type when known, else what this drone learned from teammates or estimated
            slots = agent.hybrid.need_for(agent.target_index, self._targets(me),
                                          lambda t: type_is_known(t, me))
        else:
            slots = target.required_drones if type_is_known(target, me) else UNKNOWN_SLOT_GUESS

        # Rivals are teammates this drone believes are heading to the same target
        # (hybrid: beliefs built from messages, observation and LLM estimates)
        views = agent.hybrid.fresh_claims() if hybrid else self.teammate_views.get(me, {})
        rivals = [me] + [i for i, t in views.items()
                         if t == agent.target_index and not self.agents[i].inaction]
        if len(rivals) <= slots:
            return False

        # Teammate locations aren't visible to the drone, so the lowest indices keep the target
        rivals.sort()
        return me not in rivals[:slots]


    def _type_text(self, target, agent_index):
        return target.target_type.value if type_is_known(target, agent_index) else "type unknown"

    def _target_name(self, idx, target, agent_index):
        if type_is_known(target, agent_index):
            return f"{target.target_type.value} {idx}"
        return f"Target {idx}"

    def _observe_teammate_targets(self, agent_index):
        """What this drone can infer about each active teammate's target:
        a target index, None (idle), -1 (unknown), or "blocked" (no line of sight).
        Noise is applied here, once per round."""
        me = self.agents[agent_index]
        seen = {}
        for idx, mate in enumerate(self.agents):
            if idx == agent_index or idx in me.gone_home:
                continue
            if self.environment.sensing_down or (not OBSERVATION):
                seen[idx] = "sensor_failure"
                continue
            if not self.environment.has_line_of_sight(me.location, mate.location):
                seen[idx] = "blocked"
                continue
            last = mate.last_target
            if random.random() < me.failed_inference_chance:
                last = random.randrange(len(self.environment.target_locations))
            seen[idx] = last
        return seen

    def _received_messages(self, agent_index):
        """What this drone hears from each active teammate: their displayed message, the failure
        notice during an outage, or None when out of range / silent. Same rules the prompt applies."""
        me = self.agents[agent_index]
        heard = {}
        for idx, mate in enumerate(self.agents):
            if idx == agent_index or idx in me.gone_home:
                continue
            if self.channel is not None:
                heard[idx] = self._heard_now(agent_index, idx)
            elif mate.comms_quality <= 0.0:
                heard[idx] = None
            elif self.environment.comms_down:
                heard[idx] = "Communication Failure."
            elif (mate.comms_distance == -1 or
                  geo.geometric_mean_3d(*mate.location, *me.location) <= mate.comms_distance):
                heard[idx] = mate.displayed_message
            else:
                heard[idx] = None
        return heard

    def _planner_scene(self, agent_index):
        agent = self.agents[agent_index]
        views = self.teammate_views.get(agent_index) or self._observe_teammate_targets(agent_index)
        return {
            "location": tuple(agent.location),
            "velocity": agent.drone_velocity,
            "teammate_targets": views,   # same noisy, line-of-sight-filtered view the prompt shows
            "type_known": lambda t: type_is_known(t, agent_index),
            "messages": self._received_messages(agent_index),
            "round": self.num_rounds,
            "my_target": agent.last_target,
            "brief": getattr(self.environment, "brief", ""),
            "battery_m": agent.battery_m,
            "battery_full_m": BATTERY_RANGE_M,
            "recharge_rounds": BATTERY_RECHARGE_ROUNDS,
            "battery_drain": BATTERY_DRAIN,
            "deadlines": self.deadlines,
            "service": self._service(agent_index),
        }

    def _service(self, agent_index):
        """On-site work left for this drone at each target, in rounds ({} without on-site work)."""
        work = Environment.WORK_ROUNDS
        return {i: work - t.progress.get(agent_index, 0) for i, t in enumerate(self.environment.target_locations)} if work else {}


# Statistical helper functions
    def _avg_stat(self, key):
        vals = [s[key] for a in self.agents for s in a.call_stats if s.get(key) is not None]
        return "" if not vals else f"{sum(vals)/len(vals):.3f}"

    def _std_stat(self, key):
        vals = [s[key] for a in self.agents for s in a.call_stats if s.get(key) is not None]
        return "" if len(vals) < 2 else f"{statistics.stdev(vals):.3f}"

    def _num_calls(self):
        return sum(len(a.call_stats) for a in self.agents)

    def _rate_stat(self, key):
        total = self._num_calls()
        if total == 0:
            return ""
        count = sum(1 for a in self.agents for s in a.call_stats if s.get(key))
        return f"{count / total:.4f}"

    def _avg_plan_s(self):
        vals = [t for a in self.agents for t in a.plan_times]
        return "" if not vals else f"{sum(vals) / len(vals):.6f}"

    # Fraction of planned-on teammate beliefs from this source that matched what the teammate was doing
    def _belief_acc(self, source):
        if not uses_hybrid_pipeline():
            return ""
        hits = sum(a.belief_hits.get(source, [0, 0])[0] for a in self.agents)
        total = sum(a.belief_hits.get(source, [0, 0])[1] for a in self.agents)
        return "" if not total else f"{hits / total:.4f}"

    # Average message length in characters: "attempted" = as written, "sent" = what went out after the size limit
    def _avg_message_chars(self, kind):
        attempted = kind == "attempted"
        total = sum(a.message_chars_attempted if attempted else a.message_chars_sent for a in self.agents)
        count = sum(a.messages_attempted if attempted else a.messages_sent for a in self.agents)
        return "" if not count else f"{total / count:.2f}"

    # Average message size in bits: "attempted" = as written, "sent" = what went out after the size limit
    def _avg_message_bits(self, kind):
        attempted = kind == "attempted"
        total = sum(a.message_bits_attempted if attempted else a.message_bits_sent for a in self.agents)
        count = sum(a.messages_attempted if attempted else a.messages_sent for a in self.agents)
        return "" if not count else f"{total / count:.2f}"

    def _fallback_rate(self):
        total = sum(len(a.plan_times) for a in self.agents)
        return "" if not total else f"{sum(a.fallbacks for a in self.agents) / total:.4f}"

    def _per_agent(self, attr):
        vals = [getattr(a, attr) for a in self.agents]
        return vals[0] if len(set(vals)) == 1 else "|".join(str(v) for v in vals)
