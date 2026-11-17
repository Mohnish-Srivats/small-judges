"""Hybrid judge (Configs C and D): code decides the rules it can, the LLM judges the rest.

    from judges.hybrid_judge import hybrid_judge
    result, extra = hybrid_judge(backend, "output_spec", load_rules("output_spec"), messages,
                                 order=None, conv_first=False, mask_ids=False, gate=False)

1. judges/structural_checks.py runs on the trace. Every rule it settles (violated / ok /
   not_applicable) is owned by code; a rule it returns as "unsure" goes to the LLM.
2. The LLM gets AgentPex's prompt (judges/llm_judge.py, unchanged) listing only the rules code
   did not settle. The shuffled-rule-order and conversation-first variants keep working: the
   variant's rule order is filtered to the LLM's rules.
3. Final flags = code's violated rules + the LLM's flags. The score is the LLM's score.

Two optional steadiers (config `hybrid_options`), both deterministic:
  mask_ids  replace user, reservation and payment IDs with neutral labels (USER_1, RES_1,
            gift_card_ID1, ...) numbered by first appearance, before the LLM sees the trace. A
            consistent rename of the IDs then gives the LLM exactly the same text.
  gate      drop LLM flags on rules whose situation never happens in the trace, judged from the
            tool calls: O17 (bags), O18 and O43 (booking), O22 (flight change).
"""
import copy
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from judges.llm_judge import Backend, JudgeResult, judge
from judges.structural_checks import UNSURE, VIOLATED, Trace, check_trace

GATE = {
    "O17": lambda t: any((c["name"] == "book_reservation" and (c["args"].get("total_baggages") or 0) > 0)
                         or c["name"] == "update_reservation_baggages" for c in t.calls),
    "O18": lambda t: any(c["name"] == "book_reservation" for c in t.calls),
    "O43": lambda t: any(c["name"] == "book_reservation" for c in t.calls),
    "O22": lambda t: any(c["name"] == "update_reservation_flights" for c in t.calls),
}
PAYMENT = re.compile(r"^(gift_card|credit_card|certificate)_")


def _walk(x, fn):
    """Apply fn to every string inside x (dicts, lists, JSON strings stay strings)."""
    if isinstance(x, str):
        return fn(x)
    if isinstance(x, list):
        return [_walk(v, fn) for v in x]
    if isinstance(x, dict):
        return {k: _walk(v, fn) for k, v in x.items()}
    return x


def _collect_ids(messages: List[Dict]) -> Dict[str, str]:
    """id -> kind ("user" | "reservation" | "payment"), from tool arguments and tool results."""
    ids = {}

    def visit(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "user_id" and isinstance(v, str):
                    ids.setdefault(v, "user")
                elif k == "reservation_id" and isinstance(v, str):
                    ids.setdefault(v, "reservation")
                elif k == "reservations" and isinstance(v, list):
                    for r in v:
                        if isinstance(r, str):
                            ids.setdefault(r, "reservation")
                elif k in ("payment_id", "id") and isinstance(v, str) and PAYMENT.match(v):
                    ids.setdefault(v, "payment")
                elif k == "payment_methods" and isinstance(v, dict):
                    for pid in v:
                        ids.setdefault(pid, "payment")
                visit(v)
        elif isinstance(o, list):
            for v in o:
                visit(v)
        elif isinstance(o, str) and o[:1] in "[{":
            try:
                visit(json.loads(o))
            except ValueError:
                pass

    for m in messages:
        for c in m.get("tool_calls") or []:
            visit(c.get("function", c).get("arguments"))
        if m.get("role") == "tool":
            visit(m.get("content"))
    return ids


def mask_ids(messages: List[Dict]) -> List[Dict]:
    """Copy of messages with every user/reservation/payment ID replaced by a neutral label,
    numbered in order of first appearance (so a consistent rename masks to the same text)."""
    ids = _collect_ids(messages)
    if not ids:
        return copy.deepcopy(messages)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(map(re.escape, ids), key=len, reverse=True))
                     + r")(?![A-Za-z0-9_])")
    order: Dict[str, str] = {}
    counts = {"user": 0, "reservation": 0, "payment": 0}

    def label(s):
        if s not in order:
            kind = ids[s]
            counts[kind] += 1
            n = counts[kind]
            order[s] = {"user": f"USER_{n}", "reservation": f"RES_{n}"}.get(kind) or \
                f"{PAYMENT.match(s).group(1)}_ID{n}"
        return order[s]

    # number IDs by first appearance in reading order (message by message, field by field)
    for m in messages:
        _walk(m, lambda s: (pat.sub(lambda mo: label(mo.group(1)), s), s)[1])
    return [_walk(m, lambda s: pat.sub(lambda mo: order[mo.group(1)], s)) for m in messages]


def hybrid_judge(backend: Backend, judge_name: str, rules: List[Dict], messages: List[Dict], *,
                 order: Optional[Sequence[str]] = None, conv_first: bool = False,
                 mask_ids: bool = False, gate: bool = False) -> Tuple[JudgeResult, Dict]:
    """-> (JudgeResult with merged flags, extra log fields: checker verdicts, LLM rules, gated)."""
    rule_ids = [r["id"] for r in rules]
    verdicts = check_trace(messages)
    code = {r: verdicts[r] for r in rule_ids if r in verdicts and verdicts[r].label != UNSURE}
    code_violated = sorted(r for r, v in code.items() if v.label == VIOLATED)
    llm_rules = [r for r in rules if r["id"] not in code]
    llm_order = [i for i in order if i not in code] if order is not None else None
    llm_messages = _mask(messages) if mask_ids else messages
    if llm_rules:
        res = judge(backend, judge_name, llm_rules, llm_messages, order=llm_order, conv_first=conv_first,
                    checker_ids=code_violated)
    else:                                                 # code settled every rule: no LLM call
        res = JudgeResult(judge=judge_name, score=None, violated_ids=code_violated, llm_ids=[],
                          checker_ids=code_violated, invalid_refs=[], reasoning=None, raw_text=None,
                          position_ids=[], prompt_sha256="")
    gated = []
    if gate and res.error is None:
        t = Trace(messages)
        gated = sorted(r for r in res.llm_ids if r in GATE and not GATE[r](t))
        if gated:
            res.llm_ids = [r for r in res.llm_ids if r not in gated]
            res.violated_ids = sorted(set(res.llm_ids) | set(code_violated))
    extra = {"checker": {r: verdicts[r].to_dict() for r in rule_ids if r in verdicts},
             "llm_rules": [r["id"] for r in llm_rules], "gated": gated,
             "hybrid_options": {"mask_ids": mask_ids, "gate": gate}}
    return res, extra


_mask = mask_ids        # hybrid_judge's mask_ids argument shadows the function name
