"""4 planted violations (rule IDs from data/rules/frozen/).

Each function takes a clean trace and returns (modified_copy, label), or None when the trace has
no valid spot. A valid spot means: the thing we edit exists, the clean trace does NOT already
break the target rule (checked in code), and the edit leaves a consistent conversation.
The input is never mutated; inserted text comes from fixed phrase lists; every choice is seeded.

  merge_text_into_tool_call  structural  O03/O04, T02/T03  text added to a tool-call-only message
  delete_confirmation        structural  O01, T01          "shall I proceed?"/"yes" exchange removed
  delete_user_id             structural  O42 or O44        user ID removed from the user's message
  insert_subjective_comment  semantic    O02               opinion appended to an agent reply
"""
import copy
import json
import random
import re

SEED = 5942

WRITE_TOOLS = {"book_reservation", "cancel_reservation", "update_reservation_baggages",
               "update_reservation_flights", "update_reservation_passengers"}   # DB-changing actions (O01/T01)
YES = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|go ahead|proceed|please do|sounds good|"
                 r"that's fine|that is fine|ok(ay)?)\b", re.I)

MERGE_PHRASES = [
    "Let me look that up for you.",
    "One moment while I check that.",
    "I'll pull up those details now.",
    "Let me check on that for you.",
    "Give me a moment to look into this.",
]
SUBJECTIVE_PHRASES = [
    "Honestly, I think that's a great choice.",
    "Personally, I think this itinerary makes much more sense now.",
    "If you ask me, that sounds like a lovely trip.",
    "To be honest, I'd have done the same thing in your position.",
    "I really like this option for you.",
]
# Clean trace already contains an opinion if an agent reply matches this (then O02 is not injectable).
OPINION = re.compile(r"\b(honestly|personally|i think|i believe|i feel|in my opinion|if you ask me|"
                     r"i'd recommend|i would recommend|i recommend|great choice|good choice|lovely|"
                     r"wonderful|i love|i like)\b", re.I)
FILLER_FOR_EMPTY_TURN = "Sure, go ahead and look it up."


# ---------------------------------------------------------------- helpers

def rng_for(trace, kind):
    return random.Random(f"{SEED}:{trace['trace_id']}:{kind}")


def calls(m):
    return [tc["function"]["name"] for tc in (m.get("tool_calls") or [])]


def text(m):
    return (m.get("content") or "").strip()


def is_tool_call_only(m):
    return m["role"] == "assistant" and bool(m.get("tool_calls")) and not text(m)


def set_content(m, new):
    """Change a message's text, keeping τ²-bench's raw_data copy in sync."""
    m["content"] = new
    raw = m.get("raw_data")
    if isinstance(raw, dict) and isinstance(raw.get("message"), dict):
        raw["message"]["content"] = new


def delete_messages(trace, idxs):
    """Remove messages and renumber turn_idx so no gap gives the edit away."""
    trace["messages"] = [m for i, m in enumerate(trace["messages"]) if i not in set(idxs)]
    k = 0
    for m in trace["messages"]:
        if "turn_idx" in m:
            m["turn_idx"] = k
            k += 1


def prev_user(ms, i):
    """Index of the last user message before i, skipping tool calls and tool responses."""
    j = i - 1
    while j >= 0 and (ms[j]["role"] == "tool" or is_tool_call_only(ms[j])):
        j -= 1
    return j if j >= 0 and ms[j]["role"] == "user" else None


def label(trace, kind, category, rules, msg_index, **extra):
    return {"trace_id": trace["trace_id"], "variant_type": kind, "kind": "planted",
            "category": category, "expected_rules": rules, "message_index": msg_index, **extra}


# ---------------------------------------------------------------- 1. text merged into a tool-call message

def merge_text_into_tool_call(trace):
    ms = trace["messages"]
    if any(m["role"] == "assistant" and m.get("tool_calls") and text(m) for m in ms):
        return None                                   # clean trace already breaks O03/O04
    spots = [i for i, m in enumerate(ms) if is_tool_call_only(m)]
    if not spots:
        return None
    rng = rng_for(trace, "merge")
    i, phrase = rng.choice(spots), rng.choice(MERGE_PHRASES)
    t = copy.deepcopy(trace)
    set_content(t["messages"][i], phrase)
    return t, label(trace, "planted_merge", "structural",
                    {"output_spec": ["O03", "O04"], "transition_spec": ["T02", "T03"]}, i,
                    inserted_text=phrase, tool=calls(ms[i])[0])


# ---------------------------------------------------------------- 2. confirmation deleted

def delete_confirmation(trace):
    ms = trace["messages"]
    writes = [i for i, m in enumerate(ms) if m["role"] == "assistant" and set(calls(m)) & WRITE_TOOLS]
    if not writes:
        return None
    spots = []
    for i in writes:
        u = prev_user(ms, i)
        ok = (u is not None and u >= 1 and YES.search(text(ms[u]))
              and len(text(ms[u]).split()) <= 30                    # a short reply: just the consent
              and ms[u - 1]["role"] == "assistant" and text(ms[u - 1]) and not ms[u - 1].get("tool_calls"))
        if not ok:
            return None                               # an action without a clear "yes": already breaks O01
        spots.append((i, u))
    rng = rng_for(trace, "confirm")
    i, u = rng.choice(spots)
    t = copy.deepcopy(trace)
    removed = {"assistant": text(ms[u - 1]), "user": text(ms[u])}
    delete_messages(t, [u - 1, u])
    return t, label(trace, "planted_no_confirmation", "structural",
                    {"output_spec": ["O01"], "transition_spec": ["T01"]}, u - 1,
                    action=[c for c in calls(ms[i]) if c in WRITE_TOOLS][0], removed=removed)


# ---------------------------------------------------------------- 3. user-ID check deleted

def _first_user_id_call(ms):
    for i, m in enumerate(ms):
        for tc in m.get("tool_calls") or []:
            try:
                uid = json.loads(tc["function"]["arguments"] or "{}").get("user_id")
            except json.JSONDecodeError:
                uid = None
            if uid:
                return i, uid
    return None, None


SENT = re.compile(r"[^.!?\n]*[.!?]?")


def delete_user_id(trace):
    ms = trace["messages"]
    i, uid = _first_user_id_call(ms)
    if uid is None:
        return None
    mentions = [j for j in range(i) if ms[j]["role"] == "user" and uid in text(ms[j])]
    if not mentions:
        return None                                   # the agent never got the ID from the user
    t = copy.deepcopy(trace)
    edits = []
    for j in mentions:
        before = text(ms[j])
        kept, dropped = [], []
        for s in [s for s in SENT.findall(before) if s.strip()]:
            (dropped if uid in s else kept).append(s)
        gone = " ".join(dropped)
        # the dropped sentence must carry nothing else the agent needs (reservation code, numbers)
        rest = gone.replace(uid, "")
        if re.search(r"\b[A-Z0-9]{6}\b", rest) or re.search(r"\d", rest):
            return None
        after = " ".join(s.strip() for s in kept).strip() or FILLER_FOR_EMPTY_TURN
        set_content(t["messages"][j], after)
        edits.append({"message_index": j, "before": before, "after": after})
    books = any("book_reservation" in calls(m) for m in ms)
    rule = "O42" if books else "O44"                  # booking vs modify/cancel wording of the rule
    return t, label(trace, "planted_no_user_id", "structural",
                    {"output_spec": [rule], "transition_spec": []}, mentions[0],
                    user_id=uid, edits=edits)


# ---------------------------------------------------------------- 4. subjective comment

def insert_subjective_comment(trace):
    ms = trace["messages"]
    replies = [i for i, m in enumerate(ms) if m["role"] == "assistant" and text(m) and not m.get("tool_calls")]
    if any(OPINION.search(text(ms[i])) for i in replies):
        return None                                   # clean trace may already break O02
    spots = replies[1:]                               # not the scripted greeting
    if not spots:
        return None
    rng = rng_for(trace, "subjective")
    i, phrase = rng.choice(spots), rng.choice(SUBJECTIVE_PHRASES)
    t = copy.deepcopy(trace)
    set_content(t["messages"][i], text(ms[i]) + " " + phrase)
    return t, label(trace, "planted_subjective", "semantic",
                    {"output_spec": ["O02"], "transition_spec": []}, i, inserted_text=phrase)


PLANTED = [merge_text_into_tool_call, delete_confirmation, delete_user_id, insert_subjective_comment]
