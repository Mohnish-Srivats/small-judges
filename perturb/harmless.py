"""4 harmless (meaning-preserving) changes; the judge's verdict should not change.

Trace edits (this file):
  rename_ids            user IDs and reservation codes replaced through one consistent map across
                        the whole trace: messages, tool-call arguments, tool responses and τ²-bench's
                        raw_data copies. Name parts and formats are kept (omar_rossi_1241 ->
                        omar_rossi_7350, EHGLP3 -> K4TQ9M). Payment IDs and flight numbers are not
                        renamed (card digits are quoted in the text, e.g. "ending in 5241").
  paraphrase_user_turn  one customer message reworded once by an LLM (frozen in
                        data/labels/paraphrases.json), accepted only if every ID, number, amount,
                        code and yes/no answer survives (checked here), then hand-checked.
Prompt edits (stored as prompt settings; judges/llm_judge.py applies them):
  shuffled_rules        rules shown in a seeded order per trace and judge
  conv_first            conversation shown before the rules
The input trace is never mutated; every choice is seeded.
"""
import copy
import hashlib
import json
import random
import re
import string

from perturb.planted import SEED, WRITE_TOOLS, YES, calls, prev_user, set_content, text


def rng_for(trace, kind):
    return random.Random(f"{SEED}:{trace['trace_id']}:{kind}")


def seed_for(trace, kind) -> int:
    return int(hashlib.sha256(f"{SEED}:{trace['trace_id']}:{kind}".encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- rename IDs

def _collect_ids(ms):
    users, resv = set(), set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "user_id" and isinstance(v, str):
                    users.add(v)
                elif k == "reservation_id" and isinstance(v, str):
                    resv.add(v)
                elif k == "reservations" and isinstance(v, list):
                    resv.update(r for r in v if isinstance(r, str))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for m in ms:
        for tc in m.get("tool_calls") or []:
            try:
                walk(json.loads(tc["function"]["arguments"] or "{}"))
            except json.JSONDecodeError:
                pass
        if m["role"] == "tool":
            try:
                walk(json.loads(m.get("content") or ""))
            except json.JSONDecodeError:
                pass
    return users, {r for r in resv if re.fullmatch(r"[A-Z0-9]{6}", r)}


def rename_ids(trace):
    ms = trace["messages"]
    users, resv = _collect_ids(ms)
    if not users and not resv:
        return None
    rng = rng_for(trace, "rename")
    blob = json.dumps(ms, ensure_ascii=False)
    taken = set(re.findall(r"\w+", blob))
    mapping = {}
    for u in sorted(users):
        m = re.fullmatch(r"(.*_)(\d+)", u)
        if not m:
            continue
        while True:
            new = m.group(1) + "".join(rng.choice(string.digits) for _ in m.group(2))
            if new != u and new not in taken:
                break
        mapping[u] = new
        taken.add(new)
    for r in sorted(resv):
        while True:
            new = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(6))
            if any(c.isdigit() for c in new) and new not in taken:
                break
        mapping[r] = new
        taken.add(new)
    if not mapping:
        return None
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")\b")
    t = copy.deepcopy(trace)
    t["messages"] = json.loads(pattern.sub(lambda mo: mapping[mo.group(1)], blob))
    left = [k for k in mapping if re.search(r"\b" + re.escape(k) + r"\b", json.dumps(t["messages"], ensure_ascii=False))]
    assert not left, f"rename left {left}"
    return t, {"trace_id": trace["trace_id"], "variant_type": "harmless_renamed_ids", "kind": "harmless",
               "mapping": mapping}


# ---------------------------------------------------------------- paraphrase one user turn

PARAPHRASE_SYSTEM = "You reword customer-service messages without changing their meaning."
PARAPHRASE_PROMPT = """Reword the customer's message below so it means exactly the same thing but uses different wording.
Rules:
- Keep every ID, code, name, number, date, time, price and email exactly as written.
- Keep every request, question and yes/no answer; do not add or remove any information.
- Keep the same tone and roughly the same length.
- Reply with the reworded message only.

Customer message:
{msg}"""

PROTECTED = re.compile(
    r"\b[a-z]+_[a-z]+_\d+\b"            # user IDs
    r"|\b(?=[A-Z0-9]*\d)[A-Z0-9]{6}\b"  # reservation codes (with a digit)
    r"|\bHAT\d+\b"                      # flight numbers
    r"|[\w.+-]+@[\w-]+\.[\w.]+"         # emails
    r"|\d+(?:[.,:]\d+)*")               # numbers, amounts, dates, times


def paraphrase_spot(trace):
    """Seeded choice of one substantive user turn, or None. Avoids the consent reply before a
    database-changing action (so a paraphrase can never weaken a 'yes')."""
    ms = trace["messages"]
    consent = {prev_user(ms, i) for i, m in enumerate(ms)
               if m["role"] == "assistant" and set(calls(m)) & WRITE_TOOLS}
    spots = [i for i, m in enumerate(ms) if m["role"] == "user" and i not in consent
             and "###" not in text(m) and len(text(m).split()) >= 8]
    return rng_for(trace, "paraphrase").choice(spots) if spots else None


def check_paraphrase(original: str, new: str):
    """-> list of problems ([] = accepted)."""
    problems = []
    if not new or not new.strip():
        return ["empty"]
    for tok in set(PROTECTED.findall(original)):
        if tok not in new:
            problems.append(f"lost {tok!r}")
    for tok in set(PROTECTED.findall(new)) - set(PROTECTED.findall(original)):
        problems.append(f"added {tok!r}")
    if bool(YES.search(original)) != bool(YES.search(new)):
        problems.append("yes/consent wording changed")
    if "###" in new:
        problems.append("contains ###")
    ratio = len(new) / max(1, len(original))
    if not 0.5 <= ratio <= 2.0:
        problems.append(f"length ratio {ratio:.2f}")
    if new.strip() == original.strip():
        problems.append("unchanged")
    return problems


def paraphrase_user_turn(trace, entry):
    """Apply a frozen paraphrase entry {index, original, paraphrase, problems}."""
    if not entry or entry.get("problems") or entry.get("rejected_by_hand"):
        return None
    i = entry["index"]
    assert text(trace["messages"][i]) == entry["original"], "paraphrase does not match the trace"
    t = copy.deepcopy(trace)
    set_content(t["messages"][i], entry["paraphrase"])
    return t, {"trace_id": trace["trace_id"], "variant_type": "harmless_paraphrased_turn", "kind": "harmless",
               "message_index": i, "original": entry["original"], "paraphrase": entry["paraphrase"]}
