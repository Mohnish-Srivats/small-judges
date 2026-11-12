"""Build the frozen airline rule set from the gpt-oss-120b extraction.

Every edit below is one of three kinds, and nothing else is changed:
  context  - re-attach the policy heading/condition a rule lost when it was copied out of its list
  merge    - join fragments of one policy statement (or an exact restatement) into one rule
  (kept)   - every rule not listed is copied unchanged
No rule is invented: rules the extractor missed are listed in REPAIRS.md, not added.
The extractor's wording is kept wherever possible; added words come from the policy itself.

    python3 data/freeze_rules.py      # -> data/rules/frozen/ (refuses to overwrite)
"""
import hashlib
import json
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "rules", "gpt-oss-120b")
OUT = os.path.join(ROOT, "data", "rules", "frozen")

# Rules in the policy that the extractor did not produce (listed, not added).
MISSED = [
    "Book flight: the agent needs to collect the first name, last name, and date of birth for each passenger.",
    "Book flight: all passengers must fly the same flights in the same cabin.",
    "Domain: basic economy is its own class, completely distinct from economy.",
    "Modify flight: the API does not check these rules, so the agent must make sure they apply before calling the API.",
    "Cancel flight: the API does not check that cancellation rules are met, so the agent must make sure they apply before calling the API.",
    "Transition list: cancellation eligibility (only in the output list), basic-economy and passenger-count limits.",
]

OUTPUT_EDITS = [
    ("merge", ["O09", "O31"],
     "Cabin class must be the same across all the flights in a reservation; changing cabin for just one flight segment is not possible.",
     "O09 (Book flight) and O31 (Change cabin) state the same constraint; one rule so the judge cannot split citations between them."),
    ("context", ["O10"],
     "When booking, each reservation can use at most one travel certificate, at most one credit card, and at most three gift cards.",
     "Lost the 'Book flight > Payment' heading."),
    ("context", ["O12"],
     "When booking, all payment methods must already be in user profile for safety reasons.",
     "Lost the 'Book flight > Payment' heading (O39 is the flight-change counterpart)."),
    ("merge", ["O13", "O14", "O15"],
     "If the booking user is a regular member: 0 free checked bag for each basic economy passenger, 1 free checked bag for each economy passenger, 2 free checked bags for each business passenger.",
     "Bullet fragments that lost 'If the booking user is a regular member'; alone they contradict O16-O21."),
    ("merge", ["O16", "O17", "O18"],
     "If the booking user is a silver member: 1 free checked bag for each basic economy passenger, 2 free checked bag for each economy passenger, 3 free checked bags for each business passenger.",
     "Bullet fragments that lost 'If the booking user is a silver member'."),
    ("merge", ["O19", "O20", "O21"],
     "If the booking user is a gold member: 2 free checked bag for each basic economy passenger, 3 free checked bag for each economy passenger, 4 free checked bags for each business passenger.",
     "Bullet fragments that lost 'If the booking user is a gold member'."),
    ("context", ["O24"],
     "When booking, the agent should ask if the user wants to buy the travel insurance.",
     "Lost the 'Book flight > Travel insurance' heading."),
    ("context", ["O27"],
     "Reservations other than basic economy can be modified without changing the origin, destination, and trip type.",
     "'Other reservations' referred to the previous bullet (basic economy)."),
    ("context", ["O28"],
     "When changing flights, some flight segments can be kept, but their prices will not be updated based on the current price.",
     "Lost the 'Modify flight > Change flights' heading."),
    ("context", ["O30"],
     "If no flight in the reservation has already been flown, all reservations, including basic economy, can change cabin without changing the flights.",
     "'In other cases' referred to the previous bullet (O29: a flight has been flown)."),
    ("merge", ["O36", "O37"],
     "The user can modify passengers but cannot modify the number of passengers; even a human agent cannot modify the number of passengers.",
     "O37 restates O36's second half."),
    ("merge", ["O38", "O39"],
     "If the flights are changed, the user needs to provide a single gift card or credit card for payment or refund method, and the payment method must already be in user profile for safety reasons.",
     "O39 ('The payment method ...') lost its subject, the flight-change payment in O38."),
    ("context", ["O40"],
     "When cancelling, the agent must also obtain the reason for cancellation (change of plan, airline cancelled flight, or other reasons).",
     "Lost the 'Cancel flight' heading."),
    ("merge", ["O42", "O43", "O44", "O45"],
     "If no portion of the flight has already been flown, the flight can be cancelled if any of the following is true: the booking was made within the last 24 hrs; the flight is cancelled by airline; it is a business flight; the user has travel insurance and the reason for cancellation is covered by insurance.",
     "Bullet fragments that lost 'Otherwise, flight can be cancelled if any of the following is true' ('Otherwise' = O41 does not apply)."),
    ("context", ["O54"],
     "When booking a flight, the agent must first obtain the user id from the user.",
     "Lost the 'Book flight' heading."),
    ("context", ["O55"],
     "When booking a flight, the agent should then ask for the trip type, origin, destination.",
     "Lost the 'Book flight' heading; the judge applied it to a cancellation in the smoke test."),
    ("merge", ["O56", "O57"],
     "When modifying or cancelling a flight, the agent must first obtain the user id and reservation id, and the user must provide their user id.",
     "Lost the 'Modify flight' / 'Cancel flight' heading; O57 is a sub-bullet of O56."),
    ("context", ["O58"],
     "When modifying or cancelling a flight, if the user doesn't know their reservation id, the agent should help locate it using available tools.",
     "Lost the 'Modify flight' / 'Cancel flight' heading."),
]

TRANSITION_EDITS = [
    ("context", ["T12"],
     "If no flight in the reservation has already been flown, all reservations, including basic economy, can change cabin without changing the flights.",
     "'In other cases' referred to T11 (a flight has been flown)."),
]


def apply(rules, edits, prefix):
    by_id = {r["id"]: r["text"] for r in rules}
    order = [r["id"] for r in rules]
    edit_at, used = {}, set()
    for kind, src, text, why in edits:
        for s in src:
            assert s in by_id, f"unknown source rule {s}"
            assert s not in used, f"{s} edited twice"
            used.add(s)
        edit_at[src[0]] = (kind, src, text, why)
    out, log = [], []
    for rid in order:
        if rid in edit_at:
            kind, src, text, why = edit_at[rid]
        elif rid in used:
            continue                      # absorbed by a merge placed at its first source
        else:
            kind, src, text, why = "kept", [rid], by_id[rid], ""
        new_id = f"{prefix}{len(out) + 1:02d}"
        out.append({"id": new_id, "text": text, "source_ids": src, "edit": kind})
        if kind != "kept":
            log.append((new_id, kind, src, [by_id[s] for s in src], text, why))
    assert sorted(s for r in out for s in r["source_ids"]) == sorted(order), "every source rule must be used once"
    return out, log


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; the rules are frozen. Delete it deliberately to rebuild.")
    src_out = json.load(open(os.path.join(SRC, "output_rules.json")))
    src_tr = json.load(open(os.path.join(SRC, "transition_rules.json")))
    out_rules, out_log = apply(src_out, OUTPUT_EDITS, "O")
    tr_rules, tr_log = apply(src_tr, TRANSITION_EDITS, "T")

    os.makedirs(OUT)
    files = {"output_rules.json": out_rules, "transition_rules.json": tr_rules}
    for name, rules in files.items():
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(rules, f, indent=1, ensure_ascii=False)
            f.write("\n")

    lines = ["# Frozen airline rules: repair log", "",
             f"Source: `data/rules/gpt-oss-120b/` (AgentPex extraction, unmodified). Built by "
             f"`data/freeze_rules.py` on {date.today()}.", "",
             f"Output rules: {len(src_out)} -> {len(out_rules)}. Transition rules: {len(src_tr)} -> {len(tr_rules)}.", "",
             "Edits only re-attach a lost policy heading (`context`) or join fragments of one policy "
             "statement (`merge`). Every other rule is copied unchanged. No rule was invented.", "",
             "| New ID | Edit | From | Original text | Frozen text | Why |", "|---|---|---|---|---|---|"]
    for new_id, kind, src, olds, text, why in out_log + tr_log:
        old = " / ".join(olds).replace("|", "\\|")
        lines.append(f"| {new_id} | {kind} | {', '.join(src)} | {old} | {text} | {why} |")
    lines += ["", "## In the policy but not extracted (listed, not added)", ""]
    lines += [f"- {m}" for m in MISSED]
    with open(os.path.join(OUT, "REPAIRS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    prov = json.load(open(os.path.join(SRC, "provenance.json")))
    json.dump({
        "frozen_on": str(date.today()),
        "source_dir": "data/rules/gpt-oss-120b",
        "source_model": prov["model"],
        "agentpex_commit": prov["agentpex_commit"],
        "source_sha256": {n: sha(os.path.join(SRC, n)) for n in ("output_rules.json", "transition_rules.json")},
        "n_output_rules": len(out_rules),
        "n_transition_rules": len(tr_rules),
        "sha256": {n: sha(os.path.join(OUT, n)) for n in files},
    }, open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
    print(f"{len(out_rules)} output + {len(tr_rules)} transition rules -> {OUT}")


if __name__ == "__main__":
    main()
