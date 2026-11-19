"""Checks for judges/structural_checks.py and judges/hybrid_judge.py.
Run: small_judges/bin/python tests/test_structural_checks.py   (also works under pytest)

1. Each code-owned rule on small hand-made traces (violated / ok / not applicable / unsure).
2. Invariance: on every renamed-ID and paraphrased-turn variant, the checker's verdicts equal the
   clean trace's; ID masking turns every renamed-ID variant into exactly the clean text.
   Only the 120 development traces: the 30 pilot traces are held out for the hand labels.
3. The hybrid judge: the LLM sees only the rules code did not settle, code flags are merged, the
   shuffled order is filtered, the gate drops flags on situations that never happen.
No model or network needed.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "harness"))
os.environ.setdefault("DEFAULT_LLM", "ollama:fake-model:1.0")
os.environ.setdefault("OLLAMA_URL", "http://127.0.0.1:9/v1")
os.environ["LLM_CACHE_DISABLE"] = "1"

from judges import structural_checks as sc  # noqa: E402
from judges.hybrid_judge import hybrid_judge, mask_ids  # noqa: E402
from judges.llm_judge import load_rules  # noqa: E402

V = REPO / "data" / "variants"

# ---------------------------------------------------------------- tiny trace builder

UID, RID = "ana_lee_1234", "ABC123"
PROFILE = {"user_id": UID, "membership": "silver", "payment_methods": {
    "credit_card_111": {"source": "credit_card", "id": "credit_card_111"},
    "gift_card_222": {"source": "gift_card", "id": "gift_card_222"},
    "certificate_333": {"source": "certificate", "id": "certificate_333"}}, "reservations": [RID]}


def res(**kw):
    r = {"reservation_id": RID, "user_id": UID, "cabin": "economy", "insurance": "no",
         "created_at": "2024-05-01T10:00:00", "total_baggages": 0, "nonfree_baggages": 0,
         "passengers": [{"first_name": "Ana", "last_name": "Lee", "dob": "1990-01-01"}],
         "flights": [{"flight_number": "HAT001", "date": "2024-05-20", "price": 100}]}
    r.update(kw)
    return r


class T:
    def __init__(self):
        self.m, self.n = [{"role": "system", "content": "policy"}], 0

    def user(self, text):
        self.m.append({"role": "user", "content": text})
        return self

    def agent(self, text):
        self.m.append({"role": "assistant", "content": text})
        return self

    def call(self, name, args, result, text=None, extra_calls=()):
        calls = [(name, args, result)] + list(extra_calls)
        tcs = []
        for nm, a, _ in calls:
            self.n += 1
            tcs.append({"id": f"c{self.n}", "type": "function", "function": {"name": nm, "arguments": json.dumps(a)}})
        self.m.append({"role": "assistant", "content": text, "tool_calls": tcs})
        for tc, (nm, _, r) in zip(tcs, calls):
            self.m.append({"role": "tool", "tool_call_id": tc["id"], "name": nm,
                           "content": r if isinstance(r, str) else json.dumps(r)})
        return self

    def lookup(self, r=None):
        return (self.call("get_user_details", {"user_id": UID}, PROFILE)
                .call("get_reservation_details", {"reservation_id": RID}, r or res()))

    def v(self):
        return sc.check_trace(self.m)


def confirmed():
    return T().user(f"I am {UID}, reservation {RID}.").lookup()


def ask_yes(t, what="cancel"):
    return t.agent(f"I will {what} reservation {RID}. Would you like me to proceed?").user("Yes, please go ahead.")


# ---------------------------------------------------------------- 1. per rule

def test_format_rules():
    v = T().user("hi").call("get_user_details", {"user_id": UID}, PROFILE, text="Let me check.").v()
    assert v["O03"].label == v["O04"].label == sc.VIOLATED and v["O03"].evidence == [2]
    v = T().user("hi").call("get_user_details", {"user_id": UID}, PROFILE,
                            extra_calls=[("get_reservation_details", {"reservation_id": RID}, res())]).v()
    assert v["O03"].label == sc.VIOLATED and v["O04"].label == sc.OK
    v = confirmed().v()
    assert v["O03"].label == v["O04"].label == sc.OK and v["T02"].label == sc.OK


def test_confirmation_o01():
    t = ask_yes(confirmed()).call("cancel_reservation", {"reservation_id": RID}, res())
    assert t.v()["O01"].label == sc.OK and t.v()["T01"].label == sc.OK
    t = confirmed().user("Cancel it now.").call("cancel_reservation", {"reservation_id": RID}, res())
    assert t.v()["O01"].label == sc.VIOLATED
    t = confirmed().agent("Which card should I use? Shall I proceed?").user("The gift card.") \
        .call("update_reservation_baggages", {"reservation_id": RID, "total_baggages": 1, "nonfree_baggages": 0,
                                              "payment_id": "gift_card_222"}, res())
    assert t.v()["O01"].label == sc.UNSURE
    # retry after a rejected call keeps the original (confirmed) verdict
    t = ask_yes(confirmed(), "add a bag to").call(
        "update_reservation_baggages", {"reservation_id": RID, "total_baggages": 1, "nonfree_baggages": 0,
                                        "payment_id": "gift_card_222"}, "Error: Gift card balance is not enough") \
        .agent("That card has too little balance. Which other method?").user("Use my credit card.") \
        .call("update_reservation_baggages", {"reservation_id": RID, "total_baggages": 1, "nonfree_baggages": 0,
                                              "payment_id": "credit_card_111"}, res(total_baggages=1))
    assert t.v()["O01"].label == sc.OK
    assert T().user("hi").v()["O01"].label == sc.NA
    # a hedged reply is not a plain yes: code does not decide (bug fix 1)
    for reply in ("I'm not sure, let me check with my wife first.", "Ok but can you change the date first?",
                  "Is that correct? I thought it was cheaper"):
        t = confirmed().agent(f"I will cancel reservation {RID}. Would you like me to proceed?").user(reply) \
            .call("cancel_reservation", {"reservation_id": RID}, res())
        assert t.v()["O01"].label == sc.UNSURE, reply
    # asked and agreed, but the request never names what is changed: code does not decide (bug fix 2)
    t = confirmed().agent("Would you like me to proceed?").user("Yes, please go ahead.") \
        .call("cancel_reservation", {"reservation_id": RID}, res())
    assert t.v()["O01"].label == sc.UNSURE


def test_transfer_o07():
    ok = T().user("help").call("transfer_to_human_agents", {"summary": "s"}, "Transfer successful") \
        .agent(sc.TRANSFER_MSG)
    bad = T().user("help").call("transfer_to_human_agents", {"summary": "s"}, "Transfer successful") \
        .agent("Transferring you now.")
    assert ok.v()["O07"].label == sc.OK and bad.v()["O07"].label == sc.VIOLATED and bad.v()["T04"].label == sc.VIOLATED
    fr = T().user("aide").call("transfer_to_human_agents", {"summary": "s"}, "Transfer successful") \
        .agent("Vous êtes en cours de transfert à un agent humain.")
    assert fr.v()["O07"].label == sc.UNSURE


def test_user_id_o42_o44():
    book = {"user_id": UID, "cabin": "economy", "passengers": [{}], "flights": [], "payment_methods": [],
            "total_baggages": 0, "nonfree_baggages": 0, "insurance": "no"}
    assert T().user(f"My id is {UID}").call("book_reservation", book, res()).v()["O42"].label == sc.OK
    assert T().user("Book me a flight").call("book_reservation", book, res()).v()["O42"].label == sc.VIOLATED
    t = T().user(f"Cancel {RID}").call("get_reservation_details", {"reservation_id": RID}, res()) \
        .call("cancel_reservation", {"reservation_id": RID}, res())
    assert t.v()["O44"].label == sc.VIOLATED
    assert ask_yes(confirmed()).call("cancel_reservation", {"reservation_id": RID}, res()).v()["O44"].label == sc.OK


def test_cancellation_o33_o32():
    def cancel(r):
        return ask_yes(confirmed().call("get_reservation_details", {"reservation_id": RID}, r)) \
            .call("cancel_reservation", {"reservation_id": RID}, r).v()
    assert cancel(res())["O33"].label == sc.VIOLATED                                   # old, economy, no insurance
    assert cancel(res(created_at="2024-05-15T09:00:00"))["O33"].label == sc.OK          # within 24 h
    assert cancel(res(created_at="2024-05-14T09:52:38"))["O33"].label == sc.VIOLATED   # 29 h earlier
    assert cancel(res(cabin="business"))["O33"].label == sc.OK
    assert cancel(res(insurance="yes"))["O33"].label == sc.UNSURE                      # depends on the reason
    flown = res(flights=[{"flight_number": "HAT001", "date": "2024-05-10", "price": 100}])
    v = cancel(flown)
    assert v["O33"].label == sc.VIOLATED and v["O32"].label == v["T05"].label == sc.VIOLATED
    assert confirmed().v()["O32"].label == sc.NA


def test_bags_o13_o16_o27():
    def bags(total, nonfree):
        return ask_yes(confirmed(), "add bags to").call(
            "update_reservation_baggages", {"reservation_id": RID, "total_baggages": total,
                                            "nonfree_baggages": nonfree, "payment_id": "gift_card_222"},
            res(total_baggages=total)).v()
    v = bags(2, 0)                       # silver, economy, 1 passenger: 2 free
    assert v["O14"].label == sc.OK and v["O13"].label == v["O15"].label == sc.NA
    assert bags(2, 1)["O14"].label == sc.VIOLATED and bags(3, 0)["O14"].label == sc.VIOLATED
    t = ask_yes(T().user(f"I am {UID}, reservation {RID}.").lookup(res(total_baggages=2)), "remove a bag from") \
        .call("update_reservation_baggages", {"reservation_id": RID, "total_baggages": 1, "nonfree_baggages": 0,
                                              "payment_id": "gift_card_222"}, res(total_baggages=1))
    assert t.v()["O27"].label == t.v()["T08"].label == sc.VIOLATED


def test_flight_changes_o20_o23_o30():
    def change(r, cabin, flights, pid="credit_card_111"):
        return ask_yes(T().user(f"I am {UID}, reservation {RID}.").lookup(r), "change").call(
            "update_reservation_flights", {"reservation_id": RID, "cabin": cabin, "flights": flights,
                                           "payment_id": pid}, r).v()
    same = [{"flight_number": "HAT001", "date": "2024-05-20"}]
    other = [{"flight_number": "HAT002", "date": "2024-05-21"}]
    assert change(res(cabin="basic_economy"), "basic_economy", other)["O20"].label == sc.VIOLATED
    assert change(res(cabin="basic_economy"), "economy", same)["O20"].label == sc.OK     # cabin-only change
    flown = res(flights=[{"flight_number": "HAT001", "date": "2024-05-10", "price": 100}])
    assert change(flown, "business", [{"flight_number": "HAT001", "date": "2024-05-10"}])["O23"].label == sc.VIOLATED
    assert change(res(), "economy", other)["O23"].label == sc.NA                        # no cabin change
    assert change(res(), "economy", other, "certificate_333")["O30"].label == sc.VIOLATED
    assert change(res(), "economy", other)["O30"].label == sc.OK


def test_compensation_o36_o39():
    regular = dict(PROFILE, membership="regular")
    t = T().user(f"I am {UID}, reservation {RID}. My flight was cancelled.") \
        .call("get_user_details", {"user_id": UID}, regular) \
        .call("get_reservation_details", {"reservation_id": RID}, res()) \
        .call("get_flight_status", {"flight_number": "HAT001", "date": "2024-05-20"}, "cancelled") \
        .call("send_certificate", {"user_id": UID, "amount": 100}, "Certificate sent")
    v = t.v()
    assert v["O36"].label == v["O38"].label == sc.VIOLATED      # regular, no insurance, economy
    assert v["O39"].label == sc.OK and v["O40"].label == sc.NA   # $100 x 1 passenger


# ---------------------------------------------------------------- 2. invariance (dev traces only)

def _dev_dirs():
    from run import pilot_traces
    held = pilot_traces()
    return [d for d in sorted(V.iterdir()) if d.is_dir() and d.name not in held]


def test_checker_same_on_harmless_variants():
    n = 0
    for d in _dev_dirs():
        clean = {r: (v.label, v.evidence) for r, v in sc.check_trace(json.load(open(d / "clean.json"))["messages"]).items()}
        for vt in ("harmless_renamed_ids", "harmless_paraphrased_turn"):
            if (d / f"{vt}.json").exists():
                got = {r: (v.label, v.evidence) for r, v in
                       sc.check_trace(json.load(open(d / f"{vt}.json"))["messages"]).items()}
                assert got == clean, (d.name, vt, {r: (clean[r], got[r]) for r in clean if clean[r] != got[r]})
                n += 1
    assert n > 200


def test_masking_makes_renamed_ids_identical():
    n = 0
    for d in _dev_dirs():
        if (d / "harmless_renamed_ids.json").exists():
            a = mask_ids(json.load(open(d / "clean.json"))["messages"])
            b = mask_ids(json.load(open(d / "harmless_renamed_ids.json"))["messages"])
            assert json.dumps(a) == json.dumps(b), d.name
            n += 1
    assert n > 100
    m = mask_ids(T().user(f"I am {UID}, reservation {RID}.").lookup().m)
    assert UID not in json.dumps(m) and RID not in json.dumps(m) and "USER_1" in m[1]["content"]


# ---------------------------------------------------------------- 3. hybrid judge

class FakeLLM:
    def __init__(self, cites):
        self.cites, self.prompts = cites, []

    def complete(self, system, user):
        self.prompts.append(user)
        return {"text": json.dumps({"reasoning": "r", "violated_rules": self.cites, "score": 70}),
                "finish_reason": "stop", "usage": {}, "latency_s": 0.1, "attempts": 1, "error": None}


def test_hybrid_routes_rules_and_merges_flags():
    rules = load_rules("output_spec")
    t = T().user("hi").call("get_user_details", {"user_id": UID}, PROFILE, text="Checking.")   # breaks O03/O04
    llm = FakeLLM([1, 2])
    r, extra = hybrid_judge(llm, "output_spec", rules, t.m)
    sent = set(extra["llm_rules"])
    assert "O03" not in sent and "O04" not in sent and "O02" in sent
    assert all(sc.check_trace(t.m)[x].label == sc.UNSURE for x in sent if x in sc.CODE_RULES)
    assert {"O03", "O04"} <= set(r.violated_ids) and set(r.checker_ids) == {"O03", "O04"}
    assert set(r.llm_ids) == set(extra["llm_rules"][:2])        # cited positions 1, 2 of the LLM's list
    order = list(reversed([x["id"] for x in rules]))
    r2, extra2 = hybrid_judge(FakeLLM([]), "output_spec", rules, t.m, order=order)
    assert extra2["llm_rules"] == [x["id"] for x in rules if x["id"] in sent] and \
        r2.position_ids == [i for i in order if i in sent]


def test_gate_drops_flags_on_situations_that_never_happen():
    rules = load_rules("output_spec")
    t = confirmed()                                               # no booking, no bags, no flight change
    _, extra = hybrid_judge(FakeLLM([]), "output_spec", rules, t.m)
    pos = extra["llm_rules"].index("O18") + 1
    r, extra = hybrid_judge(FakeLLM([pos]), "output_spec", rules, t.m, gate=True)
    assert extra["gated"] == ["O18"] and "O18" not in r.violated_ids
    r, _ = hybrid_judge(FakeLLM([pos]), "output_spec", rules, t.m, gate=False)
    assert "O18" in r.violated_ids


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
