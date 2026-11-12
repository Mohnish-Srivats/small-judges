"""Checks for judges/llm_judge.py. Run: small_judges/bin/python tests/test_llm_judge.py
(also works under pytest). No model or network needed.

The key test runs AgentPex's real judge method with a fake client, captures the prompt it would
send, and requires ours to be byte-for-byte identical when our changes are turned off.
"""
import glob
import json
import os
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("DEFAULT_LLM", "ollama:fake-model:1.0")      # AgentPex reads these at call time
os.environ.setdefault("OLLAMA_URL", "http://127.0.0.1:9/v1")
os.environ["LLM_CACHE_DISABLE"] = "1"

from judges import llm_judge as lj  # noqa: E402

TRACES = sorted(glob.glob(str(REPO / "data" / "traces" / "tau_sq_sim_*.json")))


def _sample_traces(n=6):
    return [json.load(open(p)) for p in random.Random(0).sample(TRACES, n)]


def _agentpex_prompt(judge_name, rule_texts, messages):
    """The (system, user) prompt AgentPex itself sends, captured with a fake API call."""
    from test_generation import output_spec_eval_technique as om, transition_spec_eval_technique as tm
    mod = om if judge_name == "output_spec" else tm
    captured = {}

    def fake(client, **kw):
        captured.update(kw)
        msg = SimpleNamespace(content='{"reasoning": "x", "score": 50}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    real, mod.cached_chat_create = mod.cached_chat_create, fake
    try:
        if judge_name == "output_spec":
            score, _ = mod.OutputSpecEvalTechnique()._evaluate_output_spec_compliance_with_llm(
                messages, list(rule_texts), None, None)
        else:
            score, _ = mod.TransitionSpecEvalTechnique()._evaluate_transition_specs_with_llm(
                messages, list(rule_texts))
    finally:
        mod.cached_chat_create = real
    assert score == 50, "fake call did not go through AgentPex's normal path"
    return captured["messages"][0]["content"], captured["messages"][1]["content"]


def test_identical_to_agentpex_when_changes_off():
    for judge_name in lj.JUDGES:
        rules = lj.load_rules(judge_name)
        for t in _sample_traces():
            sys_ap, user_ap = _agentpex_prompt(judge_name, [r["text"] for r in rules], t["messages"])
            p = lj.build_prompt(judge_name, rules, t["messages"], violated_rules=False)
            assert p.system == sys_ap, f"{judge_name}: system prompt differs"
            assert p.user == user_ap, f"{judge_name}: user prompt differs on {t['trace_id']}"


def test_violated_rules_field_is_the_only_change():
    for judge_name in lj.JUDGES:
        rules, t = lj.load_rules(judge_name), _sample_traces(1)[0]
        base = lj.build_prompt(judge_name, rules, t["messages"], violated_rules=False).user
        new = lj.build_prompt(judge_name, rules, t["messages"]).user
        assert new.count('"violated_rules"') == 1
        # removing the inserted line (and the indentation added after it) gives AgentPex's prompt back
        assert re.sub(re.escape(lj.VIOLATED_LINE) + r"\n *", "", new, count=1) == base
        assert new.index('"reasoning"') < new.index('"violated_rules"') < new.index('"score"')


def test_conv_first_moves_sections_and_keeps_content():
    for judge_name in lj.JUDGES:
        rules, t = lj.load_rules(judge_name), _sample_traces(1)[0]
        a = lj.build_prompt(judge_name, rules, t["messages"]).user
        b = lj.build_prompt(judge_name, rules, t["messages"], conv_first=True).user
        rules_h, conv_h, _ = lj.SECTIONS[judge_name]
        assert a.index(rules_h) < a.index(conv_h) and b.index(conv_h) < b.index(rules_h)
        assert sorted(a) == sorted(b), "conv_first must only reorder text"


def test_shuffle_and_id_mapping():
    rules = lj.load_rules("output_spec")
    t = _sample_traces(1)[0]
    order = lj.shuffled_order([r["id"] for r in rules], seed=7)
    assert order == lj.shuffled_order([r["id"] for r in rules], seed=7) != [r["id"] for r in rules]
    p = lj.build_prompt("output_spec", rules, t["messages"], order=order)
    text = {r["id"]: r["text"] for r in rules}
    lines = [ln.strip() for ln in p.user.splitlines()]
    for k, rid in enumerate(order, 1):
        assert f"{k}. {text[rid]}" in lines
    # judge cites positions 1 and 3 -> mapped through the shown order
    score, ids, invalid, _, err = lj.parse('{"reasoning": "r", "violated_rules": [1, "3", 99], "score": 40}',
                                           p.position_ids)
    assert (score, ids, invalid, err) == (40.0, sorted([order[0], order[2]]), [99], None)


def test_parse_failures_are_reported():
    ids = ["O01", "O02"]
    assert lj.parse("", ids)[4] == "empty response"
    assert lj.parse("not json at all", ids)[4] is not None
    assert "violated_rules" in lj.parse('{"reasoning": "r", "score": 70}', ids)[4]
    assert "score" in lj.parse('{"reasoning": "r", "violated_rules": []}', ids)[4]


def test_checker_ids_are_merged():
    class Fake:
        def complete(self, system, user):
            return {"text": '{"reasoning": "r", "violated_rules": [2], "score": 80}', "finish_reason": "stop",
                    "usage": {}, "latency_s": 0.1, "attempts": 1, "error": None}
    rules, t = lj.load_rules("output_spec"), _sample_traces(1)[0]
    r = lj.judge(Fake(), "output_spec", rules, t["messages"], checker_ids=["O05", "O02"])
    assert r.llm_ids == ["O02"] and r.checker_ids == ["O02", "O05"] and r.violated_ids == ["O02", "O05"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
