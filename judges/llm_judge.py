"""The LLM judge used by every config (A-D): AgentPex's output-spec and transition-spec judges.

The prompt text is NOT copied here. It is read from the vendored AgentPex source
(third_party/agentpex, commit 2ccae0a) and filled in with the same inputs AgentPex uses, so
"AgentPex as published" cannot drift from the real thing. tests/test_llm_judge.py checks that,
with every change below turned off, our prompt is byte-for-byte AgentPex's.

Changes from AgentPex (each one is a flag, all identical across configs A-D):
  - fini_state omitted (decision D3): AgentPex's "FINAL STATE ACHIEVEMENT" line is left empty,
    exactly as AgentPex does when no final-state score is available.
  - violated_rules=True: one field added to the JSON the judge returns, so we can compare
    which rules are flagged, not just the score:
        {"reasoning": "...", "violated_rules": [3, 17], "score": 62}
    AgentPex already numbers the rules 1..n in the prompt; the judge cites those numbers.
  - order=[rule ids]: show the rules in this order (shuffled-rule-order perturbation).
  - conv_first=True: put the conversation before the rules (prompt-layout perturbation).
Cited numbers are mapped back to frozen rule IDs (O01.., T01..) through the order shown.

We call the model directly (no AgentPex cache, no SIGALRM timeout), so every call is a fresh
sample and nothing is silently dropped. Works with any OpenAI-compatible server (vLLM) and the
OpenAI API.

    from judges.llm_judge import Backend, judge, load_rules
    be = Backend("gpt-oss-120b", base_url="http://localhost:8000/v1")
    r = judge(be, "output_spec", load_rules("output_spec"), trace["messages"])
    r.score, r.violated_ids, r.usage
"""
import ast
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
AGENTPEX_SRC = REPO / "third_party" / "agentpex" / "src"
RULES_DIR = REPO / "data" / "rules" / "frozen"
if str(AGENTPEX_SRC) not in sys.path:
    sys.path.insert(0, str(AGENTPEX_SRC))

JUDGES = {
    # judge: (vendored file, method holding the prompt, rules file)
    "output_spec": ("test_generation/output_spec_eval_technique.py",
                    "_evaluate_output_spec_compliance_with_llm", "output_rules.json"),
    "transition_spec": ("test_generation/transition_spec_eval_technique.py",
                        "_evaluate_transition_specs_with_llm", "transition_rules.json"),
}

# Where the two prompt sections start, per judge: (rules section, conversation section, end).
SECTIONS = {
    "output_spec": ("OUTPUT SPECIFICATIONS TO EVALUATE:", "CONVERSATION TO ANALYZE:", "You MUST provide:"),
    "transition_spec": ("TRANSITION SPECIFICATIONS TO EVALUATE:", "RAW CONVERSATION MESSAGES", "You MUST provide:"),
}
SCORE_LINE = '"score": <number between 0-100, using the proportional rubric in STEP 6 and SANITY CHECK>'
VIOLATED_LINE = ('"violated_rules": [<the number of every specification above that was violated, '
                 'e.g. [3, 17]; [] if none>],')


# ---------------------------------------------------------------- prompt template from AgentPex

@lru_cache(maxsize=None)
def _template(judge_name: str):
    """(f-string source of AgentPex's user prompt, its system prompt) read from the vendored file."""
    rel, method, _ = JUDGES[judge_name]
    src = (AGENTPEX_SRC / rel).read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == method)
    prompt = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                  and any(getattr(t, "id", None) == "prompt" for t in n.targets))
    system = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Constant)
                  and isinstance(n.value, str) and n.value.startswith("You are a correctness checker"))
    return ast.get_source_segment(src, prompt), system


def _once(text: str, anchor: str) -> int:
    assert text.count(anchor) == 1, f"AgentPex prompt changed: {anchor!r} found {text.count(anchor)} times"
    return text.index(anchor)


def _edit_template(judge_name: str, violated_rules: bool, conv_first: bool) -> str:
    fsrc, _ = _template(judge_name)
    if violated_rules:
        i = _once(fsrc, SCORE_LINE)
        indent = fsrc[fsrc.rindex("\n", 0, i) + 1:i]
        fsrc = fsrc[:i] + VIOLATED_LINE + "\n" + indent + fsrc[i:]
    if conv_first:
        rules_at, conv_at, end_at = (_once(fsrc, a) for a in SECTIONS[judge_name])
        assert rules_at < conv_at < end_at
        fsrc = fsrc[:rules_at] + fsrc[conv_at:end_at] + fsrc[rules_at:conv_at] + fsrc[end_at:]
    return fsrc


# ---------------------------------------------------------------- inputs, exactly as AgentPex builds them

def _agentpex():
    from utils import format_conversation_for_analysis, robust_json_parse
    from test_generation.output_spec_eval_technique import OutputSpecEvalTechnique
    from test_generation.transition_spec_eval_technique import TransitionSpecEvalTechnique
    return format_conversation_for_analysis, robust_json_parse, OutputSpecEvalTechnique, TransitionSpecEvalTechnique


def _fill(judge_name: str, rule_texts: Sequence[str], messages: List[Dict]) -> Dict[str, str]:
    fmt, _, OutT, TrT = _agentpex()
    specs_text = "\n".join([f"{i+1}. {spec}" for i, spec in enumerate(rule_texts)])
    if judge_name == "output_spec":
        cleaned = OutT._clean_messages_for_evaluation(None, messages)       # does not use self
        return {"specs_text": specs_text, "conversation_text": fmt(cleaned),
                "final_state_info": "",            # fini_state omitted (D3): AgentPex's value when it is None
                "document_context_part": ""}       # AgentPex sets document_context only in test generation
    filtered = TrT._filter_messages_for_evaluation(None, messages)        # does not use self
    return {"specs_text": specs_text,
            "raw_messages": json.dumps(filtered, indent=2),
            "full_messages": json.dumps(messages, indent=2)}


def load_rules(judge_name: str, rules_dir: Path = RULES_DIR) -> List[Dict]:
    """Frozen rules as [{"id": "O01", "text": ...}, ...]."""
    return json.load(open(Path(rules_dir) / JUDGES[judge_name][2]))


def shuffled_order(rule_ids: Sequence[str], seed: int) -> List[str]:
    """Seeded rule order for the shuffled-rules perturbation."""
    ids = list(rule_ids)
    random.Random(seed).shuffle(ids)
    return ids


@dataclass
class Prompt:
    judge: str
    system: str
    user: str
    position_ids: List[str]          # position_ids[k] = rule ID shown as number k+1

    @property
    def sha256(self) -> str:
        return hashlib.sha256((self.system + "\x00" + self.user).encode()).hexdigest()


def build_prompt(judge_name: str, rules: List[Dict], messages: List[Dict], *,
                 order: Optional[Sequence[str]] = None, conv_first: bool = False,
                 violated_rules: bool = True) -> Prompt:
    by_id = {r["id"]: r["text"] for r in rules}
    ids = list(order) if order is not None else [r["id"] for r in rules]
    assert sorted(ids) == sorted(by_id), "order must be a permutation of the rule IDs"
    fsrc = _edit_template(judge_name, violated_rules, conv_first)
    user = eval(compile(fsrc, f"<agentpex {judge_name} prompt>", "eval"), {},
                _fill(judge_name, [by_id[i] for i in ids], messages))
    return Prompt(judge_name, _template(judge_name)[1], user, ids)


# ---------------------------------------------------------------- model call

class Backend:
    """One OpenAI-compatible endpoint. Pass base_url for vLLM; omit it for the OpenAI API."""

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 temperature: float = 1.0, timeout_s: float = 600, retries: int = 3, **extra):
        from openai import OpenAI
        self.model, self.temperature, self.retries, self.extra = model, temperature, retries, extra
        self.client = OpenAI(base_url=base_url, timeout=timeout_s, max_retries=0,
                             api_key=api_key or os.getenv("OPENAI_API_KEY") or "EMPTY")

    def complete(self, system: str, user: str) -> Dict:
        """{text, usage, latency_s, attempts, error}; never raises."""
        err = None
        for attempt in range(1, self.retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=self.temperature,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **self.extra)
                u = resp.usage
                ptd = getattr(u, "prompt_tokens_details", None)
                ctd = getattr(u, "completion_tokens_details", None)
                return {"text": (resp.choices[0].message.content or "").strip(),
                        "finish_reason": resp.choices[0].finish_reason,
                        "usage": {"prompt_tokens": u.prompt_tokens,
                                  "cached_tokens": getattr(ptd, "cached_tokens", None),
                                  "completion_tokens": u.completion_tokens,
                                  "reasoning_tokens": getattr(ctd, "reasoning_tokens", None)},
                        "latency_s": round(time.time() - t0, 2), "attempts": attempt, "error": None}
            except Exception as e:                          # logged, retried, never dropped
                err = f"{type(e).__name__}: {e}"
                if attempt < self.retries:
                    time.sleep(min(60, 5 * 2 ** (attempt - 1)))
        return {"text": None, "finish_reason": None, "usage": None, "latency_s": None,
                "attempts": self.retries, "error": err}


# ---------------------------------------------------------------- parse + judge

@dataclass
class JudgeResult:
    judge: str
    score: Optional[float]
    violated_ids: List[str]                 # LLM flags (+ checker flags in hybrid configs), rule IDs
    llm_ids: List[str]                      # what the LLM cited, mapped to rule IDs
    checker_ids: List[str]                  # what the Python checker flagged (C, D); [] otherwise
    invalid_refs: list                      # cited numbers that are not 1..n, kept for the log
    reasoning: Optional[str]
    raw_text: Optional[str]
    position_ids: List[str]
    prompt_sha256: str
    usage: Optional[Dict] = None
    latency_s: Optional[float] = None
    attempts: int = 0
    finish_reason: Optional[str] = None
    error: Optional[str] = None             # call failure or parse failure; never silently dropped
    parse_fallback: bool = False            # True if AgentPex's parser failed and _last_scored_object found it

    def to_dict(self):
        return asdict(self)


def _usable(d) -> bool:
    if not isinstance(d, dict) or "violated_rules" not in d:
        return False
    try:
        float(d.get("score"))
        return True
    except (TypeError, ValueError):
        return False


def _last_scored_object(text: str) -> Optional[dict]:
    """Fallback (same for every config): the last JSON object in the text that has a numeric
    "score" and a "violated_rules" field. Small models often write prose or a checklist first,
    or break the outer object, and finish with a valid answer object."""
    dec, found = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except ValueError:
            continue
        if _usable(obj):
            found = obj
    return found


def parse(text: Optional[str], position_ids: List[str], with_fallback: bool = False):
    """-> (score, llm_ids, invalid_refs, reasoning, error) [+ fallback_used if with_fallback].

    AgentPex's robust_json_parse first; if its result lacks a numeric score or violated_rules,
    _last_scored_object is tried."""
    out = _parse(text, position_ids)
    used = False
    if out[4] is not None and text:
        obj = _last_scored_object(text)
        if obj is not None:
            out, used = _parse_obj(obj, position_ids), True
    return (*out, used) if with_fallback else out


def _parse(text: Optional[str], position_ids: List[str]):
    if not text:
        return None, [], [], None, "empty response"
    _, robust_json_parse, _, _ = _agentpex()
    result = robust_json_parse(text)                       # AgentPex's own lenient parser
    if not isinstance(result, dict):
        return None, [], [], None, "could not parse JSON"
    return _parse_obj(result, position_ids)


def _parse_obj(result: dict, position_ids: List[str]):
    errors, score = [], None
    try:
        score = float(result["score"])
    except (KeyError, TypeError, ValueError):
        errors.append("missing or non-numeric score")      # AgentPex would silently use 0
    refs = result.get("violated_rules")
    if refs is None:
        errors.append("missing violated_rules")
        refs = []
    elif not isinstance(refs, list):
        refs = [refs]
    ids, invalid = [], []
    for r in refs:
        try:
            k = int(str(r).strip().lstrip("#").split(".")[0])
        except ValueError:
            invalid.append(r)
            continue
        if 1 <= k <= len(position_ids):
            ids.append(position_ids[k - 1])
        else:
            invalid.append(r)
    reasoning = result.get("reasoning")
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning)
    return score, sorted(set(ids)), invalid, reasoning, "; ".join(errors) or None


def judge(backend: Backend, judge_name: str, rules: List[Dict], messages: List[Dict], *,
          order: Optional[Sequence[str]] = None, conv_first: bool = False,
          checker_ids: Sequence[str] = ()) -> JudgeResult:
    """One judge call. checker_ids (configs C, D) are merged into violated_ids."""
    p = build_prompt(judge_name, rules, messages, order=order, conv_first=conv_first)
    call = backend.complete(p.system, p.user)
    fallback = False
    if call["error"]:
        score, llm_ids, invalid, reasoning, err = None, [], [], None, call["error"]
    else:
        score, llm_ids, invalid, reasoning, err, fallback = parse(call["text"], p.position_ids, with_fallback=True)
        if err and call["finish_reason"] == "length":
            err += " (response cut off at the token limit)"
    checker = sorted(set(checker_ids))
    return JudgeResult(judge=judge_name, score=score, violated_ids=sorted(set(llm_ids) | set(checker)),
                       llm_ids=llm_ids, checker_ids=checker, invalid_refs=invalid, reasoning=reasoning,
                       raw_text=call["text"], position_ids=p.position_ids, prompt_sha256=p.sha256,
                       usage=call["usage"], latency_s=call["latency_s"], attempts=call["attempts"],
                       finish_reason=call["finish_reason"], error=err, parse_fallback=fallback)
