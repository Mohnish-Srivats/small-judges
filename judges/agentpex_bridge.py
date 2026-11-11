"""Run AgentPex's own (vendored, unmodified) rule extraction and judges against any
OpenAI-compatible endpoint, recording tokens and latency for every LLM call.

AgentPex reads its model from env vars ("provider:model:temperature"). Its `ollama` provider
is just an OpenAI client with a custom base_url, so it works for a local vLLM server too.

Usage capture: AgentPex discards the API response's `usage`, so we wrap the client returned
by its `get_client` (patched per module) and log every call. AgentPex code itself is untouched.
"""

import os
import sys
import time
from pathlib import Path

AGENTPEX_SRC = Path(__file__).resolve().parent.parent / "third_party" / "agentpex" / "src"

CALL_LOG = []  # one dict per LLM call: caller, model, tokens, latency


def configure(base_url, model, temperature=1.0, timeout_s=900, api_key=None):
    """Point every AgentPex component at one model. Must run before importing AgentPex."""
    if api_key:  # OpenAI API
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = base_url
        provider = "openai"
    else:  # local OpenAI-compatible server (vLLM)
        os.environ["OLLAMA_URL"] = base_url
        provider = "ollama"
    os.environ["DEFAULT_LLM"] = f"{provider}:{model}:{temperature}"
    os.environ["LLM_CACHE_DISABLE"] = "1"  # cached replies would fake a 0% rerun flip rate
    # AgentPex's defaults (23 s / 15 s) silently drop slow judge calls; raise them.
    for var in ("OUTPUT_SPEC_EVAL_TIMEOUT", "TRANSITION_SPEC_EVAL_TIMEOUT"):
        os.environ[var] = str(timeout_s)
    if str(AGENTPEX_SRC) not in sys.path:
        sys.path.insert(0, str(AGENTPEX_SRC))


class _LoggedCompletions:
    def __init__(self, inner, caller):
        self._inner, self._caller = inner, caller

    def create(self, **kw):
        t0 = time.time()
        resp = self._inner.create(**kw)
        u = getattr(resp, "usage", None)
        details = getattr(u, "completion_tokens_details", None)
        CALL_LOG.append({
            "caller": self._caller, "model": kw.get("model"),
            "prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "latency_s": round(time.time() - t0, 2),
        })
        return resp


class _LoggedClient:
    def __init__(self, inner, caller):
        self._inner = inner
        self.chat = type("Chat", (), {"completions": _LoggedCompletions(inner.chat.completions, caller)})()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _patch_get_client(module, caller):
    original = module.get_client
    module.get_client = lambda provider: _LoggedClient(original(provider), caller)


def extract_rules(policy, tools, artifact_dir):
    """AgentPex's output-spec and transition-spec extraction (generate -> validate -> retry)."""
    from test_generation.base_technique import SharedState
    from test_generation import output_specification_technique as ost, transition_spec_technique as tst
    _patch_get_client(ost, "extract_output_spec")
    _patch_get_client(tst, "extract_transition_spec")

    state = SharedState()
    state.set("system_prompt", policy)
    state.set("tools", tools)
    state.set("artifact_dir", str(artifact_dir))
    out = ost.OutputSpecificationTechnique(state).generate_intermediate_data(feedback=None)
    trans = tst.TransitionSpecTechnique(state).generate_intermediate_data(feedback=None)
    return out["output_specification"], trans["transition_specs"]


def run_judge(judge, messages, rules):
    """Run AgentPex's output_spec_eval or transition_spec_eval once. Returns (score, reasoning, call)."""
    from test_generation.base_technique import SharedState
    if judge == "output_spec":
        from test_generation import output_spec_eval_technique as mod
        cls, rules_key = mod.OutputSpecEvalTechnique, "output_specification"
    elif judge == "transition_spec":
        from test_generation import transition_spec_eval_technique as mod
        cls, rules_key = mod.TransitionSpecEvalTechnique, "transition_specs"
    else:
        raise ValueError(judge)
    if not getattr(mod, "_logged", False):
        _patch_get_client(mod, judge)
        mod._logged = True

    state = SharedState()
    state.set("messages", messages)
    state.set(rules_key, rules)
    n_before = len(CALL_LOG)
    cls(state).evaluate()
    call = CALL_LOG[-1] if len(CALL_LOG) > n_before else None
    return state.get(f"{judge}_eval_score"), state.get(f"{judge}_eval_reasoning"), call
