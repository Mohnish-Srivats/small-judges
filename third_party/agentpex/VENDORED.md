# Vendored from microsoft/agentpex

- Source: https://github.com/microsoft/agentpex
- Commit: 2ccae0a953d41ffa1f4f816fdcf34b133ab46a04 (2026-04-29)
- License: MIT (LICENSE.TXT)
- `src/` and `requirements.txt` are copied unmodified (only the sample `src/.env.ollama` is left out).
  We call AgentPex's own code for trace conversion (`data/build_traces.py`), rule extraction and
  the output/transition judges, so the prompts are exactly the released ones.
