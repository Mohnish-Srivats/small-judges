# Vendored from microsoft/agentpex

- Source: https://github.com/microsoft/agentpex
- Commit: 2ccae0a953d41ffa1f4f816fdcf34b133ab46a04 (2026-04-29)
- License: MIT (LICENSE.TXT)
- Files are copied unmodified. Only the files we use are included:
  - `src/traces/tau_sq_importer.py`: we load `_convert_tau_sq_messages_to_openai_format` from it (see `data/build_traces.py`)
  - `src/traces/tau_sq_airline_tools.py`: `AIRLINE_TOOLS`, the tool schema AgentPex uses for the airline domain
