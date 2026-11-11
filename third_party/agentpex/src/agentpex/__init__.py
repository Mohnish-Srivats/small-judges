# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
AgentPex: evaluation and platform integrations.

Uses the existing code in src/ without changing its layout. Ensures src is on
sys.path so that imports like test_gen, integrations, etc. work after install.
"""

import sys
from pathlib import Path

# Ensure the rest of src/ is importable (test_gen, integrations, utils, etc.)
_src = Path(__file__).resolve().parent.parent
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from agentpex.evaluate import evaluate

__all__ = ["evaluate"]
