# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Dict

from .base import BaseRunAggregationEval

# Release scope: no run-level aggregations (they depended on excluded evals)
RUN_AGGREGATION_EVALS: Dict[str, BaseRunAggregationEval] = {}

__all__ = [
    'BaseRunAggregationEval',
    'RUN_AGGREGATION_EVALS',
]
