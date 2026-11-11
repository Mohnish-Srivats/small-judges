# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Modular test generation techniques package.

Release scope: trace importer + trace evaluation only.
Analysis: output_specification, transition_spec, forbidden_edges.
Augmentation: plan, init_fini.
Evaluation: output_spec_eval, transition_spec_eval, forbidden_edges_eval,
  arg_groundedness_eval, arg_spec_eval, plan_eval, fini_state_eval, aggregation_eval.
"""

from .base_technique import BaseTestGenTechnique, SharedState
from .forbidden_edges_technique import ForbiddenEdgesTechnique
from .transition_spec_technique import TransitionSpecTechnique
from .output_specification_technique import OutputSpecificationTechnique
from .plan_augmentation_technique import PlanAugmentationTechnique
from .init_fini_augmentation_technique import InitFiniAugmentationTechnique
from .technique_manager import TechniqueManager
from .forbidden_edges_eval_technique import ForbiddenEdgesEvalTechnique
from .transition_spec_eval_technique import TransitionSpecEvalTechnique
from .arg_groundedness_eval_technique import ArgGroundednessEvalTechnique
from .arg_spec_eval_technique import ArgSpecEvalTechnique
from .output_spec_eval_technique import OutputSpecEvalTechnique
from .plan_eval_technique import PlanEvalTechnique
from .fini_state_eval_technique import FiniStateEvalTechnique
from .aggregation_eval_technique import AggregationEvalTechnique

__all__ = [
    'BaseTestGenTechnique',
    'SharedState',
    'ForbiddenEdgesTechnique',
    'TransitionSpecTechnique',
    'OutputSpecificationTechnique',
    'PlanAugmentationTechnique',
    'InitFiniAugmentationTechnique',
    'TechniqueManager',
    'ForbiddenEdgesEvalTechnique',
    'TransitionSpecEvalTechnique',
    'ArgGroundednessEvalTechnique',
    'ArgSpecEvalTechnique',
    'OutputSpecEvalTechnique',
    'PlanEvalTechnique',
    'FiniStateEvalTechnique',
    'AggregationEvalTechnique',
]
