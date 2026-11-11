# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Technique Manager for orchestrating multiple test generation techniques.
Handles dependency resolution, execution order, and composition.
"""

import logging
from typing import List, Dict, Set, Optional, Any
from .base_technique import BaseTestGenTechnique, SharedState
from .forbidden_edges_technique import ForbiddenEdgesTechnique
from .transition_spec_technique import TransitionSpecTechnique
from .output_specification_technique import OutputSpecificationTechnique
from .plan_augmentation_technique import PlanAugmentationTechnique
from .init_fini_augmentation_technique import InitFiniAugmentationTechnique
from .arg_groundedness_eval_technique import ArgGroundednessEvalTechnique
from .arg_spec_eval_technique import ArgSpecEvalTechnique
from .output_spec_eval_technique import OutputSpecEvalTechnique
from .plan_eval_technique import PlanEvalTechnique
from .transition_spec_eval_technique import TransitionSpecEvalTechnique
from .fini_state_eval_technique import FiniStateEvalTechnique
from .aggregation_eval_technique import AggregationEvalTechnique
from .forbidden_edges_eval_technique import ForbiddenEdgesEvalTechnique

# Release scope: trace importer + trace evaluation only (no test generation)
TECHNIQUE_REGISTRY = {
    "output_specification": OutputSpecificationTechnique,
    "transition_spec": TransitionSpecTechnique,
    "forbidden_edges": ForbiddenEdgesTechnique,
    "plan": PlanAugmentationTechnique,
    "init_fini": InitFiniAugmentationTechnique,
    "output_spec_eval": OutputSpecEvalTechnique,
    "transition_spec_eval": TransitionSpecEvalTechnique,
    "forbidden_edges_eval": ForbiddenEdgesEvalTechnique,
    "arg_groundedness_eval": ArgGroundednessEvalTechnique,
    "arg_spec_eval": ArgSpecEvalTechnique,
    "plan_eval": PlanEvalTechnique,
    "fini_state_eval": FiniStateEvalTechnique,
    "aggregation_eval": AggregationEvalTechnique,
}

def get_all_techniques() -> Dict[str, BaseTestGenTechnique]:
    """Get all available technique classes for CLI flag registration."""
    return TECHNIQUE_REGISTRY


class TechniqueManager:
    """
    Manages multiple test generation techniques, handles dependency resolution,
    and orchestrates their execution.
    """
    
    def __init__(self):
        self.techniques: Dict[str, BaseTestGenTechnique] = {}
        self.logger = logging.getLogger(__name__)
    
    def register_technique(self, name: str, technique: BaseTestGenTechnique) -> None:
        """
        Register a test generation technique.
        
        Args:
            name: Unique name for the technique
            technique: The technique instance to register
        """
        self.techniques[name] = technique
        self.logger.info(f"Registered technique: {name}")
    
    def get_technique(self, name: str) -> Optional[BaseTestGenTechnique]:
        """Get a registered technique by name."""
        return self.techniques.get(name)
    
    def list_techniques(self) -> List[str]:
        """List all registered technique names."""
        return list(self.techniques.keys())
    
    def _build_dependency_graph(self, technique_names: List[str]) -> Dict[str, Set[str]]:
        """
        Build a dependency graph for the given techniques.
        
        Args:
            technique_names: List of technique names to include
            
        Returns:
            Dictionary mapping technique name to set of techniques it depends on
        """
        dependency_graph = {}
        
        for name in technique_names:
            if name not in self.techniques:
                raise ValueError(f"Unknown technique: {name}")
            
            technique = self.techniques[name]
            dependencies = set()
            
            # Check which other techniques can provide required data
            required_data = technique.get_requires()
            optional_data = technique.get_optional_requires()
            
            for other_name in technique_names:
                if other_name == name:
                    continue
                    
                other_technique = self.techniques[other_name]
                produced_data = other_technique.get_produces()
                
                # Add dependency if other technique produces required data
                if any(req in produced_data for req in required_data):
                    dependencies.add(other_name)
                # Add soft dependency for optional data
                elif any(opt in produced_data for opt in optional_data):
                    dependencies.add(other_name)
            
            dependency_graph[name] = dependencies
        
        return dependency_graph
    
    def _resolve_execution_order(self, technique_names: List[str]) -> List[str]:
        """
        Resolve the execution order for techniques based on dependencies.
        Uses topological sorting to ensure dependencies are satisfied.
        
        Args:
            technique_names: List of technique names to order
            
        Returns:
            List of technique names in execution order
            
        Raises:
            ValueError: If circular dependencies are detected
        """
        dependency_graph = self._build_dependency_graph(technique_names)
        
        # Topological sort using Kahn's algorithm
        in_degree = {name: 0 for name in technique_names}
        
        # Calculate in-degrees
        for name in technique_names:
            for dependency in dependency_graph[name]:
                in_degree[name] += 1
        
        # Initialize queue with nodes having no dependencies
        queue = [name for name in technique_names if in_degree[name] == 0]
        execution_order = []
        
        while queue:
            current = queue.pop(0)
            execution_order.append(current)
            
            # Update in-degrees for dependent techniques
            for name in technique_names:
                if current in dependency_graph[name]:
                    in_degree[name] -= 1
                    if in_degree[name] == 0:
                        queue.append(name)
        
        # Check for circular dependencies
        if len(execution_order) != len(technique_names):
            remaining = set(technique_names) - set(execution_order)
            raise ValueError(f"Circular dependencies detected among techniques: {remaining}")
        
        return execution_order
    
    def _validate_requirements(self, technique_names: List[str]) -> None:
        """
        Validate that all required data can be satisfied by the given techniques.
        
        Args:
            technique_names: List of technique names to validate
            
        Raises:
            ValueError: If requirements cannot be satisfied
        """
        all_produced_data = set()
        for name in technique_names:
            technique = self.techniques[name]
            all_produced_data.update(technique.get_produces())
        
        for name in technique_names:
            technique = self.techniques[name]
            required_data = technique.get_requires()
            
            unsatisfied = set(required_data) - all_produced_data
            if unsatisfied:
                raise ValueError(
                    f"Technique '{name}' requires data {unsatisfied} "
                    f"which cannot be produced by any of the selected techniques"
                )
    
    def execute_techniques(
        self,
        technique_names: List[str],
        personas: List[Dict[str, Any]],
        system_prompt: str,
        tools: List[Dict[str, Any]],
        shared_state: Optional[SharedState] = None
    ) -> SharedState:
        """
        Execute multiple techniques in dependency order.
        
        Args:
            technique_names: List of technique names to execute
            personas: List of persona configurations
            system_prompt: System prompt for agents
            tools: List of available tools
            shared_state: Optional existing shared state to continue from
            
        Returns:
            SharedState containing all generated data
        """
        if not technique_names:
            raise ValueError("No techniques specified")
        
        # Validate all techniques exist
        for name in technique_names:
            if name not in self.techniques:
                raise ValueError(f"Unknown technique: {name}")
        
        # Validate requirements can be satisfied
        self._validate_requirements(technique_names)
        
        # Resolve execution order
        execution_order = self._resolve_execution_order(technique_names)
        self.logger.info(f"Execution order: {execution_order}")
        
        # Initialize shared state if not provided
        if shared_state is None:
            shared_state = SharedState()
        
        # Execute techniques in order
        for technique_name in execution_order:
            technique = self.techniques[technique_name]
            self.logger.info(f"Executing technique: {technique_name}")
            
            try:
                # Generate intermediate data
                intermediate_data = technique.generate_intermediate_data(
                    personas=personas,
                    system_prompt=system_prompt,
                    tools=tools,
                    shared_state=shared_state
                )
                
                # Generate tests
                tests = technique.generate_tests(
                    personas=personas,
                    system_prompt=system_prompt,
                    tools=tools,
                    intermediate_data=intermediate_data,
                    shared_state=shared_state
                )
                
                # Add tests to shared state
                existing_tests = shared_state.get("tests_dynamic", [])
                existing_tests.extend(tests)
                shared_state.set("tests_dynamic", existing_tests)
                
                self.logger.info(
                    f"Technique '{technique_name}' generated {len(tests)} tests"
                )
                
            except Exception as e:
                self.logger.error(f"Error executing technique '{technique_name}': {e}")
                raise
        
        return shared_state
    
    def compose_techniques(
        self,
        technique_configs: List[Dict[str, Any]],
        personas: List[Dict[str, Any]],
        system_prompt: str,
        tools: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Compose multiple techniques and return combined test results.
        
        Args:
            technique_configs: List of technique configurations
                Each config should have 'name' and optional 'params'
            personas: List of persona configurations
            system_prompt: System prompt for agents
            tools: List of available tools
            
        Returns:
            Combined list of generated tests
        """
        technique_names = [config['name'] for config in technique_configs]
        
        # Execute techniques
        shared_state = self.execute_techniques(
            technique_names=technique_names,
            personas=personas,
            system_prompt=system_prompt,
            tools=tools
        )
        
        # Return combined tests
        return shared_state.get("tests_dynamic", [])
    
    def get_technique_info(self, name: str) -> Dict[str, Any]:
        """
        Get information about a technique including its dependencies.
        
        Args:
            name: Name of the technique
            
        Returns:
            Dictionary containing technique information
        """
        if name not in self.techniques:
            raise ValueError(f"Unknown technique: {name}")
        
        technique = self.techniques[name]
        return {
            "name": name,
            "produces": technique.get_produces(),
            "requires": technique.get_requires(),
            "optional_requires": technique.get_optional_requires(),
            "description": getattr(technique, '__doc__', 'No description available')
        }
    
    def list_technique_info(self) -> List[Dict[str, Any]]:
        """List information for all registered techniques."""
        return [self.get_technique_info(name) for name in self.techniques.keys()]
