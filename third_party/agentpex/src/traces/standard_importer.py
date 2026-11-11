# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Standard Format Importer

Imports traces in the standard format:
{
    "system_prompt": "...",
    "tools": [...],
    "traces": [
        {
            "model": "model_name",
            "messages": [...]
        },
        ...
    ]
}
"""

import time
from typing import Dict, List, Any
from .base_importer import BaseImporter
from test_generation.base_technique import SharedState


class StandardImporter(BaseImporter):
    """Importer for standard format traces."""
    
    def _load_input_data(self) -> Dict[str, Any]:
        """Load and validate input JSON data."""
        import json
        
        try:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Validate standard format
            required_fields = ['system_prompt', 'tools', 'traces']
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            if not isinstance(data['traces'], list):
                raise ValueError("'traces' must be a list")
            
            if not data['traces']:
                raise ValueError("'traces' list cannot be empty")
            
            print(f"Loaded {len(data['traces'])} traces from {self.input_file}")
            return data
            
        except Exception as e:
            print(f"Error loading input file: {e}")
            raise
    
    def _extract_system_prompt_and_tools(self) -> tuple[str, List[Dict[str, Any]]]:
        """Extract system prompt and tools from input data."""
        return (
            self.input_data['system_prompt'],
            self.input_data['tools']
        )
    
    def _get_traces(self) -> List[Any]:
        """Get list of traces from input data."""
        return self.input_data['traces']
    
    def _process_trace(self, trace_data: Any, index: int, shared_state: SharedState) -> Dict[str, Any]:
        """Process a single trace and create test run data."""
        # Handle both old format (array of messages) and new format (object with model and messages)
        if isinstance(trace_data, list):
            # Old format: trace_data is directly an array of messages
            trace_messages = trace_data
            model_name = "imported"  # fallback for old format
        else:
            # New format: trace_data is an object with model and messages
            trace_messages = trace_data.get('messages', [])
            model_name = trace_data.get('model', 'imported')
        
        # Extract first input
        first_input = self._extract_first_input(trace_messages)
        
        # Create initial test object for augmentation
        test_for_augmentation = {
            "first_input": first_input,
            "technique": "imported",  # Mark as imported trace
        }
        
        # Augment test with modular techniques (plan, init_state, fini_state)
        augmented_test = self._augment_test_with_techniques(
            test_for_augmentation,
            shared_state
        )
        
        # Create test run data
        test_run_data = {
            "trace_id": f"imported_trace_{index+1}_{int(time.time())}",
            "timestamp": time.time(),
            "provider": "imported",
            "model": model_name,
            "temperature": 0.0,
            "metadata": {
                "imported_from": str(self.input_file),
                "trace_index": index
            },
            "used_failure_tool": False,
            "used_completion_tool": False,
            "first_action_failure": False,
            "messages": trace_messages,
            "first_input": first_input,
            "init_state": augmented_test.get("init_state", ""),
            "fini_state": augmented_test.get("fini_state", ""),
            "plan": augmented_test.get("plan", ""),
            # Include all analysis data dynamically
            **{key: shared_state.get(key, []) for key in shared_state.keys()}
        }
        
        return test_run_data
