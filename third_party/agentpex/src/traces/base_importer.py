# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Base Importer Class

Abstract base class for all trace import formats.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any, Optional
import json
import hashlib
import time
import sys

# Add src directory to path for imports
src_dir = Path(__file__).parent.parent
sys.path.insert(0, str(src_dir))

from test_generation.technique_manager import TechniqueManager
from test_generation.base_technique import SharedState
from test_gen import (
    get_available_analysis_techniques, 
    get_available_augmentation_techniques,
    TECHNIQUE_REGISTRY
)
from utils import print_warning


class BaseImporter(ABC):
    """Abstract base class for trace importers."""
    
    def __init__(self, input_file: str):
        """
        Initialize the importer.
        
        Args:
            input_file: Path to the input file
        """
        self.input_file = Path(input_file)
        self.input_data = None
        self.artifact_dir = None
        self.technique_manager = None
    
    @abstractmethod
    def _load_input_data(self) -> Dict[str, Any]:
        """
        Load and validate input JSON data.
        
        Returns:
            Dict containing the loaded data
            
        Raises:
            ValueError: If data format is invalid
        """
        pass
    
    @abstractmethod
    def _extract_system_prompt_and_tools(self) -> tuple[str, List[Dict[str, Any]]]:
        """
        Extract system prompt and tools from input data.
        
        Returns:
            Tuple of (system_prompt, tools)
        """
        pass
    
    @abstractmethod
    def _get_traces(self) -> List[Any]:
        """
        Get list of traces from input data.
        
        Returns:
            List of trace data
        """
        pass
    
    @abstractmethod
    def _process_trace(self, trace_data: Any, index: int, shared_state: SharedState) -> Dict[str, Any]:
        """
        Process a single trace and create test run data.
        
        Args:
            trace_data: The trace data to process
            index: Index of the trace
            shared_state: Shared state containing analysis data
            
        Returns:
            Dict containing the test run data
        """
        pass
    
    def _create_artifact_directory(self, content_for_hash: Dict[str, Any]) -> Path:
        """
        Create artifact directory with naming convention: {filename}-{hash}-{timestamp}.
        
        Args:
            content_for_hash: Content to hash for directory name
            
        Returns:
            Path to created artifact directory
        """
        content = json.dumps(content_for_hash, sort_keys=True)
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        
        timestamp = int(time.time())
        filename = self.input_file.stem
        dir_name = f"{filename}-{content_hash}-{timestamp}"
        
        artifacts_dir = Path("artifacts")
        artifacts_dir.mkdir(exist_ok=True)
        
        artifact_dir = artifacts_dir / dir_name
        artifact_dir.mkdir(exist_ok=True)
        
        print(f"Created artifact directory: {artifact_dir}")
        return artifact_dir
    
    def _initialize_technique_manager(self) -> TechniqueManager:
        """Initialize technique manager with all available techniques."""
        manager = TechniqueManager()
        
        for name, technique_class in TECHNIQUE_REGISTRY.items():
            manager.register_technique(name, technique_class())
        
        return manager
    
    def _extract_first_input(self, messages: List[Dict[str, Any]]) -> str:
        """Extract first user message as first_input."""
        for message in messages:
            if message.get('role') == 'user':
                content = message.get('content', '')
                if isinstance(content, str):
                    return content
                elif isinstance(content, list):
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get('type') == 'text':
                            text_parts.append(block.get('text', ''))
                    return ' '.join(text_parts)
        return ""
    
    def generate_analysis(self) -> SharedState:
        """Generate all analysis files using technique manager."""
        print("Generating analysis files...")
        
        analysis_techniques = get_available_analysis_techniques()
        shared_state = SharedState()
        
        system_prompt, tools = self._extract_system_prompt_and_tools()
        shared_state.set("system_prompt", system_prompt)
        shared_state.set("tools", tools)
        shared_state.set("artifact_dir", str(self.artifact_dir))
        
        try:
            for technique_name in analysis_techniques:
                print(f"Executing technique: {technique_name}")
                technique = self.technique_manager.get_technique(technique_name)
                if technique:
                    print(f"  Setting shared state for {technique_name}")
                    technique.shared_state = shared_state
                    print(f"  Generating intermediate data for {technique_name}")
                    intermediate_data = technique.generate_intermediate_data(feedback=None)
                    print(f"  Completed {technique_name}")
                    print(f"Technique '{technique_name}' completed (artifact-only technique)")
                else:
                    print_warning(f"Technique '{technique_name}' not found")
            
            self._save_analysis_files(shared_state)
            
            print("Analysis generation completed successfully")
            return shared_state
            
        except Exception as e:
            print(f"Error generating analysis: {e}")
            raise
    
    def _save_analysis_files(self, shared_state: SharedState):
        """Save all analysis files to artifact directory."""
        analysis_keys = shared_state.keys()
        
        for file_key in analysis_keys:
            data = shared_state.get(file_key)
            if data is not None:
                file_path = self.artifact_dir / f"{file_key}.json"
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"Saved {file_key}.json")
    
    def generate_test_runs(self, shared_state: SharedState):
        """Generate test run files for each trace."""
        traces = self._get_traces()
        print(f"Generating test run files for {len(traces)} traces...")
        
        for i, trace_data in enumerate(traces):
            print(f"Processing trace {i+1}/{len(traces)}")
            
            test_run_data = self._process_trace(trace_data, i, shared_state)
            
            test_run_file = self.artifact_dir / f"test_run_{test_run_data['trace_id']}.json"
            with open(test_run_file, 'w', encoding='utf-8') as f:
                json.dump(test_run_data, f, indent=2, ensure_ascii=False)
            
            print(f"Saved {test_run_file.name}")
    
    def _augment_test_with_techniques(self, test: Dict[str, Any], shared_state: SharedState) -> Dict[str, Any]:
        """
        Augment a test object using modular augmentation techniques.
        
        This uses the same pattern as test_gen.py's generate_tests_modular method,
        applying each augmentation technique in sequence.
        
        Args:
            test: Test object containing first_input and other metadata
            shared_state: Shared state containing system_prompt, tools, etc.
            
        Returns:
            Augmented test object with plan, init_state, fini_state, etc.
        """
        try:
            print("Augmenting test with modular techniques (plan, init_state, fini_state)...")
            
            # Get available augmentation techniques and filter out verification_questions
            augmentation_techniques = get_available_augmentation_techniques()
            # Exclude verification_questions for trace imports
            augmentation_techniques = [t for t in augmentation_techniques if t != 'verification_questions']
            print(f"Available augmentation techniques: {augmentation_techniques}")
            
            # Apply each augmentation technique in sequence
            augmented_test = test
            for technique_name in augmentation_techniques:
                print(f"  Applying {technique_name} augmentation...")
                
                try:
                    # Get technique from technique manager (same as analysis phase)
                    technique = self.technique_manager.get_technique(technique_name)
                    if not technique:
                        print_warning(f"Technique '{technique_name}' not found in technique manager")
                        continue
                    
                    # Set shared state for this technique
                    technique.shared_state = shared_state
                    
                    # Augment the test
                    augmented_test = technique.augment_test(augmented_test)
                    
                except Exception as e:
                    print_warning(f"Error applying {technique_name} augmentation: {e}")
                    # Continue with other techniques even if one fails
                    continue
            
            return augmented_test
            
        except Exception as e:
            print_warning(f"Error in test augmentation: {e}")
            return test
    
    def create_shared_state_file(self, shared_state: SharedState):
        """Create shared_state.json file with all analysis data."""
        shared_state_data = {
            "system_prompt": shared_state.get("system_prompt", ""),
            "tools": shared_state.get("tools", []),
            "artifact_dir": str(self.artifact_dir),
            **{key: shared_state.get(key, []) for key in shared_state.keys()}
        }
        
        shared_state_file = self.artifact_dir / "shared_state.json"
        with open(shared_state_file, 'w', encoding='utf-8') as f:
            json.dump(shared_state_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved shared_state.json")
    
    def run(self):
        """Run the complete import process."""
        print(f"Starting trace import from {self.input_file}")
        
        # Load data
        self.input_data = self._load_input_data()
        
        # Create artifact directory
        system_prompt, tools = self._extract_system_prompt_and_tools()
        self.artifact_dir = self._create_artifact_directory({
            'system_prompt': system_prompt,
            'tools': tools
        })
        
        print(f"Artifact directory: {self.artifact_dir}")
        
        # Initialize technique manager
        self.technique_manager = self._initialize_technique_manager()
        
        # Generate all analysis
        shared_state = self.generate_analysis()
        
        # Generate test run files
        self.generate_test_runs(shared_state)
        
        # Create shared state file
        self.create_shared_state_file(shared_state)
        
        print(f"\nImport completed successfully!")
        print(f"Artifact directory: {self.artifact_dir}")
        print(f"You can now run CLI evaluation on this directory.")
