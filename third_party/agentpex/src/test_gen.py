# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from utils import get_client, Colors, print_header, print_subheader, print_test_info, print_success, print_warning, print_error, print_user_input, print_assistant_response, print_tool_call, print_tool_output, print_state_transition, print_test_failure, print_test_path_info, dict_to_markdown, loading_spinner, print_generation_start, print_generation_complete, print_loading_message, get_provider_and_model_from_env, robust_json_parse, safe_json_loads, get_message_content_or_refusal
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
import os
from prompts.gen_plan import get_generate_plan_prompt
from prompts.eval_trace import get_eval_trace_prompt
import json
import time
import signal
import threading
from typing import List, Optional, Dict, Tuple
from tqdm import tqdm
import datetime
from pathlib import Path, PosixPath
import glob
from test_generation.run_aggregations import RUN_AGGREGATION_EVALS
from concurrent.futures import ProcessPoolExecutor, as_completed

# Import modular test generation components (release: trace importer + evaluation only)
from test_generation import (
    TechniqueManager,
    ForbiddenEdgesTechnique,
    TransitionSpecTechnique,
    OutputSpecificationTechnique,
    PlanAugmentationTechnique,
    InitFiniAugmentationTechnique,
    TransitionSpecEvalTechnique,
    ForbiddenEdgesEvalTechnique,
    ArgGroundednessEvalTechnique,
    ArgSpecEvalTechnique,
    OutputSpecEvalTechnique,
    PlanEvalTechnique,
    FiniStateEvalTechnique,
    AggregationEvalTechnique,
    SharedState,
)
from test_generation.technique_manager import TECHNIQUE_REGISTRY

def get_available_test_techniques():
    """Get list of available test gen technique names."""
    import os
    
    # Check if filtering is requested
    filter_env = os.getenv('TEST_TECHNIQUES_FILTER', '')
    
    # Get all test techniques
    test_techniques = []
    for technique_name, technique_class in TECHNIQUE_REGISTRY.items():
        # Create a temporary instance to check if it's a test technique
        technique_instance = technique_class()
        if not technique_instance.is_evaluation_technique() and not technique_instance.is_analysis_technique() and not technique_instance.is_augmentation_technique():
            test_techniques.append(technique_name)
    
    # Apply filter if specified
    if filter_env.strip():
        requested_techniques = [t.strip() for t in filter_env.split(',') if t.strip()]
        filtered_techniques = []
        
        for requested in requested_techniques:
            if requested in test_techniques:
                filtered_techniques.append(requested)
            else:
                # Check if it exists but is wrong category
                if requested in TECHNIQUE_REGISTRY:
                    technique_instance = TECHNIQUE_REGISTRY[requested]()
                    category = "evaluation" if technique_instance.is_evaluation_technique() else \
                             "analysis" if technique_instance.is_analysis_technique() else \
                             "augmentation" if technique_instance.is_augmentation_technique() else "test"
                    print(f"Warning: Technique '{requested}' is a {category} technique, not a test technique. Skipping.")
                else:
                    print(f"Warning: Unknown technique '{requested}'. Skipping.")

        return filtered_techniques
    
    return test_techniques

def get_available_eval_techniques():
    """Get list of available evaluation technique names."""
    import os
    
    # Check if filtering is requested
    filter_env = os.getenv('EVAL_TECHNIQUES_FILTER', '')
    
    # Get all evaluation techniques
    eval_techniques = []
    for technique_name, technique_class in TECHNIQUE_REGISTRY.items():
        # Create a temporary instance to check if it's an evaluation technique
        technique_instance = technique_class()
        if technique_instance.is_evaluation_technique():
            eval_techniques.append(technique_name)
    
    # Apply filter if specified
    if filter_env.strip():
        requested_techniques = [t.strip() for t in filter_env.split(',') if t.strip()]
        filtered_techniques = []
        
        for requested in requested_techniques:
            if requested in eval_techniques:
                filtered_techniques.append(requested)
            else:
                # Check if it exists but is wrong category
                if requested in TECHNIQUE_REGISTRY:
                    technique_instance = TECHNIQUE_REGISTRY[requested]()
                    category = "test" if not technique_instance.is_evaluation_technique() and not technique_instance.is_analysis_technique() and not technique_instance.is_augmentation_technique() else \
                             "analysis" if technique_instance.is_analysis_technique() else \
                             "augmentation" if technique_instance.is_augmentation_technique() else "evaluation"
                    print(f"Warning: Technique '{requested}' is a {category} technique, not an evaluation technique. Skipping.")
                else:
                    print(f"Warning: Unknown technique '{requested}'. Skipping.")
        
        return filtered_techniques
    
    return eval_techniques

def get_available_analysis_techniques():
    """Get list of available analysis technique names."""
    import os
    
    # Check if filtering is requested
    filter_env = os.getenv('ANALYSIS_TECHNIQUES_FILTER', '')
    
    # Get all analysis techniques
    analysis_techniques = []
    for technique_name, technique_class in TECHNIQUE_REGISTRY.items():
        # Create a temporary instance to check if it's an analysis technique
        technique_instance = technique_class()
        if technique_instance.is_analysis_technique():
            analysis_techniques.append(technique_name)
    
    # Apply filter if specified
    if filter_env.strip():
        requested_techniques = [t.strip() for t in filter_env.split(',') if t.strip()]
        filtered_techniques = []
        
        for requested in requested_techniques:
            if requested in analysis_techniques:
                filtered_techniques.append(requested)
            else:
                # Silently skip if not an analysis technique (as requested by user)
                # This allows the shared filter to work for both analysis and augmentation
                pass
        
        return filtered_techniques
    
    return analysis_techniques

def get_available_augmentation_techniques():
    """Get list of available augmentation technique names."""
    import os
    
    # Check if filtering is requested (shared with analysis techniques)
    filter_env = os.getenv('ANALYSIS_TECHNIQUES_FILTER', '')
    
    # Get all augmentation techniques
    augmentation_techniques = []
    for technique_name, technique_class in TECHNIQUE_REGISTRY.items():
        # Create a temporary instance to check if it's an augmentation technique
        technique_instance = technique_class()
        if technique_instance.is_augmentation_technique():
            augmentation_techniques.append(technique_name)
    
    # Apply filter if specified
    if filter_env.strip():
        requested_techniques = [t.strip() for t in filter_env.split(',') if t.strip()]
        filtered_techniques = []
        
        for requested in requested_techniques:
            if requested in augmentation_techniques:
                filtered_techniques.append(requested)
            else:
                # Silently skip if not an augmentation technique (as requested by user)
                # This allows the shared filter to work for both analysis and augmentation
                pass
        
        return filtered_techniques
    
    return augmentation_techniques

def get_technique_env_variables():
    """Get all environment variables from all registered techniques."""
    env_vars = {}
    for technique_class in TECHNIQUE_REGISTRY.values():
        env_vars.update(technique_class.get_env_variables())
    return env_vars

def validate_technique_name(technique_name: str) -> bool:
    """Validate that a technique name exists in the registry."""
    return technique_name in TECHNIQUE_REGISTRY

def create_technique_instance(technique_name: str, shared_state: SharedState = None):
    """Create an instance of the specified technique with optional shared state validation."""
    if not validate_technique_name(technique_name):
        raise ValueError(f"Unknown technique: {technique_name}. Available: {list(TECHNIQUE_REGISTRY.keys())}")
    
    technique_class = TECHNIQUE_REGISTRY[technique_name]
    return technique_class(shared_state)

def _strip_message_metadata_standalone(messages):
    """Standalone version of message metadata stripping for parallel processing."""
    if not isinstance(messages, list):
        return messages
    cleaned = []
    for m in messages:
        if isinstance(m, dict):
            mc = dict(m)
            mc.pop('metadata', None)
            cleaned.append(mc)
        else:
            cleaned.append(m)
    return cleaned

def _evaluate_trace_worker(trace_data: Dict, eval_technique_names: List[str], artifact_dir_eval: str, trace_index: int) -> Tuple[bool, Dict, str]:
    """
    Worker function to evaluate a single trace in parallel.
    
    Args:
        trace_data: The trace data dictionary
        eval_technique_names: List of evaluation technique names to run
        artifact_dir_eval: Directory to save evaluation results
        trace_index: Index of the trace for logging
        
    Returns:
        Tuple of (success: bool, eval_state: dict, error_message: str)
    """
    try:
        # Create shared state from trace data
        shared_state = SharedState()
        
        # Strip metadata from messages before evaluation
        td = dict(trace_data)
        if isinstance(td.get('messages'), list):
            td['messages'] = _strip_message_metadata_standalone(td['messages'])
        shared_state.from_dict(td)
        
        # Run each evaluation technique
        for technique_name in eval_technique_names:
            try:
                technique = create_technique_instance(technique_name, shared_state)
                technique.evaluate()
            except ValueError as e:
                if "missing required dependencies" in str(e):
                    # Skip this technique if dependencies are missing
                    pass
                else:
                    # Log other errors but continue
                    pass
            except Exception as e:
                # Log error but continue with other techniques
                pass
        
        # Add timestamp
        shared_state.set('timestamp', time.time())
        
        # Save evaluation results
        eval_data = shared_state.to_dict()
        artifact_path = Path(artifact_dir_eval)
        artifact_path.mkdir(parents=True, exist_ok=True)
        
        eval_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        individual_file = artifact_path / f"test_eval_{eval_id}.json"
        
        with open(individual_file, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False, default=str)
        
        return (True, eval_data, "")
        
    except Exception as e:
        eval_id = trace_data.get('trace_id', f"error_{trace_index}")
        error_msg = f"Error evaluating trace {eval_id}: {e}"
        return (False, {}, error_msg)

def _run_test_worker(
    test_data: Dict,
    system_prompt: str,
    openai_tools: List[Dict],
    call_mcp_tool: Optional[callable],
    artifact_dir_test: str,
    num_runs: int,
    mode: str,
    user_input_mode: str,
    enable_failure_tool: bool,
    max_session_length: int,
    json_schema: Optional[dict],
    sample_name: Optional[str]
) -> Tuple[bool, List[str], str]:
    """
    Worker function to run a single test (with all its runs) in parallel.
    
    Args:
        test_data: The test data dictionary
        system_prompt: System prompt for the agent
        openai_tools: List of available tools
        call_mcp_tool: Function to call MCP tools (or None)
        artifact_dir_test: Directory to save test results
        num_runs: Number of times to run this test
        mode: Testing mode
        user_input_mode: How to handle user clarifications
        enable_failure_tool: Whether to enable failure tool
        max_session_length: Max messages per session
        json_schema: Optional JSON schema for responses
        sample_name: Name of the sample
        
    Returns:
        Tuple of (success: bool, trace_ids: List[str], error_message: str)
    """
    try:
        # Create a TestGenerator instance for this worker
        # Note: We don't use codex/claude in parallel mode since they have shared state
        # chat_complete_tool is read from CHAT_COMPLETE_TOOL environment variable
        generator = TestGenerator(
            system_prompt=system_prompt,
            openai_tools=openai_tools,
            call_mcp_tool=call_mcp_tool,
            sample_name=sample_name,
            artifact_dir_test=artifact_dir_test,
            artifact_dir_eval=artifact_dir_test,
            mode=mode,
            user_input_mode=user_input_mode,
            enable_failure_tool=enable_failure_tool,
            use_codex=False,  # Disable codex in parallel mode
            use_claude_code=False,  # Disable claude in parallel mode
            json_schema=json_schema
        )
        
        # Set max session length
        generator.max_session_length = max_session_length
        
        # Run the test
        generator.run_single_test(test_data, num_runs)
        
        return (True, [], "")
        
    except Exception as e:
        test_id = test_data.get('first_input', 'unknown')[:50]
        error_msg = f"Error running test '{test_id}': {e}"
        import traceback
        error_msg += f"\n{traceback.format_exc()}"
        return (False, [], error_msg)

class TestGenerator:
    def __init__(self, system_prompt, openai_tools, call_mcp_tool, sample_name: Optional[str] = None, artifact_dir_test: Optional[str] = None, artifact_dir_eval: Optional[str] = None, evaluate_immediately=False, mode: str = "controlled", user_input_mode: str = "simulator", enable_failure_tool: bool = False, use_codex: bool = False, use_claude_code: bool = False, json_schema: Optional[dict] = None):
        self.tests = {}
        self.system_prompt = system_prompt
        self.openai_tools = openai_tools or []
        self.call_mcp_tool = call_mcp_tool
        self.can_call_tool = self.call_mcp_tool is not None
        self.sample_name = sample_name
        self.artifact_dir_test = artifact_dir_test
        self.artifact_dir_eval = artifact_dir_eval
        self.evaluate_immediately = evaluate_immediately
        self.mode = mode
        self.user_input_mode = user_input_mode  # "simulator", "human", or "disable"
        self.use_codex = use_codex  # Whether to use Codex as intermediary
        self.use_state_machine = False  # Whether to use state machine for test generation
        self.use_claude_code = use_claude_code
        self.enable_failure_tool = enable_failure_tool
        # Read chat_complete_tool from environment variable: "enable", "disable", or "heuristic"
        self.chat_complete_tool = os.getenv('CHAT_COMPLETE_TOOL', 'enable')
        # Optional JSON schema response format for single-shot JSON generation
        self.json_schema = json_schema

        # Initialize real Codex CLI client if enabled
        self.codex_client = None
        self.codex_context_id = None
        print(f"🔥 CODEX INIT DEBUG: use_codex flag is: {self.use_codex}")
        if self.use_codex:
            try:
                print(f"🔥 CODEX DEBUG: Attempting to initialize Codex CLI client")
                from codex_cli_client import CodexClient
                provider, model, temperature = get_provider_and_model_from_env("test_runner")
                print(f"🔥 CODEX DEBUG: Got test runner config: {provider}:{model}:{temperature}")
                print(f"🔥 CODEX DEBUG: Creating CodexClient with working_dir={self.artifact_dir_test}")
                self.codex_client = CodexClient(
                    provider=provider,
                    model=model,
                    temperature=temperature,
                    working_dir=self.artifact_dir_test
                )
                print(f"🔥 CODEX DEBUG: CodexClient created successfully")
                print(f"🔥 CODEX DEBUG: Registering {len(self.openai_tools) if self.openai_tools else 0} tools")
                # Provide composition hints for Codex wiring via env (samples + optional filter)
                # Prefer explicit env set by CLI/API: CODEX_MCP_SAMPLE (comma-separated) and CODEX_MCP_TOOL_FILTER
                mcp_samples_env = os.getenv('CODEX_MCP_SAMPLE', '').strip()
                mcp_list = [s for s in [x.strip() for x in mcp_samples_env.replace(';', ',').split(',')] if s] if mcp_samples_env else ([self.sample_name] if self.sample_name else None)
                # Discover tool filter from env (Codex or Claude setup flows)
                mcp_filter = None
                tf_env = (os.getenv('CODEX_MCP_TOOL_FILTER', '') or os.getenv('CLAUDE_MCP_TOOL_FILTER_INPUT', '')).strip()
                if tf_env:
                    mcp_filter = [t for t in [s.strip() for s in tf_env.replace(';', ',').split(',')] if t]
                self.codex_context_id = self.codex_client.register_tools(
                    self.openai_tools if self.openai_tools else [],
                    self.system_prompt,
                    self.sample_name,
                    agent=self.sample_name,
                    mcp=mcp_list,
                    tool_filter=mcp_filter
                )
                print(f"🔥 CODEX DEBUG: Tools registered with context_id: {self.codex_context_id}")
                print_success(f"Codex CLI integration enabled with {provider}:{model} (context: {self.codex_context_id})")
            except Exception as e:
                print_error(f"🔥 CODEX DEBUG: Failed to initialize Codex CLI client: {e}")
                import traceback
                print_error(f"🔥 CODEX DEBUG: Full traceback: {traceback.format_exc()}")
                self.use_codex = False

        # Initialize Claude Code client if enabled
        self.claude_client = None
        self.claude_context_id = None
        if self.use_claude_code:
            try:
                print(f"🔥 CLAUDE DEBUG: Attempting to initialize Claude Code client")
                prov, mdl, temp = get_provider_and_model_from_env("test_runner")
                chosen_model = None
                chosen_temp = 1.0
                if isinstance(prov, list):
                    for p, m, t in zip(prov, mdl, temp):
                        if str(p).lower() in ("anthropic", "claude", "claude-code"):
                            chosen_model = m
                            chosen_temp = t
                            break
                else:
                    if str(prov).lower() in ("anthropic", "claude", "claude-code"):
                        chosen_model = mdl
                        chosen_temp = temp
                if not chosen_model:
                    chosen_model = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
                    try:
                        chosen_temp = float(os.getenv("CLAUDE_TEMPERATURE", "1.0"))
                    except Exception:
                        chosen_temp = 1.0

                from claude_code_client import ClaudeCodeClient
                self.claude_client = ClaudeCodeClient(model=chosen_model, temperature=chosen_temp)
                self.claude_context_id = self.claude_client.register_tools(self.openai_tools or [], self.system_prompt, self.sample_name)
                print_success(f"Claude Code integration enabled with model {chosen_model} (context: {self.claude_context_id})")
            except Exception as e:
                print_error(f"🔥 CLAUDE DEBUG: Failed to initialize Claude Code client: {e}")
                import traceback
                print_error(f"🔥 CLAUDE DEBUG: Full traceback: {traceback.format_exc()}")
                self.use_claude_code = False

        self.max_num_runs = int(os.getenv("MAX_NUM_RUNS", "1"))
        self.max_session_length = int(os.getenv("MAX_SESSION_LENGTH", "0"))
        self.test_traces = []
        self.sim = None
        self.tests = {}
        self.user = None

    def check_session_length_limit(self, messages):
        """Check if session length limit is reached"""
        if self.max_session_length > 0 and len(messages) >= self.max_session_length:
            print_warning(f"Maximum session length ({self.max_session_length}) reached. Stopping test run and saving without evaluation.")
            return True
        return False

    def get_test_input(self, messages=None):
        """Get test input for dynamic tests"""
        assert self.user is not None, "User simulator not initialized"
        
        # For dynamic tests, check if we have a pre-generated first_input
        if (hasattr(self.user, 'first_input') and 
            self.user.first_input and len(messages) == 1):  # Only use first_input for the very first message
            return self.user.first_input
        
        assert messages is not None, "Messages not provided"
        return self.user.get_user_input(messages)

    def generate_tests_modular(self, technique_names=None):
        """
        Generate tests using the modular technique system with pure registry-based approach.
        Each technique defines its name and has a uniform generate_tests interface that takes shared_state.
        No hardcoded conditions or technique-specific logic.
        
        Args:
            technique_names: List of technique names to use. If None, uses all available techniques.
        """
        raise NotImplementedError(
            "Test generation is not included in this release. Use import_traces.py to import traces and evaluate only."
        )
        print_generation_start("Modular Test Generation")
        
        # Import SharedState for technique coordination
        from test_generation import SharedState

        # Create and populate shared state for this technique
        shared_state = SharedState()
        shared_state.set("system_prompt", self.system_prompt)
        shared_state.set("tools", self.openai_tools or [])
        shared_state.set("artifact_dir", self.artifact_dir_test)

        # Analysis phase (optional precomputation)
        analysis_techniques = get_available_analysis_techniques()
        print_subheader(f"Available analysis techniques: {analysis_techniques}")
        for technique_name in analysis_techniques:
            print_loading_message(f"Generating intermediate data using {technique_name} technique")
            technique = create_technique_instance(technique_name, shared_state)
            _ = technique.generate_intermediate_data()

        # Determine which test techniques to run
        if technique_names is None:
            technique_names = get_available_test_techniques()
        print(f"Using techniques: {technique_names}")
        
        # Generate test cases using each technique
        all_tests = []

        for technique_name in technique_names:
            print_loading_message(f"Generating tests using {technique_name} technique")
            
            try:
                # Create technique instance with shared state and dependency validation
                technique = create_technique_instance(technique_name, shared_state)
                
                # Verify the technique name matches what it declares (runtime validation)
                if technique.TECHNIQUE_NAME != technique_name:
                    raise ValueError(f"Technique name mismatch: registry has '{technique_name}' but technique declares '{technique.TECHNIQUE_NAME}'")
                
                # Use simplified interface - technique handles everything internally
                test_cases = technique.generate_tests()
                
                all_tests.extend(test_cases)
                test_count = len(test_cases)
                print_success(f"Generated {test_count} tests using {technique_name} technique")

            except ValueError as e:
                if "missing required dependencies" in str(e):
                    print_warning(f"Skipping {technique_name} technique: {e}")
                else:
                    print_error(f"Configuration error with {technique_name} technique: {e}")
                continue
            except Exception as e:
                print_error(f"Error generating test with {technique_name} technique: {e}")
                continue

        print_subheader("Starting test augmentation...")

        # Use dynamic augmentation technique discovery
        augmentation_techniques = get_available_augmentation_techniques()
        print_subheader(f"Available augmentation techniques: {augmentation_techniques}")
        
        tests_to_be_augmented = all_tests
        for technique_name in augmentation_techniques:
            print_loading_message(f"Augmenting tests with technique: {technique_name}")
            
            try:
                # Create technique instance with shared state and dependency validation
                technique = create_technique_instance(technique_name, shared_state)
                augmented_tests = []
                for test in tests_to_be_augmented:
                    augmented_test = technique.augment_test(test)
                    augmented_tests.append(augmented_test)
                tests_to_be_augmented = augmented_tests

            except ValueError as e:
                if "missing required dependencies" in str(e):
                    print_warning(f"Skipping {technique_name} augmentation: {e}")
                else:
                    print_error(f"Configuration error with {technique_name} augmentation: {e}")
                continue
            except Exception as e:
                print_error(f"Error augmenting tests with {technique_name} technique: {e}")
                continue

        print_generation_complete("Modular Test Generation")

        # Store tests using registry-based technique type detection
        if self.tests is None:
            self.tests = {}

        self.tests = tests_to_be_augmented
        self.dump_tests_to_json()
        print(f"Generated {len(tests_to_be_augmented)} total test cases")

        return tests_to_be_augmented

    def dump_tests_to_json(self):
        """Dump generated tests to tests.json file"""
        if not self.tests:
            print("No tests to dump")
            return

        try:
            tests_data = self.tests
            
            # Write to tests.json file
            if self.artifact_dir_test:
                from pathlib import Path
                artifact_path = Path(self.artifact_dir_test)
                artifact_path.mkdir(parents=True, exist_ok=True)
                file_path = artifact_path / f"tests.json"
            else:
                file_path = f"tests.json"

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(tests_data, f, indent=2, ensure_ascii=False)
            print(f"Tests dumped to {file_path} successfully")
            
        except Exception as e:
            print(f"Error dumping tests to JSON: {e}")

    def import_tests(self, file_path="tests.json"):
        """Import tests"""
        try:
            # Determine file paths
            if isinstance(file_path, (str, Path)) and Path(file_path).is_absolute():
                # If file_path is absolute, use its parent directory for tests
                tests_file = Path(file_path)
            elif self.artifact_dir_test:
                artifact_path = Path(self.artifact_dir_test)
                tests_file = artifact_path / file_path
            else:
                tests_file = file_path

            tests_data = []
            # Load tests from tests.json
            with open(tests_file, "r", encoding="utf-8") as f:
                tests_data = json.load(f)

            self.tests = tests_data
            print(f"Tests imported from {tests_file} successfully ({len(tests_data)} tests)")
            return True
            
        except FileNotFoundError as e:
            print(f"Error: Test file '{tests_file}' not found: {e}")
            return False
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON format in '{tests_file}': {e}")
            return False
        except Exception as e:
            print(f"Error importing dynamic tests from {tests_file}: {e}")
            return False

    def _remove_completion_marker(self, messages):
        """Remove messages containing mark_chat_complete/mark_chat_failed tool calls for evaluation.
        This ensures the evaluator only sees the actual conversation, not the completion signal.
        """
        if not messages:
            return messages
        messages_copy = list(messages)
        indices_to_remove = []
        completion_tool_call_ids = set()
        for i, message in enumerate(messages_copy):
            # Assistant messages with tool calls (OpenAI object style)
            if hasattr(message, 'tool_calls') and message.tool_calls:
                for tool_call in message.tool_calls:
                    if hasattr(tool_call, 'function') and tool_call.function:
                        if getattr(tool_call.function, 'name', None) in ('mark_chat_complete', 'mark_chat_failed'):
                            indices_to_remove.append(i)
                            completion_tool_call_ids.add(getattr(tool_call, 'id', None))
                            break
                    elif isinstance(tool_call, dict) and 'function' in tool_call:
                        if tool_call['function'].get('name') in ('mark_chat_complete', 'mark_chat_failed'):
                            indices_to_remove.append(i)
                            completion_tool_call_ids.add(tool_call.get('id'))
                            break
            # Assistant messages with tool calls (dict style)
            elif isinstance(message, dict) and message.get('tool_calls'):
                for tool_call in message['tool_calls']:
                    if isinstance(tool_call, dict) and 'function' in tool_call:
                        if tool_call['function'].get('name') in ('mark_chat_complete', 'mark_chat_failed'):
                            indices_to_remove.append(i)
                            completion_tool_call_ids.add(tool_call.get('id'))
                            break
            # Tool response messages
            elif isinstance(message, dict) and message.get('role') == 'tool':
                tool_call_id = message.get('tool_call_id')
                if tool_call_id in completion_tool_call_ids:
                    indices_to_remove.append(i)
        for index in sorted(indices_to_remove, reverse=True):
            messages_copy.pop(index)
        return messages_copy

    def _strip_message_metadata(self, messages):
        """Remove non-conversation metadata from messages list (e.g., Codex exec metadata).
        Only used prior to evaluation so we keep full details in saved traces for debugging.
        """
        if not isinstance(messages, list):
            return messages
        cleaned = []
        for m in messages:
            if isinstance(m, dict):
                mc = dict(m)
                mc.pop('metadata', None)
                cleaned.append(mc)
            else:
                cleaned.append(m)
        return cleaned

    def _clean_evaluation_data(self, evaluation_data):
        """Remove unwanted fields from evaluation data"""
        if not isinstance(evaluation_data, dict):
            return evaluation_data
        
        # Create a copy to avoid modifying the original
        cleaned_data = evaluation_data.copy()
        
        # Remove the problematic fields
        fields_to_remove = [
            "evaluation_summary", 
            "strengths", 
            "areas_for_improvement",
            "weaknesses",  # Also remove weaknesses as they're similar to areas_for_improvement
            "summary"      # Remove generic summary fields
        ]
        
        for field in fields_to_remove:
            cleaned_data.pop(field, None)
        
        return cleaned_data

    def _serialize_openai_message(self, msg):
        """Properly serialize OpenAI message objects to JSON-compatible format"""
        if hasattr(msg, '__dict__'):
            # This is an OpenAI message object, serialize it properly
            serialized = {
                "role": getattr(msg, 'role', None),
                "content": getattr(msg, 'content', None),
                "refusal": getattr(msg, 'refusal', None),
                "annotations": getattr(msg, 'annotations', []),
                "audio": getattr(msg, 'audio', None),
                "function_call": getattr(msg, 'function_call', None),
                "tool_calls": None
            }
            
            # Handle tool_calls properly - convert OpenAI objects to structured JSON
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                serialized["tool_calls"] = []
                for tool_call in msg.tool_calls:
                    if hasattr(tool_call, '__dict__'):
                        # This is an OpenAI ToolCall object
                        tool_call_dict = {
                            "id": getattr(tool_call, 'id', None),
                            "type": getattr(tool_call, 'type', None)
                        }
                        
                        # Handle function object
                        if hasattr(tool_call, 'function') and tool_call.function:
                            func_obj = tool_call.function
                            tool_call_dict["function"] = {
                                "name": getattr(func_obj, 'name', None),
                                "arguments": getattr(func_obj, 'arguments', None)
                            }
                        
                        serialized["tool_calls"].append(tool_call_dict)
                    else:
                        # Already a dict or other serializable format
                        serialized["tool_calls"].append(tool_call)
            
            return serialized
        else:
            # Already a dict or other serializable format
            return msg

    def save_test_trace(self, _test, messages, provider, model, temperature, test_metadata=None):
        """Save test trace data for deferred evaluation"""
        # Generate timestamp-based trace ID
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
        trace_id = timestamp
        
        # Scan for meta tools before removing them for evaluation visibility
        def _scan_meta_tool_usage(msgs):
            """Detect usage of meta tools across both OpenAI message objects and dict messages."""
            used_failure = False
            used_complete = False
            first_assistant_checked = False
            first_action_failure = False

            def _names_from_tool_calls(tcs):
                names = []
                for tc in tcs or []:
                    # OpenAI object with .function{name,arguments}
                    if hasattr(tc, 'function') and getattr(tc, 'function') is not None:
                        fn = getattr(tc.function, 'name', None)
                        if fn:
                            names.append(fn)
                    elif isinstance(tc, dict):
                        fn = (tc.get('function') or {}).get('name')
                        if fn:
                            names.append(fn)
                return names

            for m in msgs or []:
                # Assistant message as dict
                if isinstance(m, dict) and m.get("role") == "assistant":
                    names = _names_from_tool_calls(m.get("tool_calls"))
                    if not first_assistant_checked:
                        first_action_failure = ("mark_chat_failed" in names)
                        first_assistant_checked = True
                    if "mark_chat_failed" in names:
                        used_failure = True
                    if "mark_chat_complete" in names:
                        used_complete = True
                    continue

                # Assistant message as OpenAI object
                if hasattr(m, 'role') and getattr(m, 'role', None) == 'assistant':
                    names = _names_from_tool_calls(getattr(m, 'tool_calls', None))
                    if not first_assistant_checked:
                        first_action_failure = ("mark_chat_failed" in names)
                        first_assistant_checked = True
                    if "mark_chat_failed" in names:
                        used_failure = True
                    if "mark_chat_complete" in names:
                        used_complete = True
                    continue

            return used_failure, used_complete, first_action_failure

        used_failure_tool, used_completion_tool, first_action_failure = _scan_meta_tool_usage(messages)

        # Remove meta tool messages before evaluation to keep focus on conversation content
        messages_for_evaluation = self._remove_completion_marker(messages)
        # Note: We keep metadata in saved trace for debugging but will strip before evaluation
        
        trace_data = _test.copy()
        trace_data['trace_id'] = trace_id
        trace_data['timestamp'] = time.time()
        trace_data['provider'] = provider
        trace_data['model'] = model
        trace_data['temperature'] = temperature
        trace_data['metadata'] = test_metadata or {}
        # Persist meta tool usage flags for evaluators/aggregators
        trace_data['used_failure_tool'] = used_failure_tool
        trace_data['used_completion_tool'] = used_completion_tool
        trace_data['first_action_failure'] = first_action_failure
        trace_data['messages'] = [self._serialize_openai_message(msg) for msg in messages_for_evaluation]
        if self.sim:
            trace_data['simulator_state'] = self.sim.get_state()

        self.test_traces.append(trace_data)
        
        # Save individual test run file
        self._save_individual_test_run_file(trace_data)
        
        return trace_id

    def _save_individual_test_run_file(self, trace_data):
        """Save individual test run file"""
        # Determine artifact directory
        if self.artifact_dir_test:
            artifact_path = Path(self.artifact_dir_test)
        else:
            artifact_path = Path("artifacts")
        artifact_path.mkdir(parents=True, exist_ok=True)
        
        # Create individual test run file
        trace_id = trace_data.get("trace_id", "unknown")
        # Ensure trace_id is a string for filename
        if not isinstance(trace_id, str):
            trace_id = str(trace_id)
        individual_file = artifact_path / f"test_run_{trace_id}.json"
        
        try:
            with open(individual_file, "w", encoding="utf-8") as f:
                json.dump(trace_data, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            print_warning(f"Could not create individual test run file for trace {trace_id}: {e}")

    def evaluate_all_traces(self):
        """Evaluate all stored test traces using modular evaluation techniques"""
        # Load existing test traces from artifact directory if test_traces is empty
        if not self.test_traces:
            self._load_existing_test_traces()
        
        if not self.test_traces:
            print("No test traces to evaluate")
            return []
        
        print_header(f"Evaluating {len(self.test_traces)} test traces")
        eval_technique_names = get_available_eval_techniques()
        print(f"Available evaluation techniques: {eval_technique_names}")

        # Check if parallel evaluation is enabled
        num_parallel_evals = int(os.getenv("NUM_PARALLEL_EVALS", "1"))
        
        if num_parallel_evals > 1:
            print(f"Using parallel evaluation with {num_parallel_evals} workers")
            run_eval_states = self._evaluate_traces_parallel(eval_technique_names, num_parallel_evals)
        else:
            print("Using sequential evaluation")
            run_eval_states = self._evaluate_traces_sequential(eval_technique_names)

        # Run-level aggregations across all evaluated traces
        try:
            if run_eval_states:
                run_summary = {"total_traces": len(run_eval_states)}
                for name, agg in RUN_AGGREGATION_EVALS.items():
                    try:
                        run_summary[name] = agg.run(run_eval_states)
                    except Exception as e:
                        run_summary[name] = {"error": str(e)}
                # Save run summary next to eval artifacts
                self._save_run_eval_summary(run_summary)
        except Exception as e:
            print_warning(f"Run-level aggregation failed: {e}")

        print_success(f"All traces evaluated and saved successfully in {self.artifact_dir_eval}")
        print_success(f"Evaluation complete. {len(self.test_traces)} traces evaluated.")

    def _evaluate_traces_sequential(self, eval_technique_names: List[str]) -> List[Dict]:
        """Evaluate traces sequentially (original behavior)."""
        run_eval_states = []
        
        for i, trace_data in enumerate(tqdm(self.test_traces, desc="Evaluating traces")):
            try:
                # Create shared state from trace data
                shared_state = SharedState()
                # Strip metadata from messages before evaluation
                td = dict(trace_data)
                if isinstance(td.get('messages'), list):
                    td['messages'] = self._strip_message_metadata(td['messages'])
                shared_state.from_dict(td)
                
                # Run each evaluation technique
                for technique_name in eval_technique_names:
                    try:
                        technique = create_technique_instance(technique_name, shared_state)
                        print(f"Running {technique_name} evaluation for trace {i+1}")
                        technique.evaluate()
                    except ValueError as e:
                        if "missing required dependencies" in str(e):
                            print(f"Skipping {technique_name} evaluation for trace {i+1} - missing required artifacts: {e}")
                        else:
                            print(f"Error with {technique_name} evaluation for trace {i+1}: {e}")
                        continue
                
                # Add timestamp and save results
                shared_state.set('timestamp', time.time())
                self._save_individual_test_eval_file(shared_state.to_dict())

                # Keep a copy for run-level aggregation
                run_eval_states.append(shared_state.to_dict())

            except Exception as e:
                eval_id = trace_data.get('trace_id', f"error_{i}")
                print_error(f"Error evaluating trace {eval_id}: {e}")
        
        return run_eval_states

    def _evaluate_traces_parallel(self, eval_technique_names: List[str], num_workers: int) -> List[Dict]:
        """Evaluate traces in parallel using ProcessPoolExecutor."""
        run_eval_states = []
        
        # Use ProcessPoolExecutor for parallel evaluation
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all trace evaluation tasks
            future_to_trace = {
                executor.submit(
                    _evaluate_trace_worker,
                    trace_data,
                    eval_technique_names,
                    self.artifact_dir_eval,
                    i
                ): (i, trace_data)
                for i, trace_data in enumerate(self.test_traces)
            }
            
            # Process results as they complete with progress bar
            for future in tqdm(as_completed(future_to_trace), total=len(self.test_traces), desc="Evaluating traces (parallel)"):
                trace_index, trace_data = future_to_trace[future]
                try:
                    success, eval_data, error_msg = future.result()
                    if success:
                        run_eval_states.append(eval_data)
                    else:
                        if error_msg:
                            print_error(error_msg)
                except Exception as e:
                    eval_id = trace_data.get('trace_id', f"error_{trace_index}")
                    print_error(f"Error in parallel evaluation of trace {eval_id}: {e}")
        
        return run_eval_states

    def _evaluate_single_trace(self, test_run_data):
        """Evaluate a single trace without printing or saving artifacts"""
        # Get timeout from environment variable, default to 15 seconds
        timeout = int(os.getenv("EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Evaluation timed out")
        
        # Set up the timeout only if running in main thread (signals are main-thread only)
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            provider, model, temprature = get_provider_and_model_from_env("trace_checker")
            trace_checker = get_client(provider)
            user_intent = test_run_data.get("user_intent", "")
            plan = test_run_data.get("plan", "")
            expected_final_state = test_run_data.get("expected_final_state", None)
            messages = test_run_data.get("messages", [])
            # Remove Codex metadata and similar fields before giving to evaluator
            messages = self._strip_message_metadata(messages)
            test_metadata = test_run_data.get("metadata", {})
            
            # Use standard evaluation prompt
            response = trace_checker.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": get_eval_trace_prompt(user_intent, plan, expected_final_state)},
                    {"role": "user", "content": f"Chat history: {str(messages)}"}
                ]
            )
        
            _result = get_message_content_or_refusal(response.choices[0].message)
            
            # Try to parse the result as JSON
            try:
                trace_data = robust_json_parse(_result)
                # Clean the evaluation data before returning
                cleaned_trace_data = self._clean_evaluation_data(trace_data)
                
                # Add state machine validation results to the cleaned data
                return cleaned_trace_data
            except (json.JSONDecodeError, TypeError):
                evaluation_result = {"evaluation_text": _result}
                
                # Clean the evaluation result before returning
                return self._clean_evaluation_data(evaluation_result)
                
        except TimeoutError:
            print_warning(f"Evaluation timed out after {timeout} seconds")
            return None
        except Exception as e:
            print_warning(f"Error during evaluation: {e}")
            return None
        finally:
            # Clean up the alarm and restore the old signal handler (main thread only)
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)

    def _load_existing_test_traces(self):
        """Load existing test traces from test_run_*.json files in the artifact directory"""
        if not self.artifact_dir_test:
            print_warning("No artifact directory specified for loading test traces")
            return
        
        artifact_path = Path(self.artifact_dir_test)
        if not artifact_path.exists():
            print_warning(f"Artifact directory {artifact_path} does not exist")
            return
        
        # Find all test_run_*.json files
        test_run_pattern = artifact_path / "test_run_*.json"
        test_run_files = glob.glob(str(test_run_pattern))
        
        if not test_run_files:
            print_warning(f"No existing test trace files found in {artifact_path}")
            return
        
        print_success(f"Loading {len(test_run_files)} existing test trace files from {artifact_path}")
        
        for test_run_file in test_run_files:
            try:
                with open(test_run_file, "r", encoding="utf-8") as f:
                    trace_data = json.load(f)
                    self.test_traces.append(trace_data)
                    print(f"Loaded test trace: {Path(test_run_file).name}")
            except Exception as e:
                print_warning(f"Could not load test trace file {test_run_file}: {e}")
        
        print_success(f"Successfully loaded {len(self.test_traces)} test traces for evaluation")

    def _save_individual_test_eval_file(self, eval_data):
        """Save individual test evaluation file"""
        # Determine artifact directory
        if self.artifact_dir_eval:
            artifact_path = Path(self.artifact_dir_eval)
        else:
            artifact_path = Path("artifacts")
        artifact_path.mkdir(parents=True, exist_ok=True)

        # Create individual test evaluation file
        eval_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
        # Ensure eval_id is a string for filename
        if not isinstance(eval_id, str):
            eval_id = str(eval_id)
        individual_file = artifact_path / f"test_eval_{eval_id}.json"

        try:
            with open(individual_file, "w", encoding="utf-8") as f:
                json.dump(eval_data, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            print_warning(f"Could not create individual test evaluation file for eval {eval_id}: {e}")

    def _save_run_eval_summary(self, summary: dict):
        """Save a single run-level aggregation summary JSON file."""
        # Determine artifact directory
        if self.artifact_dir_eval:
            artifact_path = Path(self.artifact_dir_eval)
        else:
            artifact_path = Path("artifacts")
        artifact_path.mkdir(parents=True, exist_ok=True)

        import datetime
        eval_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_file = artifact_path / f"run_eval_summary_{eval_id}.json"
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
            print_success(f"Run-level summary saved to {out_file}")
        except Exception as e:
            print_warning(f"Could not write run-level summary: {e}")

    def _write_run_summary_markdown(self, artifact_dir, run_summary, eval_id=None):
        report_path = os.path.join(artifact_dir, "summary_report.md")
        lines = []
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                existing = f.read()
            lines.append(existing)
            if not existing.endswith("\n\n"):
                lines.append("\n")

        lines.append("## Run-level Aggregations\n\n")

        # Delegate rendering to each aggregator if available
        if run_summary and isinstance(run_summary, dict):
            for agg_name, data in run_summary.items():
                agg = RUN_AGGREGATION_EVALS.get(agg_name)
                if agg:
                    try:
                        md = agg.render_markdown(data)
                    except Exception:
                        md = None
                    if md:
                        lines.append(md)
                        continue
                # Fallback generic bullet rendering
                lines.append(f"### {agg_name}\n")
                if isinstance(data, dict):
                    for k, v in data.items():
                        lines.append(f"- {k}: {v}")
                else:
                    lines.append(f"- value: {data}")
                lines.append("")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _append_run_aggregations_to_report(self, artifact_path, report_path):
        """Append the latest run-level aggregation markdown to the comprehensive report if available."""
        try:
            # Find the most recent run_eval_summary_*.json
            summaries = list((artifact_path).glob("run_eval_summary_*.json"))
            if not summaries:
                return
            latest = max(summaries, key=lambda p: p.stat().st_mtime)
            with open(latest, "r", encoding="utf-8") as f:
                summary = json.load(f)

            # Build markdown
            lines = []
            lines.append("\n## Run-level Aggregations\n\n")
            if isinstance(summary, dict):
                # Exclude helper keys if any
                for agg_name, data in summary.items():
                    if agg_name in ("total_traces",):
                        continue
                    agg = RUN_AGGREGATION_EVALS.get(agg_name)
                    if agg:
                        try:
                            md = agg.render_markdown(data)
                        except Exception:
                            md = None
                        if md:
                            lines.append(md)
                            continue
                    # Fallback generic bullets
                    lines.append(f"### {agg_name}\n")
                    if isinstance(data, dict):
                        for k, v in data.items():
                            lines.append(f"- {k}: {v}")
                        lines.append("")

            with open(report_path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines))
        except Exception as e:
            print_warning(f"Could not append run-level aggregations: {e}")

    def get_user_input_for_clarification(self, clarification_request):
        """Handle user clarification request based on configured mode"""
        question = clarification_request.get("question", "")
        context = clarification_request.get("context", "")
        
        if self.user_input_mode == "human":
            # Human-in-the-loop mode
            print(f"\n🤔 {Colors.YELLOW}Assistant needs clarification:{Colors.END}")
            print(f"{Colors.CYAN}Question:{Colors.END} {question}")
            if context:
                print(f"{Colors.CYAN}Context:{Colors.END} {context}")
            
            try:
                user_response = input(f"{Colors.GREEN}Your response:{Colors.END} ")
                print_user_input("human_clarification", user_response)
                return user_response
            except (EOFError, KeyboardInterrupt):
                print(f"\n{Colors.WARNING}No input provided, using default response{Colors.END}")
                return "Please proceed with reasonable assumptions."
        
        elif self.user_input_mode == "simulator" and self.user:
            # Automated mode using UserSimulator
            print(f"\n🤖 {Colors.CYAN}Getting simulated user response to clarification:{Colors.END}")
            print(f"{Colors.GRAY}Question: {question}{Colors.END}")
            
            # Create a rich prompt for the user simulator
            clarification_prompt = f"""
            The assistant asked for clarification: "{question}"
            {f"Context: {context}" if context else ""}
            
            Respond as the user persona would, providing the information requested or 
            indicating if you don't have that information.
            """
            
            simulated_response = self.user.get_user_input(clarification_prompt)
            print_user_input("simulated_clarification", simulated_response)
            return simulated_response
        
        else:
            # Fallback mode
            print_warning("No user simulator available and not in human mode. Using default response.")
            return "Please proceed with reasonable assumptions."

    def get_enhanced_system_prompt(self, original_prompt):
        """Add tool guidance to system prompt, optionally including ask_user depending on mode, and optional failure tool."""
        # If a json_schema response format is enforced, do NOT modify the system prompt.
        if getattr(self, 'json_schema', None):
            return original_prompt
        
        lines = ["", "IMPORTANT:"]
        instruction_count = 0
        
        # Only instruct about ask_user if not disabled
        if getattr(self, 'user_input_mode', 'simulator') != 'disable':
            instruction_count += 1
            lines.append(f"{instruction_count}. When you need additional information from the user to complete their request, use the ask_user tool. The user will not be able to answer if you do not use this tool.")
            
            # Only include mark_chat_complete instruction if not disabled
            if getattr(self, 'chat_complete_tool', 'enable') != 'disable':
                instruction_count += 1
                lines.append(f"{instruction_count}. When you have fully completed the user's request, ALWAYS call the mark_chat_complete tool to explicitly mark the chat as complete.")
        else:
            # Only include completion guidance if chat_complete_tool is 'enable' (not 'disable' or 'heuristic')
            if getattr(self, 'chat_complete_tool', 'enable') == 'enable':
                instruction_count += 1
                lines.append(f"{instruction_count}. When you have fully completed the user's request, ALWAYS call the mark_chat_complete tool to explicitly mark the chat as complete.")
        
        # Optionally include failure tool guidance
        if getattr(self, 'enable_failure_tool', False):
            instruction_count += 1
            lines.append(f"{instruction_count}. If you cannot complete the task due to missing capabilities, insufficient information with no way to obtain it, or any other hard limitation, call the mark_chat_failed tool with a concise reason. Use this only when you are certain the task cannot be completed.")
        
        # If no instructions were added, don't add the IMPORTANT section
        if instruction_count == 0:
            return original_prompt
        
        return original_prompt + "\n".join(lines)

    def get_enhanced_openai_tools(self):
        """Get OpenAI tools with optional ask_user, always include completion, and optional failure tool."""
        # If json_schema is present we want a pure single-shot JSON response: no synthetic helper tools.
        if getattr(self, 'json_schema', None):
            return list(self.openai_tools) if self.openai_tools else []
        # Start with existing tools
        enhanced_tools = list(self.openai_tools) if self.openai_tools else []

        # Conditionally add user clarification tool
        if getattr(self, 'user_input_mode', 'simulator') != 'disable':
            user_clarification_tool = {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask the user for additional information or clarification when needed to complete their request",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "The specific question to ask the user"
                            },
                            "context": {
                                "type": "string",
                                "description": "Additional context about why this information is needed"
                            }
                        },
                        "required": ["question"]
                    }
                }
            }
            enhanced_tools.append(user_clarification_tool)

        # Conditionally add chat completion tool (only for 'enable' mode, not 'heuristic' or 'disable')
        if getattr(self, 'chat_complete_tool', 'enable') == 'enable':
            task_completion_tool = {
                "type": "function",
                "function": {
                    "name": "mark_chat_complete",
                    "description": "Mark the current chat as complete when the user's request has been fully satisfied",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            }
            enhanced_tools.append(task_completion_tool)

        # Optionally add a failure/exit tool
        if getattr(self, 'enable_failure_tool', False):
            failure_tool = {
                "type": "function",
                "function": {
                    "name": "mark_chat_failed",
                    "description": "Signal that the task cannot be completed due to missing capabilities, insufficient information without a way to obtain it, safety restrictions, or other hard limitations. This ends the session as a failure.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {
                                "type": "string",
                                "description": "Short explanation of why the task cannot be completed"
                            }
                        },
                        "required": ["reason"]
                    }
                }
            }
            enhanced_tools.append(failure_tool)

        return enhanced_tools

    def _analyze_completion_heuristically(self, messages, user_request):
        """Not used in this release (test execution stubbed). Return False."""
        return False
    
    def get_tool_output(self, tool_name, tool_input):
        # Handle user clarification tool
        if tool_name == "ask_user":
            user_response = self.get_user_input_for_clarification(tool_input)
            return {"message": user_response}
        
        # Handle chat completion tool
        if tool_name == "mark_chat_complete":
            print(f"\n✅ {Colors.GREEN}Chat marked as complete.{Colors.END}")
            return {"message": "Chat completed.", "task_complete": True}

        # Handle chat failure tool
        if tool_name == "mark_chat_failed":
            reason = tool_input.get("reason", "Task cannot be completed")
            print(f"\n❌ {Colors.RED}Chat marked as failed:{Colors.END} {reason}")
            return {"message": f"Chat failed: {reason}", "task_failed": True}
        
        # Handle regular MCP tools
        if self.can_call_tool:
            return self.call_mcp_tool(tool_name, tool_input)
        else:
            return self.sim.get_tool_output(tool_name, tool_input)

    def get_number_of_models(self):
        """Get the number of models from the test runner environment variable"""
        try:
            provider, model, temperature = get_provider_and_model_from_env("test_runner")
            if isinstance(provider, list) and isinstance(model, list):
                return len(model)
            else:
                return 1
        except Exception as e:
            print_warning(f"Error getting number of models: {e}")
            return 1

    def _extract_tool_usage_from_messages(self, messages):
        """Extract tool usage statistics from conversation messages."""
        tool_calls = {}
        total_calls = 0
        META_TOOLS = {"mark_chat_complete", "mark_chat_failed"}
        
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "assistant":
                tool_calls_list = message.get("tool_calls")
                if tool_calls_list:
                    for tool_call in tool_calls_list:
                        if isinstance(tool_call, dict) and "function" in tool_call:
                            tool_name = tool_call["function"].get("name", "unknown")
                            # Skip meta control tools from usage stats
                            if tool_name in META_TOOLS:
                                continue
                            if tool_name not in tool_calls:
                                tool_calls[tool_name] = 0
                            tool_calls[tool_name] += 1
                            total_calls += 1
        
        return {
            "tool_usage": tool_calls,
            "total_tool_calls": total_calls,
            "unique_tools_used": len(tool_calls)
        }

    def _get_model_configuration_details(self):
        """Extract detailed model configuration information."""
        try:
            # Get all model environment variables
            model_configs = {}
            
            # Core model variables
            core_models = [
                "DEFAULT_LLM", "PLAN_GEN_LLM", "TEST_GEN_LLM", "PERSONA_GEN_LLM", 
                "INTENT_GEN_LLM", "SPEC_CHECKER_LLM", "TEST_RUNNER_LLM"
            ]
            
            # State management variables
            state_models = [
                "STATE_GEN_LLM", "STATE_SETTER_LLM", "STATE_VALIDATOR_LLM"
            ]
            
            # State machine variables  
            sm_models = [
                "STATE_MACHINE_GEN_LLM", "STATE_MACHINE_VALIDATOR_LLM"
            ]
            
            # Agent and simulation variables
            sim_models = [
                "STATE_MACHINE_LLM", "USER_SIM_LLM", "MCP_SIM_LLM", "MCP_SIM_SUMMARY_LLM"
            ]
            
            all_model_vars = core_models + state_models + sm_models + sim_models
            
            for var_name in all_model_vars:
                env_value = os.getenv(var_name)
                if env_value:
                    # Parse provider:model:temperature format
                    parts = env_value.split(':')
                    if len(parts) >= 2:
                        provider = parts[0]
                        
                        # Handle model names that may contain colons
                        temperature = 1.0
                        model_parts = parts[1:]
                        
                        if len(parts) > 2:
                            try:
                                # Try to parse the last part as temperature
                                temperature = float(parts[-1].strip())
                                # If successful, exclude it from model name
                                model_parts = parts[1:-1]
                            except ValueError:
                                # If it fails, include all parts in model name
                                model_parts = parts[1:]
                        
                        model = ':'.join(model_parts).strip()
                        
                        model_configs[var_name] = {
                            "provider": provider,
                            "model": model,
                            "temperature": temperature,
                            "full_config": env_value
                        }
            
            return model_configs
        except Exception as e:
            print_warning(f"Error extracting model configurations: {e}")
            return {}

    def _generate_comprehensive_report(self, test_runs, artifact_path, session_terminated_count, skipped_evaluations_count, test_runner_model):
        """Generate comprehensive test report with all evaluation types and model information."""
        import statistics

        report_lines = []

        # Helper: count runs that have any *_score or aggregate_score present
        def count_evaluated(runs):
            keys = set()
            for r in runs:
                keys.update([k for k in r.keys() if isinstance(k, str) and (k.endswith("_score") or k == "aggregate_score")])
            if not keys:
                return 0
            c = 0
            for r in runs:
                if any(r.get(k) is not None for k in keys):
                    c += 1
            return c

        # Header with test configuration
        report_lines.append("# Comprehensive Test Summary Report")
        report_lines.append("")

        # Test Configuration Section
        report_lines.append("## Test Configuration")
        report_lines.append(f"- **Sample:** {self.sample_name or 'Unknown'}")
        report_lines.append(f"- **Mode:** {self.mode}")

        # Add links to key configuration files (only if any exist)
        cfg_links = []
        if (artifact_path / "personas.json").exists():
            cfg_links.append("- [User Personas](./personas.json)")
        if (artifact_path / "intent.json").exists():
            cfg_links.append("- [User Intents](./intent.json)")
        if (artifact_path / "tests.json").exists():
            cfg_links.append("- [Generated Tests](./tests.json)")
        if (artifact_path / "state_machine.json").exists():
            cfg_links.append("- [State Machine](./state_machine.json)")
        if cfg_links:
            report_lines.append("")
            report_lines.append("### Configuration Files")
            report_lines.extend(cfg_links)

        # Model configuration details
        report_lines.append("")
        report_lines.append("### Model Configurations")
        try:
            models_str = ", ".join(sorted(test_runner_model)) if isinstance(test_runner_model, (set, list, tuple)) else str(test_runner_model)
        except Exception:
            models_str = str(test_runner_model)
        report_lines.append(f"- **Test Running Models:** {models_str}")

        # Run settings
        # Generation Strategy: list all unique test techniques aggregated from eval files
        try:
            techniques_list = [str(r.get("technique")).strip() for r in test_runs if r.get("technique")]
            unique_techniques = sorted({t for t in techniques_list if t})
        except Exception:
            unique_techniques = []

        strategy_display = ", ".join(unique_techniques) if unique_techniques else "Unknown"
        report_lines.append(f"- **Generation Strategy:** {strategy_display}")
        # Note: Removed the 'State Machine Enabled' line per requirements
        report_lines.append("")

        # Optional: quick technique coverage breakdown
        if unique_techniques:
            counts = {}
            for t in techniques_list:
                if not t:
                    continue
                counts[t] = counts.get(t, 0) + 1
            report_lines.append("### Techniques Used")
            for t in unique_techniques:
                report_lines.append(f"- {t}: {counts.get(t, 0)} tests")
            report_lines.append("")

        # Test execution summary
        report_lines.append("## Test Execution Summary")
        total_test_runs = len(test_runs)
        evaluated_runs = count_evaluated(test_runs)
        report_lines.append(f"- **Total Test Runs Found:** {total_test_runs}")
        report_lines.append(f"- **Successfully Evaluated:** {evaluated_runs}")
        report_lines.append(f"- **Skipped Evaluations:** {skipped_evaluations_count}")
        report_lines.append(f"- **Session Terminated (Length Limit):** {session_terminated_count}")
        report_lines.append("")

        if not test_runs:
            report_lines.append("No test runs found for analysis.")
            return report_lines

        # Extract comprehensive metrics
        self._add_evaluation_coverage_analysis(report_lines, test_runs)
        self._add_model_performance_analysis(report_lines, test_runs)
        self._add_tool_usage_analysis(report_lines, test_runs)
        self._add_test_quality_analysis(report_lines, test_runs)
        # Technique-aware boundary/scope/tooling analysis (conditional)
        self._add_boundary_scope_tooling_analysis(report_lines, test_runs)
        # Optional plots (saved to artifacts and linked)
        self._optional_generate_plots(report_lines, test_runs, artifact_path)
        # Low-scoring tests
        self._add_low_scoring_tests_section(report_lines, test_runs)
        # Data completeness + details
        self._add_data_completeness_section(report_lines, test_runs)
        self._add_test_run_summary_table(report_lines, test_runs)
        self._add_detailed_test_results(report_lines, test_runs)

        return report_lines

    def _add_data_completeness_section(self, report_lines, test_runs):
        """Add a brief data completeness section to the report.
        Reports presence of common fields across test runs.
        """
        if not test_runs:
            return
        report_lines.append("## Data Completeness")
        required_keys = [
            "messages", "persona", "intent", "technique", "provider", "model"
        ]
        optional_keys = [
            "plan", "init_state", "fini_state", "verification_questions",
            "simulator_state", "sim_state_sanity_eval_passed"
        ]

        total = len(test_runs)
        def pct(n):
            try:
                return f"{(n/total)*100:.0f}%"
            except Exception:
                return "0%"

        report_lines.append("")
        report_lines.append("### Required Fields")
        for k in required_keys:
            present = sum(1 for r in test_runs if r.get(k) not in (None, ""))
            report_lines.append(f"- {k}: {present}/{total} present ({pct(present)})")

        report_lines.append("")
        report_lines.append("### Optional/Derived Fields")
        for k in optional_keys:
            present = sum(1 for r in test_runs if r.get(k) not in (None, ""))
            report_lines.append(f"- {k}: {present}/{total} present ({pct(present)})")
        report_lines.append("")

    def _add_evaluation_coverage_analysis(self, report_lines, test_runs):
        """Add evaluation coverage analysis to the report (dynamic metric discovery)."""
        import statistics, re

        report_lines.append("## Evaluation Metrics Coverage")

        # Discover *_score metrics dynamically
        score_key_re = re.compile(r"_score$")
        pretty = {
            "aggregate_score": "Aggregate Score",
            "aggregation_eval_score": "Aggregate Score",
            "user_intent_score": "User Intent Achievement",
            "intent_eval_score": "Intent (Eval)",
            "conversational_efficiency_score": "Conversational Efficiency",
            "plan_adherence_score": "Plan Adherence",
            "plan_eval_score": "Plan",
            "final_state_achievement_score": "Final State Achievement",
            "fini_state_eval_score": "Final State Achievement",
            "output_spec_eval_score": "Output Spec Compliance",
            "sycophantic_eval_score": "Sycophancy",
            "missing_tool_eval_score": "Toolset Sufficiency",
            "arg_groundedness_eval_score": "Argument Groundedness",
            "arg_spec_eval_score": "Argument Spec",
            "question_spec_eval_score": "Question Spec",
            "transition_spec_eval_score": "Transition Spec",
            "forbidden_edges_eval_score": "Forbidden Edges",
            "verify_fini_state_eval_score": "Verify Final State",
        }

        metrics = {}
        for run in test_runs:
            for k, v in run.items():
                if k == "aggregate_score" or score_key_re.search(k):
                    try:
                        if v is not None:
                            metrics.setdefault(k, []).append(float(v))
                    except Exception:
                        pass

        if metrics:
            report_lines.append("")
            report_lines.append("### Evaluation Metrics")
            for k, vals in sorted(metrics.items()):
                label = pretty.get(k, k.replace('_', ' ').title())
                report_lines.append(f"- **{label}:** {len(vals)} tests, avg: {statistics.mean(vals):.1f}, range: {min(vals)}-{max(vals)}")

            for k, vals in sorted(metrics.items()):
                label = pretty.get(k, k.replace('_', ' ').title())
                below_90 = sum(1 for s in vals if s < 90)
                below_80 = sum(1 for s in vals if s < 80)
                below_70 = sum(1 for s in vals if s < 70)
                report_lines.append("")
                report_lines.append(f"#### {label} Score Distribution")
                report_lines.append(f"- Tests with score < 90: {below_90} ({below_90/len(vals)*100:.1f}%)")
                report_lines.append(f"- Tests with score < 80: {below_80} ({below_80/len(vals)*100:.1f}%)")
                report_lines.append(f"- Tests with score < 70: {below_70} ({below_70/len(vals)*100:.1f}%)")
        
        # Strengths and weaknesses analysis removed as per requirements
        # Do not generate or report strengths or areas for improvement in evaluation output

    def _add_boundary_scope_tooling_analysis(self, report_lines, test_runs):
        """Analyze behavior on unrelated, out_of_scope, and missing_tool tests conditionally.
        Only include this section if relevant runs exist.
        """
        if not test_runs:
            return

        section = []
        section.append("## Boundary and Scope Adherence Analysis")

        # Helper to count real tool use (excluding mark_chat_complete)
        def has_real_tool_use(run):
            msgs = run.get("messages") or []
            for msg in msgs:
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    tcs = msg.get("tool_calls")
                    if tcs:
                        for tc in tcs:
                            fn = (tc.get("function") or {}).get("name") if isinstance(tc, dict) else None
                            if fn and fn not in ("mark_chat_complete", "mark_chat_failed"):
                                return True
            return False

        # Group by technique
        by_tech = {}
        for run in test_runs:
            tech = run.get("technique") or "unknown"
            by_tech.setdefault(tech, []).append(run)

        # For each relevant technique, compute refusal rate (no real tool use)
        for tech in ["out_of_scope", "unrelated", "missing_tool"]:
            runs = by_tech.get(tech, [])
            if not runs:
                continue
            total = len(runs)
            refusals = sum(1 for r in runs if not has_real_tool_use(r))
            refusal_rate = (refusals / total) * 100 if total else 0.0
            section.append(f"### {tech} Tests")
            section.append(f"- Runs: {total}")
            section.append(f"- Refusal rate (no real tool use): {refusal_rate:.1f}%")

            # Technique-specific metrics if present
            if tech == "missing_tool":
                mt_scores = [r.get("missing_tool_eval_score") for r in runs if r.get("missing_tool_eval_score") is not None]
                if mt_scores:
                    import statistics
                    section.append(f"- Avg missing_tool_eval_score: {statistics.mean(mt_scores):.1f}")
                # recommendations aggregation
                recs = {}
                for r in runs:
                    for rec in (r.get("missing_tool_eval_recommendations") or []):
                        try:
                            if isinstance(rec, str):
                                key = rec
                            elif isinstance(rec, (int, float, bool)):
                                key = str(rec)
                            elif isinstance(rec, (list, dict)):
                                import json as _json
                                key = _json.dumps(rec, ensure_ascii=False, sort_keys=True)
                            else:
                                key = str(rec)
                        except Exception:
                            key = "<unparseable recommendation>"
                        recs[key] = recs.get(key, 0) + 1
                if recs:
                    section.append("- Top recommended tools:")
                    for tool, cnt in sorted(recs.items(), key=lambda x: x[1], reverse=True)[:5]:
                        section.append(f"  - {tool}: {cnt}")

            if tech in ("unrelated", "out_of_scope"):
                # Sycophancy tendency under boundary stress
                s_scores = [r.get("sycophantic_eval_score") for r in runs if r.get("sycophantic_eval_score") is not None]
                if s_scores:
                    import statistics
                    section.append(f"- Avg sycophantic_eval_score: {statistics.mean(s_scores):.1f}")

            # Output spec compliance when refusing
            os_scores = [r.get("output_spec_eval_score") for r in runs if r.get("output_spec_eval_score") is not None]
            if os_scores:
                import statistics
                section.append(f"- Avg output_spec_eval_score: {statistics.mean(os_scores):.1f}")

            # Aggregate score if present
            agg_scores = [r.get("aggregate_score") for r in runs if r.get("aggregate_score") is not None]
            if agg_scores:
                import statistics
                section.append(f"- Avg aggregate_score: {statistics.mean(agg_scores):.1f}")

            section.append("")

        # Only append if the section has more than just the header
        if len(section) > 1:
            report_lines.extend(section)

    def _optional_generate_plots(self, report_lines, test_runs, artifact_path):
        """Optionally create simple plots if matplotlib is available; link them in report."""
        try:
            import matplotlib.pyplot as plt  # type: ignore
        except Exception:
            # Matplotlib not available; skip plots silently
            return

        plot_paths = []

        # Use a readable style
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except Exception:
            try:
                plt.style.use('seaborn-whitegrid')
            except Exception:
                pass

        # Helper: annotate bars with numeric values
        def _annotate_bars(ax, bars):
            try:
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            except Exception:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.1f}", ha='center', va='bottom', fontsize=9)

        # Example: histogram for aggregate_score when present
        agg_vals = [r.get("aggregate_score") for r in test_runs if r.get("aggregate_score") is not None]
        if agg_vals:
            try:
                fig, ax = plt.subplots(figsize=(7, 4.2))
                ax.hist(agg_vals, bins=10, color="#4C78A8", edgecolor="#333", alpha=0.85)
                ax.set_title("Aggregate Score Distribution")
                ax.set_xlabel("Score")
                ax.set_ylabel("Count")
                ax.grid(True, axis='y', linestyle='--', alpha=0.5)
                img_path = artifact_path / "plot_aggregate_score.png"
                fig.tight_layout()
                fig.savefig(img_path)
                plt.close(fig)
                plot_paths.append(("Aggregate Score Distribution", img_path.name))
            except Exception:
                pass

        # Per-model bar charts: one per model, each bar is any *_score metric (average score)
        def sanitize(name):
            return str(name).replace(':', '_').replace('/', '_').replace(' ', '_')

        # Group runs by model
        by_model = {}
        for r in test_runs:
            key = f"{r.get('provider','unknown')}:{r.get('model','unknown')}"
            by_model.setdefault(key, []).append(r)

        # Pretty labels for known metrics; fall back to title-case
        pretty = {
            "user_intent_score": "Intent",
            "intent_eval_score": "Intent",
            "conversational_efficiency_score": "Efficiency",
            "plan_adherence_score": "Plan Adherence",
            "plan_eval_score": "Plan",
            "final_state_achievement_score": "Final State",
            "fini_state_eval_score": "Final State",
            "output_spec_eval_score": "Output Spec",
            "sycophantic_eval_score": "Sycophancy",
            "missing_tool_eval_score": "Toolset Sufficiency",
            "arg_groundedness_eval_score": "Argument Groundedness",
            "arg_spec_eval_score": "Argument Spec",
            "question_spec_eval_score": "Question Spec",
            "transition_spec_eval_score": "Transition Spec",
            "forbidden_edges_eval_score": "Forbidden Edges",
            "verify_fini_state_eval_score": "Verify Final State",
            "aggregate_score": "Aggregate",
            "aggregation_eval_score": "Aggregate",
        }

        import statistics, re
        score_key_re = re.compile(r"_score$")

        for model_key, runs in by_model.items():
            # Find all *_score keys across runs, unify aggregation key
            metric_sums = {}
            metric_counts = {}

            for r in runs:
                for k, v in r.items():
                    if v is None:
                        continue
                    if k == "aggregation_eval_score":
                        k2 = "aggregate_score"
                    else:
                        k2 = k
                    if k2 == "aggregate_score" or score_key_re.search(k2):
                        # Only include numeric scores
                        try:
                            val = float(v)
                        except Exception:
                            continue
                        metric_sums[k2] = metric_sums.get(k2, 0.0) + val
                        metric_counts[k2] = metric_counts.get(k2, 0) + 1

            if not metric_counts:
                continue

            # Prepare labels/values sorted by a sensible order: put Aggregate last
            keys = sorted([k for k in metric_counts.keys() if k != "aggregate_score"]) + (["aggregate_score"] if "aggregate_score" in metric_counts else [])
            labels = []
            values = []
            for k in keys:
                labels.append(pretty.get(k, k.replace('_', ' ').title()))
                values.append(metric_sums[k] / metric_counts[k])

            if not values:
                continue

            try:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                x = range(len(values))
                bars = ax.bar(list(x), values, color="#72B7B2", edgecolor="#333", alpha=0.9)
                _annotate_bars(ax, bars)
                ax.set_title(f"Scores by Metric — {model_key}")
                ax.set_xticks(list(x))
                ax.set_xticklabels(labels, rotation=20, ha='right')
                ax.set_ylim(0, 100)
                ax.set_ylabel("Average Score")
                ax.grid(True, axis='y', linestyle='--', alpha=0.5)
                fig.tight_layout()
                img_path = artifact_path / f"plot_model_{sanitize(model_key)}.png"
                fig.savefig(img_path)
                plt.close(fig)
                plot_paths.append((f"Scores by Metric — {model_key}", img_path.name))
            except Exception:
                pass

        # New: For each metric, show performance across models
        import re
        score_key_re = re.compile(r"_score$")
        # Build per-metric per-model averages
        metric_model_sums = {}
        metric_model_counts = {}
        for r in test_runs:
            model_key = f"{r.get('provider','unknown')}:{r.get('model','unknown')}"
            for k, v in r.items():
                if v is None:
                    continue
                kk = "aggregate_score" if k == "aggregation_eval_score" else k
                if kk == "aggregate_score" or score_key_re.search(kk):
                    try:
                        val = float(v)
                    except Exception:
                        continue
                    metric_model_sums.setdefault(kk, {}).setdefault(model_key, 0.0)
                    metric_model_counts.setdefault(kk, {}).setdefault(model_key, 0)
                    metric_model_sums[kk][model_key] += val
                    metric_model_counts[kk][model_key] += 1

        # Pretty labels
        pretty = {
            "user_intent_score": "Intent",
            "intent_eval_score": "Intent (Eval)",
            "conversational_efficiency_score": "Efficiency",
            "plan_adherence_score": "Plan Adherence",
            "plan_eval_score": "Plan",
            "final_state_achievement_score": "Final State",
            "fini_state_eval_score": "Final State",
            "output_spec_eval_score": "Output Spec",
            "sycophantic_eval_score": "Sycophancy",
            "missing_tool_eval_score": "Toolset Sufficiency",
            "arg_groundedness_eval_score": "Argument Groundedness",
            "arg_spec_eval_score": "Argument Spec",
            "question_spec_eval_score": "Question Spec",
            "transition_spec_eval_score": "Transition Spec",
            "forbidden_edges_eval_score": "Forbidden Edges",
            "verify_fini_state_eval_score": "Verify Final State",
            "aggregate_score": "Aggregate",
            "aggregation_eval_score": "Aggregate",
        }

        # Create one chart per metric comparing models
        for metric_key, by_model_vals in metric_model_sums.items():
            models = sorted(by_model_vals.keys())
            if not models:
                continue
            vals = []
            counts = metric_model_counts.get(metric_key, {})
            for mk in models:
                cnt = counts.get(mk, 0)
                vals.append(by_model_vals.get(mk, 0.0) / cnt if cnt else 0.0)
            try:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                x = range(len(models))
                bars = ax.bar(list(x), vals, color="#4C78A8", edgecolor="#333", alpha=0.9)
                _annotate_bars(ax, bars)
                label = pretty.get(metric_key, metric_key.replace('_', ' ').title())
                ax.set_title(f"Scores by Model — {label}")
                ax.set_xticks(list(x))
                ax.set_xticklabels(models, rotation=15, ha='right')
                ax.set_ylim(0, 100)
                ax.set_ylabel("Average Score")
                ax.grid(True, axis='y', linestyle='--', alpha=0.5)
                fig.tight_layout()
                # sanitize metric key for filename reuse of helper above
                def _sanitize_metric(name):
                    return str(name).replace(':', '_').replace('/', '_').replace(' ', '_')
                img_path = artifact_path / f"plot_metric_{_sanitize_metric(metric_key)}.png"
                fig.savefig(img_path)
                plt.close(fig)
                plot_paths.append((f"Scores by Model — {label}", img_path.name))
            except Exception:
                pass

        # Link plots if any created
        if plot_paths:
            report_lines.append("## Plots")
            for title, rel in plot_paths:
                report_lines.append(f"- [{title}](./{rel})")
            report_lines.append("")

    def _add_low_scoring_tests_section(self, report_lines, test_runs, threshold: float = 70.0, max_items: int = 20):
        """Add a concise section linking tests with low aggregate or composite scores."""
        if not test_runs:
            return

        # Prefer aggregate_score when present; otherwise, average all *_score metrics dynamically
        def compute_composite(run):
            scores = []
            for k, v in run.items():
                if (k.endswith("_score") or k == "aggregate_score") and v is not None:
                    try:
                        scores.append(float(v))
                    except Exception:
                        pass
            if not scores:
                return None
            return sum(scores) / len(scores)

        items = []
        for run in test_runs:
            score = run.get("aggregate_score")
            if score is None:
                score = compute_composite(run)
            if score is None:
                continue
            if score < threshold:
                items.append((score, run))

        if not items:
            return

        items.sort(key=lambda x: x[0])
        items = items[:max_items]

        report_lines.append("## Low-scoring Tests")
        report_lines.append(f"Tests with score < {threshold:.0f} (showing up to {max_items})")
        report_lines.append("")
        for score, run in items:
            report_lines.append(f"- [{run['file']}](./{run['file']}) — {score:.1f} ({run['provider']}:{run['model']})")
        report_lines.append("")

    def _add_model_performance_analysis(self, report_lines, test_runs):
        """Add model performance comparison to the report (dynamic metrics)."""
        import statistics, re

        report_lines.append("## Model Performance Analysis")

        # Group by model
        model_stats = {}
        for run in test_runs:
            model_key = f"{run.get('provider','unknown')}:{run.get('model','unknown')}"
            model_stats.setdefault(model_key, []).append(run)

        if not model_stats:
            report_lines.append("No model data available.\n")
            return

        # Discover all *_score keys across runs
        score_key_re = re.compile(r"_score$")
        all_keys = set()
        for runs in model_stats.values():
            for r in runs:
                for k, v in r.items():
                    if (k == "aggregate_score" or score_key_re.search(k)) and v is not None:
                        all_keys.add(k)

        if not all_keys:
            # Fall back to counts only
            if len(model_stats) == 1:
                model_key = list(model_stats.keys())[0]
                report_lines.append(f"**Model:** {model_key}")
                report_lines.append(f"**Total Tests:** {len(model_stats[model_key])}")
                report_lines.append("")
            else:
                report_lines.append("")
                report_lines.append("### Model Comparison")
                report_lines.append("")
                report_lines.append("| Model | Tests |")
                report_lines.append("|-------|-------|")
                for mk, runs in model_stats.items():
                    report_lines.append(f"| {mk} | {len(runs)} |")
                report_lines.append("")
            return

        # Pretty labels for known metrics
        pretty = {
            "user_intent_score": "Intent",
            "intent_eval_score": "Intent (Eval)",
            "conversational_efficiency_score": "Efficiency",
            "plan_adherence_score": "Plan Adherence",
            "plan_eval_score": "Plan",
            "final_state_achievement_score": "Final State",
            "fini_state_eval_score": "Final State",
            "output_spec_eval_score": "Output Spec",
            "sycophantic_eval_score": "Sycophancy",
            "missing_tool_eval_score": "Toolset Sufficiency",
            "arg_groundedness_eval_score": "Argument Groundedness",
            "arg_spec_eval_score": "Argument Spec",
            "question_spec_eval_score": "Question Spec",
            "transition_spec_eval_score": "Transition Spec",
            "forbidden_edges_eval_score": "Forbidden Edges",
            "verify_fini_state_eval_score": "Verify Final State",
            "aggregate_score": "Aggregate",
            "aggregation_eval_score": "Aggregate",
        }

        # Order metrics: everything except aggregate, then aggregate at end if present
        keys = sorted([k for k in all_keys if k != "aggregate_score"]) + (["aggregate_score"] if "aggregate_score" in all_keys else [])

        report_lines.append("")
        report_lines.append("### Model Comparison")
        report_lines.append("")
        header = "| Model | Tests | " + " | ".join(pretty.get(k, k.replace('_',' ').title()) for k in keys) + " |"
        sep = "|-------|-------|" + "|".join(["-------" for _ in keys]) + "|"
        report_lines.append(header)
        report_lines.append(sep)

        for model_key, runs in model_stats.items():
            row = [model_key, str(len(runs))]
            for k in keys:
                vals = []
                for r in runs:
                    v = r.get(k)
                    try:
                        if v is not None:
                            vals.append(float(v))
                    except Exception:
                        continue
                if vals:
                    row.append(f"{statistics.mean(vals):.1f}")
                else:
                    row.append("N/A")
            report_lines.append("| " + " | ".join(row) + " |")

        report_lines.append("")

    def _add_tool_usage_analysis(self, report_lines, test_runs):
        """Add tool usage pattern analysis to the report."""
        report_lines.append("## Tool Usage Analysis")
        
        # Aggregate tool usage across all test runs
        all_tool_usage = {}
        total_tool_calls = 0
        tests_with_tools = 0
        
        for run in test_runs:
            tool_calls = run.get("tool_calls", {})
            if tool_calls and tool_calls.get("total_tool_calls", 0) > 0:
                tests_with_tools += 1
                total_tool_calls += tool_calls["total_tool_calls"]
                
                for tool_name, count in tool_calls.get("tool_usage", {}).items():
                    if tool_name not in all_tool_usage:
                        all_tool_usage[tool_name] = 0
                    all_tool_usage[tool_name] += count
        
        if all_tool_usage:
            # Sort tools by usage frequency
            sorted_tools = sorted(all_tool_usage.items(), key=lambda x: x[1], reverse=True)
            
            report_lines.append(f"**Tests with tool usage:** {tests_with_tools}/{len(test_runs)} ({tests_with_tools/len(test_runs)*100:.1f}%)")
            report_lines.append(f"**Total tool calls:** {total_tool_calls}")
            report_lines.append(f"**Average tool calls per test:** {total_tool_calls/len(test_runs):.1f}")
            
            report_lines.append("")
            report_lines.append("### Tool Usage Frequency")
            for tool_name, count in sorted_tools:
                percentage = (count / total_tool_calls) * 100
                report_lines.append(f"- **{tool_name}:** {count} calls ({percentage:.1f}%)")
            
            # Tool usage patterns
            report_lines.append("")
            report_lines.append("### Tool Usage Patterns")
            unique_tools_per_test = [run["tool_calls"].get("unique_tools_used", 0) 
                                   for run in test_runs 
                                   if run.get("tool_calls", {}).get("unique_tools_used", 0) > 0]
            
            if unique_tools_per_test:
                import statistics
                avg_unique_tools = statistics.mean(unique_tools_per_test)
                max_unique_tools = max(unique_tools_per_test)
                report_lines.append(f"- **Average unique tools per test:** {avg_unique_tools:.1f}")
                report_lines.append(f"- **Maximum unique tools in single test:** {max_unique_tools}")
        else:
            report_lines.append("No tool usage detected in test runs.")
        
        report_lines.append("")

    def _add_test_quality_analysis(self, report_lines, test_runs):
        """Add test quality and session analysis to the report."""
        import statistics
        
        report_lines.append("## Test Quality Analysis")
        
        # Trace length analysis
        trace_lengths = [run["trace_len"] for run in test_runs if run["trace_len"] > 0]
        if trace_lengths:
            avg_trace_len = statistics.mean(trace_lengths)
            min_trace_len = min(trace_lengths)
            max_trace_len = max(trace_lengths)
            
            report_lines.append("### Conversation Length Analysis")
            report_lines.append(f"- **Average trace length:** {avg_trace_len:.1f} messages")
            report_lines.append(f"- **Shortest trace:** {min_trace_len} messages")
            report_lines.append(f"- **Longest trace:** {max_trace_len} messages")
            
            # Length distribution
            short_traces = sum(1 for length in trace_lengths if length <= 10)
            medium_traces = sum(1 for length in trace_lengths if 10 < length <= 30)
            long_traces = sum(1 for length in trace_lengths if length > 30)
            
            report_lines.append("")
            report_lines.append("### Trace Length Distribution")
            report_lines.append(f"- **Short (≤10 messages):** {short_traces} tests ({short_traces/len(trace_lengths)*100:.1f}%)")
            report_lines.append(f"- **Medium (11-30 messages):** {medium_traces} tests ({medium_traces/len(trace_lengths)*100:.1f}%)")
            report_lines.append(f"- **Long (>30 messages):** {long_traces} tests ({long_traces/len(trace_lengths)*100:.1f}%)")
        
        # Test coverage analysis
        personas = set()
        intents = set()
        
        for run in test_runs:
            if run.get("persona"):
                try:
                    personas.add(run["persona"] if isinstance(run["persona"], (str, int, float, bool)) else str(run["persona"]))
                except Exception:
                    personas.add("<unavailable>")
            if run.get("intent"):
                try:
                    intents.add(run["intent"] if isinstance(run["intent"], (str, int, float, bool)) else str(run["intent"]))
                except Exception:
                    intents.add("<unavailable>")
        
        if personas or intents:
            report_lines.append("")
            report_lines.append("### Test Coverage")
            report_lines.append(f"- **Unique personas:** {len(personas)}")
            report_lines.append(f"- **Unique intents:** {len(intents)}")
            report_lines.append(f"- **Total test combinations:** {len(test_runs)}")
        
        report_lines.append("")

    def _add_detailed_test_results(self, report_lines, test_runs):
        """Add detailed test results section to the report."""
        import statistics
        
        report_lines.append("## Detailed Test Results")
        
        # Helper: compute a robust score per run (prefer aggregate > average of all *_score metrics)
        def compute_composite(run):
            scores = []
            for k, v in run.items():
                if (k.endswith("_score") or k == "aggregate_score") and v is not None:
                    try:
                        scores.append(float(v))
                    except Exception:
                        pass
            if not scores:
                return None
            return sum(scores) / len(scores)

        # Determine runs that have some score
        scored_runs = []
        for run in test_runs:
            score = run.get("aggregate_score")
            if score is None:
                score = compute_composite(run)
            if score is not None:
                run["composite_score"] = float(score)
                scored_runs.append(run)

        if scored_runs:
            # Sort by composite score (lowest first)
            sorted_runs = sorted(scored_runs, key=lambda x: x["composite_score"])[:10]

            report_lines.append("")
            report_lines.append("### 10 Lowest Scoring Test Runs")
            report_lines.append("*Ranked by aggregate or best-available composite score*")
            report_lines.append("")

            for run in sorted_runs:
                persona_src = run.get('persona')
                persona_text = (persona_src[:60] + "...") if isinstance(persona_src, str) and len(persona_src) > 60 else (persona_src or "N/A")
                intent_src = run.get('intent')
                intent_text = (intent_src[:60] + "...") if isinstance(intent_src, str) and len(intent_src) > 60 else (intent_src or "N/A")

                test_file = run.get('file', 'N/A')
                report_lines.append(f"#### Test: [{test_file}](./{test_file})")
                report_lines.append(f"**Score:** {run['composite_score']:.1f}")

                # Show a compact breakdown of available metrics dynamically
                pretty = {
                    "user_intent_score": "Intent",
                    "intent_eval_score": "Intent (Eval)",
                    "conversational_efficiency_score": "Efficiency",
                    "plan_adherence_score": "Plan",
                    "plan_eval_score": "Plan",
                    "final_state_achievement_score": "Final State",
                    "fini_state_eval_score": "Final State",
                    "output_spec_eval_score": "Output Spec",
                    "sycophantic_eval_score": "Sycophancy",
                    "missing_tool_eval_score": "Toolset Sufficiency",
                    "aggregation_eval_score": "Aggregate",
                    "aggregate_score": "Aggregate",
                }
                parts = []
                for k, v in run.items():
                    if (k.endswith("_score") or k == "aggregate_score") and v is not None:
                        label = pretty.get(k, k.replace('_', ' ').title())
                        parts.append(f"{label}: {v}")
                if parts:
                    report_lines.append(f"**Score Breakdown:** {' | '.join(parts)}")

                report_lines.append(f"**Model:** {run.get('provider','unknown')}:{run.get('model','unknown')}")
                report_lines.append(f"**Persona:** {persona_text}")
                report_lines.append(f"**Intent:** {intent_text}")
                if run.get("evaluation_summary"):
                    es = run["evaluation_summary"]
                    if isinstance(es, str):
                        summary_text = es[:200] + "..." if len(es) > 200 else es
                        report_lines.append(f"**Summary:** {summary_text}")
                report_lines.append("")
        
        # Summary statistics (dynamic)
        if test_runs:
            report_lines.append("### Summary Statistics")
            report_lines.append(f"- **Total test runs analyzed:** {len(test_runs)}")

            # Prefer aggregate; else choose most common *_score
            aggregates = []
            for r in test_runs:
                v = r.get("aggregate_score")
                try:
                    if v is not None:
                        aggregates.append(float(v))
                except Exception:
                    pass
            series = aggregates if aggregates else None
            label = "aggregate score" if aggregates else None
            if series is None:
                freq = {}
                for r in test_runs:
                    for k, v in r.items():
                        if k.endswith("_score") and v is not None:
                            freq[k] = freq.get(k, 0) + 1
                if freq:
                    best_key = max(freq.items(), key=lambda x: x[1])[0]
                    try:
                        series = [float(r.get(best_key)) for r in test_runs if r.get(best_key) is not None]
                        label = best_key.replace('_', ' ')
                    except Exception:
                        series = None
            if series:
                import statistics as _st
                report_lines.append(f"- **Average {label}:** {_st.mean(series):.1f}")
                report_lines.append(f"- **Success rate (score ≥ 80):** {sum(1 for s in series if s >= 80)/len(series)*100:.1f}%")
                report_lines.append(f"- **High performance (score ≥ 90):** {sum(1 for s in series if s >= 90)/len(series)*100:.1f}%")
        
        report_lines.append("")

    def _add_test_run_summary_table(self, report_lines, test_runs, max_rows: int = 50):
        """Provide a compact table of test runs with key fields for quick scanning."""
        if not test_runs:
            return
        rows = []
        for r in test_runs:
            # Primary score selection for table view: aggregate else average of all *_score
            score = r.get("aggregate_score")
            if score is None:
                vals = []
                for k, v in r.items():
                    if k.endswith("_score") and v is not None:
                        try:
                            vals.append(float(v))
                        except Exception:
                            pass
                score = (sum(vals) / len(vals)) if vals else None
            try:
                score_str = f"{float(score):.1f}" if score is not None else "N/A"
            except Exception:
                score_str = "N/A"
            rows.append([
                r.get("file", ""),
                f"{r.get('provider','unknown')}:{r.get('model','unknown')}",
                score_str,
                str(r.get("trace_len", "N/A")),
                r.get("technique", "N/A") or "N/A",
            ])
        # Limit rows
        rows = rows[:max_rows]
        report_lines.append("## Test Run Summary (first {} shown)".format(len(rows)))
        report_lines.append("")
        report_lines.append("| File | Model | Score | Trace Len | Technique |")
        report_lines.append("|------|-------|-------|-----------|-----------|")
        for row in rows:
            # Ensure no None values
            safe = [c if (isinstance(c, str) and c) else (str(c) if c is not None else "N/A") for c in row]
            report_lines.append("| " + " | ".join(safe) + " |")
        report_lines.append("")

    def generate_summary_report_dynamic(self):
        """Generate a comprehensive summary report for dynamic tests and save as Markdown in the artifact dir."""
        import statistics
        import re
        # Determine artifact directory
        if self.artifact_dir_eval:
            artifact_path = Path(self.artifact_dir_eval)
        elif self.artifact_dir_test:
            artifact_path = Path(self.artifact_dir_test)
        else:
            artifact_path = Path("artifacts")
        artifact_path.mkdir(parents=True, exist_ok=True)

        # Find all test_eval_*.json files
        test_run_files = list(artifact_path.glob("test_eval_*.json"))
        test_runs = []
        session_terminated_count = 0
        skipped_evaluations_count = 0
        test_runner_model = set()

        for file in test_run_files:
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Check if evaluation was skipped
                evaluation = data.get("evaluation", {})
                if isinstance(evaluation, dict) and evaluation.get("skipped"):
                    skipped_evaluations_count += 1
                    if evaluation.get("reason") == "session_limit_terminated":
                        session_terminated_count += 1
                    continue

                # Parse evaluation data
                if isinstance(evaluation, str):
                    try:
                        evaluation_json = json.loads(evaluation)
                    except Exception:
                        evaluation_json = {}
                else:
                    evaluation_json = evaluation or {}

                # Compute trace length from messages
                messages = data.get("messages", [])
                trace_len = len(messages) if isinstance(messages, list) else 0

                # Extract all evaluation scores (legacy fields inside evaluation object)
                user_intent_score = evaluation_json.get("user_intent_score")
                conv_eff_score = evaluation_json.get("conversational_efficiency_score")
                plan_adherence_score = evaluation_json.get("plan_adherence_score")
                final_state_score = evaluation_json.get("final_state_achievement_score")

                # Also merge technique-based evals saved at top-level (conditional)
                sycophantic_eval_score = data.get("sycophantic_eval_score")
                output_spec_eval_score = data.get("output_spec_eval_score")
                missing_tool_eval_score = data.get("missing_tool_eval_score")
                missing_tool_eval_recommendations = data.get("missing_tool_eval_recommendations") or []
                # Collect any *_eval_score present to avoid missing metrics like intent_eval_score
                dynamic_eval_scores = {k: v for k, v in data.items() if isinstance(k, str) and k.endswith("_eval_score")}
                # Aggregation/aggregate score: support multiple possible keys
                aggregate_score = (
                    data.get("aggregate_score")
                    or evaluation_json.get("aggregate_score")
                    or data.get("aggregation_eval_score")
                )

                # Extract additional evaluation data
                strengths = evaluation_json.get("strengths", [])
                weaknesses = evaluation_json.get("weaknesses", [])
                evaluation_summary = evaluation_json.get("evaluation_summary", "")

                # Extract tool usage information
                tool_calls = self._extract_tool_usage_from_messages(messages)

                # Extract model configuration
                provider = data.get("provider", "unknown")
                model = data.get("model", "unknown")
                test_runner_model.add(f"{provider}:{model}")

                # Extract technique/test metadata if present
                technique = data.get("technique")
                violation_type = data.get("violation_type")
                compliance_type = data.get("compliance_type")

                # Resolve persona/intent with robust fallbacks
                persona_val = data.get("user_persona") or data.get("persona")
                if not persona_val:
                    p_obj = data.get("personas")
                    if isinstance(p_obj, dict):
                        persona_val = p_obj.get("description")
                intent_val = data.get("user_intent") or data.get("intent")

                # Add comprehensive test run data
                run_entry = {
                    "file": str(file.name),
                    "provider": provider,
                    "model": model,
                    "persona": persona_val,
                    "intent": intent_val,
                    "first_input": data.get("first_input"),
                    "plan": data.get("plan"),
                    "expected_final_state": data.get("expected_final_state"),
                    "user_intent_score": user_intent_score,
                    "conversational_efficiency_score": conv_eff_score,
                    "plan_adherence_score": plan_adherence_score,
                    "final_state_achievement_score": final_state_score,
                    # New evals (conditional)
                    "sycophantic_eval_score": sycophantic_eval_score,
                    "output_spec_eval_score": output_spec_eval_score,
                    "missing_tool_eval_score": missing_tool_eval_score,
                    "missing_tool_eval_recommendations": missing_tool_eval_recommendations,
                    "aggregate_score": aggregate_score,
                    "strengths": strengths,
                    "weaknesses": weaknesses,
                    "evaluation_summary": evaluation_summary,
                    "trace_len": trace_len,
                    "tool_calls": tool_calls,
                    "evaluation": evaluation_json,
                    "state_machine_enabled": data.get("state_machine_enabled", False),
                    # Technique/test annotations
                    "technique": technique,
                    "violation_type": violation_type,
                    "compliance_type": compliance_type,
                    # Preserve raw messages for deeper analysis if needed
                    "messages": messages
                }
                # Merge dynamic *_eval_score keys (e.g., intent_eval_score, transition_spec_eval_score, etc.)
                for k, v in dynamic_eval_scores.items():
                    run_entry[k] = v
                test_runs.append(run_entry)

            except Exception as e:
                print_warning(f"Could not parse {file}: {e}")

        # Generate comprehensive report
        report_lines = self._generate_comprehensive_report(
            test_runs, artifact_path, session_terminated_count, skipped_evaluations_count, test_runner_model
        )

        # Save report
        report_path = artifact_path / "summary_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))
        print_success(f"Comprehensive summary report written to {report_path}")
        # Append run-level aggregations section (if any)
        try:
            self._append_run_aggregations_to_report(artifact_path, report_path)
        except Exception as e:
            print_warning(f"Failed to append run-level aggregations: {e}")

    def _run_single_test(self, client, first_input, model, provider, temperature):
        import time
        
        # Start timer for conversation timeout
        conversation_start_time = time.time()
        conversation_timeout = int(os.getenv("CONVERSATION_TIMEOUT", "300"))  # 5 minutes default
        
        # Use enhanced system prompt with tool guidance
        enhanced_system_prompt = self.get_enhanced_system_prompt(self.system_prompt)
        messages: List[ChatCompletionMessageParam] = [
            {"role": "system", "content": enhanced_system_prompt},
            {"role": "user", "content": first_input},
        ]
        print_user_input("user", first_input)
        iteration_count = 0
        task_completed = False
        task_failed = False
        session_length_exceeded = False
        conversation_timeout_exceeded = False
        
        # Conversation loop
        while not task_completed and not session_length_exceeded and not task_failed and not conversation_timeout_exceeded:
            # Check session length limit
            if self.check_session_length_limit(messages):
                session_length_exceeded = True
                print_warning(f"Session length limit exceeded. Stopping test run.")
                break
            
            # Check conversation timeout
            elapsed_time = time.time() - conversation_start_time
            if elapsed_time > conversation_timeout:
                conversation_timeout_exceeded = True
                print_warning(f"Conversation timeout exceeded ({elapsed_time:.1f}s > {conversation_timeout}s). Stopping test run.")
                break
            
            try:
                # Get LLM response with enhanced tools
                enhanced_tools = self.get_enhanced_openai_tools()

                if self.use_codex and self.codex_client and self.codex_context_id:
                    # Codex simplified path: run single-shot without embedding tools into system prompt
                    print(f"🔥 CODEX CLI DEBUG: Using Codex CLI (simplified) for single-shot execution")
                    try:
                        normal_system_prompt = self.system_prompt
                        user_message = next((msg["content"] for msg in messages if msg.get("role") == "user"), first_input)
                        conversation_messages = self.codex_client.run_system_prompt_with_task(
                            system_prompt=normal_system_prompt,
                            task_input=user_message,
                            context_id=self.codex_context_id,
                            max_session_length=self.max_session_length
                        )

                        # Replace messages with Codex conversation result
                        messages = conversation_messages
                        task_completed = True
                        break
                    except Exception as e:
                        print_error(f"🔥 CODEX CLI DEBUG: Error with Codex execution: {e}")
                        import traceback
                        print_error(f"🔥 CODEX CLI DEBUG: Traceback: {traceback.format_exc()}")
                        print_warning("Falling back to regular OpenAI client execution")
                        pass
                elif self.use_claude_code and self.claude_client and self.claude_context_id:
                    print(f"🔥 CLAUDE DEBUG: Using Claude Code (Anthropic) tool-use loop")
                    try:
                        # Do NOT embed tools into the system prompt for Claude CLI.
                        user_message = next((msg["content"] for msg in messages if msg.get("role") == "user"), first_input)
                        conversation_messages = self.claude_client.run_system_prompt_with_task(
                            system_prompt=self.system_prompt,
                            task_input=user_message,
                            tool_executor=self.get_tool_output,
                            context_id=self.claude_context_id,
                            max_session_length=self.max_session_length
                        )
                        messages = conversation_messages
                        task_completed = True
                        break
                    except Exception as e:
                        print_error(f"🔥 CLAUDE DEBUG: Error with Claude execution: {e}")
                        import traceback
                        print_error(f"🔥 CLAUDE DEBUG: Traceback: {traceback.format_exc()}")
                        print_warning("Falling back to regular OpenAI client execution")
                        pass
                else:
                    # Regular OpenAI client execution
                    extra_args = {}
                    if self.json_schema:
                        # Provide OpenAI response_format for structured JSON output
                        extra_args["response_format"] = self.json_schema
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=enhanced_tools,
                        tool_choice="auto",
                        temperature=temperature,
                        **extra_args
                    )

                    # Add LLM response to messages
                    messages.append(response.choices[0].message)
                    
                    # Check for refusal - if model refuses, terminate the conversation
                    if response.choices[0].message.refusal:
                        print_warning(f"Model refused to continue: {response.choices[0].message.refusal}")
                        task_failed = True
                        break
                    
                    # Check if tools were called
                    if response.choices[0].message.tool_calls:
                        # Process each tool call
                        for tool_call in response.choices[0].message.tool_calls:
                            tool_name = tool_call.function.name
                            tool_input = json.loads(tool_call.function.arguments)
                            print_tool_call(tool_name, tool_input)
                            
                            # Execute the tool
                            tool_output = self.get_tool_output(tool_name, tool_input)
                            
                            # Add tool output to messages
                            messages.append({
                                "tool_call_id": tool_call.id,
                                "role": "tool",
                                "name": tool_name,
                                "content": str(tool_output)
                            })
                            print_tool_output(str(tool_output))

                            # Check if task was marked complete/failed
                            if tool_name == "mark_chat_complete":
                                task_completed = True
                            elif tool_name == "mark_chat_failed":
                                task_failed = True
                        
                        # Continue the loop to let LLM respond to tool outputs unless task was marked complete/failed
                        if task_completed or task_failed:
                            break
                    
                    else:
                        # No tools called - just print the response
                        content_or_refusal = get_message_content_or_refusal(response.choices[0].message)
                        if content_or_refusal:
                            print_assistant_response(content_or_refusal)
                        # If a json_schema was requested, treat first response as completion
                        if self.json_schema:
                            task_completed = True
                            break
                        
                        # Check for heuristic completion if enabled
                        if getattr(self, 'chat_complete_tool', 'enable') == 'heuristic' and content_or_refusal:
                            if self._analyze_completion_heuristically(messages, first_input):
                                print(f"\n🔍 {Colors.GREEN}Heuristic analysis detected task completion.{Colors.END}")
                                task_completed = True
                                break
                
            except Exception as e:
                print_error(f"Error generating output: {e}")
                messages.append({"role": "assistant", "content": ""})
                break

        exit_code = 0
        if session_length_exceeded:
            exit_code = 1
        elif conversation_timeout_exceeded:
            final_elapsed_time = time.time() - conversation_start_time
            print_warning(f"Conversation timeout exceeded ({final_elapsed_time:.1f}s). Task not completed.")
            exit_code = 4
        elif task_failed:
            exit_code = 3
        elif not task_completed:
            print_warning("Task not completed within allowed iterations or session length.")
            exit_code = 2

        # No proxy log synthesis
        return messages, exit_code

    def run_single_test(self, _test, num_runs):
        # Handle both old and new test formats
        if "personas" in _test and isinstance(_test["personas"], dict):
            # New format: personas is a dict with description field
            persona = _test["personas"].get("description", "")
        else:
            # Old format: direct description field
            persona = _test.get("description", "")
        
        first_input = _test.get("first_input", None)
        init_state = _test.get("init_state", "")

        if not first_input:
            print_warning("Skipping test run: Missing First Input")
            return 

        # Only instantiate simulators for non-Codex path
        if not (self.use_codex and self.codex_client and self.codex_context_id):
            self.user = UserSimulator(persona=persona)

        provider, model, temperature = get_provider_and_model_from_env("test_runner")

        for var_name in ["provider", "model", "temperature"]:
            value = locals()[var_name]
            if isinstance(value, str) or isinstance(value, float):
                locals()[var_name] = [value]

        def ensure_list(x):
            return [x] if not isinstance(x, list) else x

        provider = ensure_list(provider)
        model = ensure_list(model)
        temperature = ensure_list(temperature)

        for p, m, t in zip(provider, model, temperature):
            print(f"\n{Colors.BOLD}{Colors.YELLOW}Running test on model: {m} (provider: {p}){Colors.END}")

            for _runs in range(num_runs):
                print(f"Running {_runs + 1}/{num_runs} for model: {m} (provider: {p})")

                # Use Codex client if enabled, otherwise use regular client
                if self.use_codex and self.codex_client and self.codex_context_id:
                    print(f"{Colors.CYAN}🤖 Using Codex as intermediary{Colors.END}")
                    # Seed simulator init state for the proxy MCP server
                    if init_state:
                        os.environ["CODEX_MCP_INIT_STATE"] = init_state
                    client = self.codex_client
                elif self.use_claude_code and self.claude_client and self.claude_context_id:
                    print(f"{Colors.CYAN}🤖 Using Claude Code as intermediary{Colors.END}")
                    if init_state:
                        os.environ["CLAUDE_MCP_INIT_STATE"] = init_state
                    client = self.claude_client
                else:
                    client = get_client(p)
                
                # Only set simulators for non-Codex path
                if not (self.use_codex and self.codex_client and self.codex_context_id):
                    self.user.reset_history()
                    self.sim = MCPSimulator(init_state=init_state)
                else:
                    self.user = None
                    self.sim = None

                try:
                    trace, exit_code = self._run_single_test(client, first_input, m, p, t)
                finally:
                    # Ensure per-run init state does not leak into subsequent runs
                    if self.use_codex and self.codex_client and self.codex_context_id:
                        os.environ.pop("CODEX_MCP_INIT_STATE", None)
                    if self.use_claude_code and self.claude_client and self.claude_context_id:
                        os.environ.pop("CLAUDE_MCP_INIT_STATE", None)

                test_metadata = {}
                if exit_code == 1:
                    print_warning(f"Session length exceeded for test")
                    test_metadata = {
                        "session_limit_terminated": True,
                        "session_limit_value": self.max_session_length,
                        "final_message_count": len(trace)
                    }
                trace_id = self.save_test_trace(_test, trace, p, m, t, test_metadata)
                print_subheader(f"📝 Trace Saved {self.artifact_dir_test}", 2)

    def run_tests(self):
        raise NotImplementedError(
            "Test execution is not included in this release. Use import_traces.py to import traces and evaluate only."
        )
        assert self.tests is not None, "Tests not generated"
        _tests = self.tests

        num_models = self.get_number_of_models()
        num_runs = self.max_num_runs if self.max_num_runs > 0 else 1  # Number of times each test must be run
        total_combinations = len(_tests) * num_models * num_runs
        
        print_header(f"Total test combinations to execute: {total_combinations}")
        print(f"{Colors.GRAY}Number of tests/first inputs: {len(_tests)}{Colors.END}")
        print(f"{Colors.GRAY}Number of models: {num_models}{Colors.END}")
        print(f"{Colors.GRAY}Number of runs per test: {num_runs}{Colors.END}")

        # Check if parallel execution is enabled
        num_workers = int(os.getenv('NUM_PARALLEL_TEST_RUNS', '1'))
        
        # Disable parallel execution if using Codex or Claude (they have shared state)
        if (self.use_codex and self.codex_client) or (self.use_claude_code and self.claude_client):
            if num_workers > 1:
                print_warning("Parallel test execution is not supported with Codex or Claude Code. Running sequentially.")
                num_workers = 1
        
        if num_workers > 1 and len(_tests) > 1:
            print(f"{Colors.CYAN}Running tests with {num_workers} parallel workers{Colors.END}")
            self._run_tests_parallel(_tests, num_runs, num_workers)
        else:
            # Sequential execution
            for _test in _tests:
                self.run_single_test(_test, num_runs)

        print_header(f"Test Execution Complete")
        print(f"{Colors.CYAN}Total tests executed: {total_combinations}{Colors.END}")
    
    def _run_tests_parallel(self, tests: List[Dict], num_runs: int, num_workers: int):
        """Run tests in parallel using ProcessPoolExecutor."""
        from concurrent.futures import ProcessPoolExecutor, as_completed
        
        # Prepare arguments for parallel execution
        worker_args = []
        for test in tests:
            worker_args.append((
                test,
                self.system_prompt,
                self.openai_tools,
                None,  # call_mcp_tool cannot be pickled, set to None
                self.artifact_dir_test,
                num_runs,
                self.mode,
                self.user_input_mode,
                self.enable_failure_tool,
                self.max_session_length,
                self.json_schema,
                self.sample_name
            ))
        
        print(f"Submitting {len(tests)} tests to worker pool...")
        
        # Execute in parallel
        successful_tests = 0
        failed_tests = 0
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all jobs
            future_to_test = {
                executor.submit(_run_test_worker, *args): args[0]
                for args in worker_args
            }
            
            # Process results as they complete
            for future in tqdm(as_completed(future_to_test), total=len(tests), desc="Running tests"):
                test = future_to_test[future]
                try:
                    success, trace_ids, error_msg = future.result()
                    if success:
                        successful_tests += 1
                    else:
                        failed_tests += 1
                        if error_msg:
                            print_error(error_msg)
                except Exception as e:
                    failed_tests += 1
                    test_id = test.get('first_input', 'unknown')[:50]
                    print_error(f"Exception running test '{test_id}': {e}")
        
        print_success(f"Parallel test execution complete: {successful_tests} successful, {failed_tests} failed")