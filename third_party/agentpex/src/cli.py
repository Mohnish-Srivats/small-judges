#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import argparse
import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Callable
import uuid
import datetime
import json
import importlib.util as _importlib_util
import atexit
import subprocess
import hashlib

sys.path.insert(0, str(Path(__file__).parent))

from utils import create_artifact_directory, generate_friendly_id, print_header, print_success, print_error, print_warning
from test_gen import TestGenerator
from llm_health_check import run_llm_health_check
from test_generation.technique_manager import get_all_techniques
from test_gen import get_available_test_techniques, get_available_eval_techniques, get_available_analysis_techniques, get_available_augmentation_techniques, TECHNIQUE_REGISTRY

ENTITY_FILENAMES = {
    'tests_dynamic': 'tests.json',
    'test_result': 'test_run_{id}.json',
    'test_eval': 'test_eval_{id}.json',
}

class FlagRegistry:
    """Registry for managing and deduplicating technique flags."""
    
    def __init__(self):
        self.flags = {}  # dest -> flag_info
        self.env_mappings = {}  # dest -> env_var
        self.technique_sources = {}  # dest -> [technique_names]
    
    def register_flag(self, technique_name: str, flag_def: dict, env_var: str):
        """Register a flag from a technique, handling deduplication."""
        flag_def = flag_def.copy()  # Don't modify original
        flag_name = flag_def.get("name")
        if not flag_name:
            raise ValueError(f"Flag definition missing 'name' field: {flag_def}")
        
        dest = flag_def.get("dest") or flag_name.lstrip("-").replace("-", "_")
        
        # Check if this flag destination already exists
        if dest in self.flags:
            # Validate consistency with existing flag
            existing_flag = self.flags[dest]
            existing_env = self.env_mappings[dest]
            
            # Check environment variable consistency
            if existing_env != env_var:
                raise ValueError(
                    f"Flag conflict: '{flag_name}' from {technique_name} maps to env var '{env_var}', "
                    f"but same flag from {self.technique_sources[dest]} maps to '{existing_env}'. "
                    f"Multiple techniques using the same flag must map to the same environment variable."
                )
            
            # Check type consistency
            existing_type = existing_flag.get("type")
            new_type = flag_def.get("type")
            if existing_type != new_type and existing_type is not None and new_type is not None:
                raise ValueError(
                    f"Flag conflict: '{flag_name}' has inconsistent types between techniques. "
                    f"Existing: {existing_type}, New: {new_type}"
                )
            
            # Merge help text to show which techniques use this flag
            existing_help = existing_flag.get("help", "")
            new_help = flag_def.get("help", "")
            
            # Combine help texts, showing all techniques that use this flag
            combined_techniques = self.technique_sources[dest] + [technique_name]
            combined_help = self._merge_help_text(existing_help, new_help, combined_techniques)
            
            # Update the existing flag with merged information
            self.flags[dest]["help"] = combined_help
            self.technique_sources[dest].append(technique_name)
            
            print(f"Flag '{flag_name}' shared by techniques: {', '.join(combined_techniques)}")
            
        else:
            # New flag - register it
            flag_def["dest"] = dest
            # Store the complete flag definition including the name
            self.flags[dest] = flag_def
            self.env_mappings[dest] = env_var
            self.technique_sources[dest] = [technique_name]
            
            # Add technique info to help text
            if "help" in flag_def:
                flag_def["help"] += f" (used by {technique_name} technique)"
    
    def _merge_help_text(self, existing_help: str, new_help: str, techniques: list) -> str:
        """Merge help text from multiple techniques."""
        # Remove technique-specific suffixes from existing help
        base_help = existing_help
        if " (used by " in base_help:
            base_help = base_help.split(" (used by ")[0]
        
        # Use the more detailed help text if available
        if len(new_help) > len(base_help) and " (used by " not in new_help:
            base_help = new_help
        
        # Add combined technique info
        technique_list = ", ".join(techniques)
        return f"{base_help} (used by {technique_list} techniques)"
    
    def get_flags(self) -> dict:
        """Get all registered flags for adding to argparse."""
        return self.flags
    
    def get_env_mappings(self) -> dict:
        """Get flag destination to environment variable mappings."""
        return self.env_mappings

def add_technique_specific_flags(parser):
    """Add CLI flags for all available techniques dynamically with deduplication."""
    try:
        techniques = get_all_techniques()
        flag_registry = FlagRegistry()
        
        # Collect and register all flags from all techniques
        for technique_name, technique_class in techniques.items():
            cli_flags = technique_class.get_cli_flags()
            flag_to_env_mapping = technique_class.get_flag_to_env_mapping()
            
            for flag_def in cli_flags:
                flag_name = flag_def.get("name")
                if not flag_name:
                    print(f"Warning: Technique {technique_name} has flag without name: {flag_def}")
                    continue
                
                # Get destination name for env mapping lookup
                dest = flag_def.get("dest") or flag_name.lstrip("-").replace("-", "_")
                env_var = flag_to_env_mapping.get(dest)
                
                if not env_var:
                    print(f"Warning: Technique {technique_name} flag '{flag_name}' has no env mapping")
                    continue
                
                # Register the flag
                flag_registry.register_flag(technique_name, flag_def, env_var)
        
        # Add all deduplicated flags to parser
        for dest, flag_def in flag_registry.get_flags().items():
            flag_def_copy = flag_def.copy()  # Don't modify the registry
            flag_name = flag_def_copy.pop("name")
            parser.add_argument(flag_name, **flag_def_copy)
        
        # Store the registry for later use in env variable setting
        parser._technique_flag_registry = flag_registry
        
    except Exception as e:
        print(f"Warning: Could not load technique-specific flags: {e}")
        import traceback
        traceback.print_exc()

def set_technique_env_variables(args):
    """Set environment variables from technique-specific CLI flags using the flag registry."""
    try:
        # Handle new technique category flags
        _set_technique_category_env_vars(args)
        
        # Get the flag registry from the parser
        if not hasattr(args, '_technique_flag_registry'):
            # Fallback to old behavior if registry not available
            techniques = get_all_techniques()
            combined_mapping = {}
            for technique_name, technique_class in techniques.items():
                technique_mapping = technique_class.get_flag_to_env_mapping()
                combined_mapping.update(technique_mapping)
        else:
            combined_mapping = args._technique_flag_registry.get_env_mappings()
        
        # Set environment variables if CLI flags are provided
        for flag_dest, env_var in combined_mapping.items():
            if hasattr(args, flag_dest):
                flag_value = getattr(args, flag_dest)
                if flag_value is not None:
                    os.environ[env_var] = str(flag_value)
                    print(f"Set {env_var}={flag_value} from --{flag_dest.replace('_', '-')}")
                    
    except Exception as e:
        print(f"Warning: Could not set technique environment variables: {e}")
        import traceback
        traceback.print_exc()

def _set_technique_category_env_vars(args):
    """Set environment variables for technique category filters."""
    # Handle test techniques
    if hasattr(args, 'test_techniques') and args.test_techniques is not None:
        if 'all' in args.test_techniques:
            os.environ['TEST_TECHNIQUES_FILTER'] = ""  # Empty means all
        else:
            os.environ['TEST_TECHNIQUES_FILTER'] = ",".join(args.test_techniques)
        print(f"Set TEST_TECHNIQUES_FILTER from --test-techniques")
    
    # Handle analysis techniques (includes both analysis and augmentation)
    if hasattr(args, 'analysis_techniques') and args.analysis_techniques is not None:
        if 'all' in args.analysis_techniques:
            os.environ['ANALYSIS_TECHNIQUES_FILTER'] = ""  # Empty means all
        else:
            os.environ['ANALYSIS_TECHNIQUES_FILTER'] = ",".join(args.analysis_techniques)
        print(f"Set ANALYSIS_TECHNIQUES_FILTER from --analysis-techniques")
    
    # Handle eval techniques
    if hasattr(args, 'eval_techniques') and args.eval_techniques is not None:
        if 'all' in args.eval_techniques:
            os.environ['EVAL_TECHNIQUES_FILTER'] = ""  # Empty means all
        else:
            os.environ['EVAL_TECHNIQUES_FILTER'] = ",".join(args.eval_techniques)
        print(f"Set EVAL_TECHNIQUES_FILTER from --eval-techniques")
    
    # Handle task level
    if hasattr(args, 'task_level') and args.task_level is not None:
        os.environ['TASK_LEVEL'] = args.task_level
        print(f"Set TASK_LEVEL={args.task_level} from --task-level")

def generate_techniques_listing():
    """Generate a formatted listing of all available techniques with descriptions."""
    try:
        # Get technique categories
        test_techniques = get_available_test_techniques()
        analysis_techniques = get_available_analysis_techniques()
        augmentation_techniques = get_available_augmentation_techniques()
        eval_techniques = get_available_eval_techniques()
        
        def extract_description(technique_class):
            """Extract description from technique class docstring."""
            docstring = technique_class.__doc__ or ""
            lines = docstring.strip().split('\n')
            
            # Look for the first substantial line as description
            for line in lines:
                line = line.strip()
                if line and not line.startswith('"""') and len(line) > 10:
                    # Limit to reasonable length for CLI display
                    if len(line) > 80:
                        line = line[:77] + "..."
                    return line
            
            # Fallback to class name
            return f"{technique_class.__name__} technique"
        
        def format_technique_section(title, techniques):
            """Format a section of techniques."""
            if not techniques:
                return ""
            
            lines = [f"  {title}:"]
            for technique_name in sorted(techniques):
                if technique_name in TECHNIQUE_REGISTRY:
                    technique_class = TECHNIQUE_REGISTRY[technique_name]
                    description = extract_description(technique_class)
                    lines.append(f"    {technique_name:<18} {description}")
            lines.append("")  # Empty line after section
            return "\n".join(lines)
        
        # Build the complete listing
        listing_lines = [
            "",
            "Available Techniques:",
            "=" * 50,
        ]
        
        # Add each category
        listing_lines.append(format_technique_section("Test Generation", test_techniques))
        listing_lines.append(format_technique_section("Analysis", analysis_techniques))
        listing_lines.append(format_technique_section("Augmentation", augmentation_techniques))
        listing_lines.append(format_technique_section("Evaluation", eval_techniques))
        
        listing_lines.extend([
            "Usage:",
            "  --test-techniques <names>      Select specific test generation techniques",
            "  --analysis-techniques <names>  Select specific analysis techniques", 
            "  --eval-techniques <names>      Select specific evaluation techniques",
            "  Use 'all' to include all techniques in a category (default behavior)",
            ""
        ])
        
        return "\n".join(listing_lines)
        
    except Exception as e:
        # Fallback if technique listing fails
        return f"\nNote: Could not load technique listing: {e}\n"

# --- Argument Parsing ---
def parse_args():
    # Generate techniques listing for help message
    techniques_listing = generate_techniques_listing()
    
    # Combine description with techniques listing
    full_description = "MCP AgentPex CLI - Entity-based pipeline for agent testing" + techniques_listing
    
    parser = argparse.ArgumentParser(
        description=full_description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --sample bank  --gen-eval --max-persona=0 --max-session-length 40 --test-technique intent --eval-technique intent_eval  aggregation_eval
        """
    )
    # Root override arguments (set env vars for rest of process)
    parser.add_argument('--samples-dir', type=str, required=False,
                        help='Override root directory containing samples (sets AGENTPEX_SAMPLES_DIR env var)')
    parser.add_argument('--artifacts-dir', type=str, required=False,
                        help='Override root directory for artifacts output (sets AGENTPEX_ARTIFACTS_DIR env var)')

    # Sample selection and composition
    parser.add_argument('--sample', type=str, required=False, help='Sample name (alias for: --agent <sample> --mcp <sample>)')
    parser.add_argument('--agent', type=str, required=False, help='Agent sample to use ONLY for system_prompt')
    parser.add_argument('--provide-system-prompt', type=str, required=False, help='Use system prompt from this file instead of agent sample')
    parser.add_argument('--mcp', type=str, nargs='*', required=False, help='One or more MCP samples to source tools from (merged)')
    parser.add_argument('--filter', type=str, nargs='*', required=False, help='Allow-list of tool names from merged MCP tools (default: all)')
    parser.add_argument('--skip-sample', action='store_true', help='Skip sample requirement and use artifact directories directly (for imported traces)')
    parser.add_argument('--mode', choices=['controlled', 'simulator', 'actual'], default='controlled', help='Testing mode (default: controlled)')
    parser.add_argument('--user-input-mode', choices=['simulator', 'human', 'disable'], default='simulator', help='How to handle user clarifications: simulator (auto), human (manual input), or disable (no ask_user tool). Default: simulator')
    parser.add_argument('--codex', action='store_true', help='Use Codex as intermediary instead of direct model calls')
    parser.add_argument('--claude-code', action='store_true', help='Use Claude Code (Anthropic) as intermediary with tool use')
    parser.add_argument('--enable-failure-tool', action='store_true', default=False, help='Enable a failure/exit tool (mark_chat_failed) the model can call when it cannot complete the task due to limitations or unresolvable missing information')
    parser.add_argument('--chat-complete-tool', choices=['enable', 'disable', 'heuristic'], default='enable', help='Control whether to instruct the agent to call mark_chat_complete tool when finished. Options: enable (provide tool), disable (no tool), heuristic (analyze responses for completion). Default: enable')
    
    # Test generation technique selection - granular control
    parser.add_argument('--test-techniques', type=str, nargs='*',
                       help='Specify which test generation techniques to use. Use "all" for all techniques or list specific ones (e.g., --test-techniques intent forbidden_trace). Default: all')
    
    parser.add_argument('--analysis-techniques', type=str, nargs='*',
                       help='Specify which analysis and augmentation techniques to use. Use "all" for all techniques or list specific ones. Default: all')
    
    parser.add_argument('--eval-techniques', type=str, nargs='*',
                       help='Specify which evaluation techniques to use. Use "all" for all techniques or list specific ones. Default: all')

    # Task complexity level
    parser.add_argument('--task-level', choices=['simple'], 
                       help='Control task complexity level. "simple" generates single-task requests with minimal document context')

    # Tests
    tests_group = parser.add_mutually_exclusive_group()
    tests_group.add_argument('--gen-tests', action='store_true', help='Generate tests (creates new id unless --output-tests is given)')
    tests_group.add_argument('--input-tests', type=str, help='Use existing tests by id')
    tests_group.add_argument('--output-tests', type=str, help='Output tests to this id (used with --gen-tests)')

    # Test Results
    test_result_group = parser.add_mutually_exclusive_group()
    test_result_group.add_argument('--gen-test-result', action='store_true', help='Generate test results (creates new id unless --output-test-result is given)')
    test_result_group.add_argument('--input-test-result', type=str, help='Use existing test results by id')
    test_result_group.add_argument('--output-test-result', type=str, help='Output test results to this id (used with --gen-test-result)')

    # Eval
    eval_group = parser.add_mutually_exclusive_group()
    eval_group.add_argument('--gen-eval', action='store_true', help='Generate eval results (creates new id unless --output-eval is given)')
    eval_group.add_argument('--input-eval', type=str, help='Use existing eval results by id')
    eval_group.add_argument('--output-eval', type=str, help='Output eval results to this id (used with --gen-eval)')

    # Generation limits
    parser.add_argument('--max-tests', type=int, help='Maximum number of first inputs/tests to generate in dynamic mode (overrides MAX_NUM_TESTS env var)')
    parser.add_argument('--max-runs', type=int, help='Maximum number of times each test must be run (overrides MAX_NUM_RUNS env var)')
    parser.add_argument('--max-session-length', type=int, help='Maximum number of messages allowed in a single test run session (overrides MAX_SESSION_LENGTH env var)', default=20)
    parser.add_argument('--num-parallel-evals', type=int, default=1, help='Number of parallel workers for evaluation (default: 1, sequential)')
    parser.add_argument('--num-parallel-test-runs', type=int, default=1, help='Number of parallel workers for test execution (default: 1, sequential)')


    # Add technique-specific flags dynamically
    add_technique_specific_flags(parser)

    args = parser.parse_args()
    
    # Transfer the flag registry from parser to args for later use
    if hasattr(parser, '_technique_flag_registry'):
        args._technique_flag_registry = parser._technique_flag_registry
    
    return args

def _load_system_prompt_from_file(prompt_file: str) -> str:
    """Load system prompt from a file using various format patterns."""
    import re
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract system prompt from various possible formats
        patterns = [
            r'SYSTEM_PROMPT\s*=\s*r?"""(.*?)"""',     # SYSTEM_PROMPT = """...""" or r"""...""" 
            r'system_prompt\s*=\s*r?"""(.*?)"""',     # system_prompt = """...""" or r"""..."""
            r'SYSTEM_PROMPT\s*=\s*r?"(.*?)"',         # SYSTEM_PROMPT = "..." or r"..."
            r'system_prompt\s*=\s*r?"(.*?)"',         # system_prompt = "..." or r"..."
            r'SYSTEM_PROMPT\s*=\s*r?\'(.*?)\'',       # SYSTEM_PROMPT = '...' or r'...'
            r'system_prompt\s*=\s*r?\'(.*?)\'',       # system_prompt = '...' or r'...'
        ]
        
        extracted_prompt = None
        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL)
            if match:
                extracted_prompt = match.group(1).strip()
                if len(extracted_prompt) > 50:  # Ensure we got a substantial prompt
                    break
        
        if not extracted_prompt or len(extracted_prompt) < 50:
            # Try to extract any triple-quoted strings as fallback
            triple_quote_matches = re.findall(r'"""(.*?)"""', content, re.DOTALL)
            if triple_quote_matches:
                non_comment_matches = [m.strip() for m in triple_quote_matches 
                                     if not m.strip().startswith('#') and len(m.strip()) > 50]
                if non_comment_matches:
                    extracted_prompt = max(non_comment_matches, key=len)
                else:
                    extracted_prompt = max(triple_quote_matches, key=len).strip()
        
        if not extracted_prompt:
            raise ValueError("Could not find system prompt in the file")
        
        return extracted_prompt
        
    except Exception as e:
        raise ValueError(f"Error loading system prompt from {prompt_file}: {e}")

def _load_prompt_module(sample_name: str):
    """Dynamically import samples/<sample_name>/prompt.py and return the module.

    Also inject the sample-local mcp_server.py into sys.modules['mcp_server']
    during import to avoid cross-sample name collisions.
    """
    import importlib.util
    from pathlib import Path as _Path
    # Allow overriding samples root via env var (PEX_SAMPLES_DIR)
    samples_root_env = os.getenv('PEX_SAMPLES_DIR')
    if samples_root_env:
        base_samples_root = _Path(samples_root_env).expanduser()
    else:
        base_samples_root = _Path(__file__).parent.parent / 'samples'
    sample_dir = base_samples_root / sample_name
    prompt_path = sample_dir / 'prompt.py'
    if not prompt_path.exists():
        raise FileNotFoundError(f"prompt.py not found for sample '{sample_name}' at {prompt_path}")
    sys.path.insert(0, str(sample_dir))

    # Prepare to inject local mcp_server for this sample
    prev_server = sys.modules.get('mcp_server')
    prev_api = sys.modules.get('api')
    mcp_server_path = sample_dir / 'mcp_server.py'
    api_path = sample_dir / 'api.py'
    injected = False
    try:
        # Inject local api first (if present)
        if api_path.exists():
            api_spec = importlib.util.spec_from_file_location(f"{sample_name}.api", str(api_path))
            api_mod = importlib.util.module_from_spec(api_spec)
            sys.modules[f"{sample_name}.api"] = api_mod
            sys.modules['api'] = api_mod
            assert api_spec and api_spec.loader
            api_spec.loader.exec_module(api_mod)
            injected = True
        if mcp_server_path.exists():
            srv_spec = importlib.util.spec_from_file_location(f"{sample_name}.mcp_server", str(mcp_server_path))
            srv_mod = importlib.util.module_from_spec(srv_spec)
            sys.modules[f"{sample_name}.mcp_server"] = srv_mod
            sys.modules['mcp_server'] = srv_mod  # inject under common name for prompt imports
            assert srv_spec and srv_spec.loader
            srv_spec.loader.exec_module(srv_mod)
            injected = True
    except Exception as e:
        print_warning(f"Warning: failed to load local mcp_server for sample '{sample_name}': {e}")

    # Load prompt module
    spec = importlib.util.spec_from_file_location(f"{sample_name}.prompt", str(prompt_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{sample_name}.prompt"] = module
    assert spec and spec.loader
    try:
        spec.loader.exec_module(module)
    finally:
        # Restore previous global mcp_server to avoid side-effects
        if injected:
            # Restore mcp_server
            if prev_server is None:
                try:
                    del sys.modules['mcp_server']
                except Exception:
                    pass
            else:
                sys.modules['mcp_server'] = prev_server
            # Restore api
            if prev_api is None:
                try:
                    del sys.modules['api']
                except Exception:
                    pass
            else:
                sys.modules['api'] = prev_api
    return module

def _extract_tools_list(tools_obj) -> List[Dict]:
    """Normalize tools from various formats into a list[dict] of MCP tool defs."""
    if tools_obj is None:
        return []
    if isinstance(tools_obj, dict) and tools_obj.get('jsonrpc') and tools_obj.get('result'):
        return list(tools_obj.get('result', {}).get('tools', []) or [])
    if isinstance(tools_obj, dict) and 'tools' in tools_obj:
        return list(tools_obj['tools'] or [])
    if isinstance(tools_obj, list):
        return list(tools_obj)
    # Unknown format; best effort
    return []

def _merge_tools(mcp_tools_objs: List[Dict], allowed: Optional[List[str]] = None) -> Dict:
    """Merge multiple MCP tools JSONs into a single JSON-RPC style object.

    - Deduplicate by tool 'name' (first occurrence wins)
    - Optionally filter by allowed tool names
    Returns {"jsonrpc":"2.0","id":1,"result":{"tools":[...]}} to match existing codepaths.
    """
    merged: List[Dict] = []
    seen = set()
    allowed_set = set(a.lower() for a in allowed) if allowed else None
    for obj in mcp_tools_objs:
        for tool in _extract_tools_list(obj):
            name = tool.get('name') or getattr(tool, 'name', None)
            if not name:
                continue
            lname = str(name).lower()
            if allowed_set is not None and lname not in allowed_set:
                continue
            if lname in seen:
                continue
            seen.add(lname)
            merged.append(tool)
    # Debug visibility of merged tool names
    try:
        names = []
        for t in merged:
            if isinstance(t, dict):
                n = t.get('name')
            else:
                n = getattr(t, 'name', None)
            if n:
                names.append(str(n))
        if allowed_set is not None:
            print_header(f"Merged tools after filter ({len(names)}): {', '.join(names)}")
        else:
            print_header(f"Merged tools ({len(names)}): {', '.join(names)}")
    except Exception:
        pass
    return {"jsonrpc": "2.0", "id": 1, "result": {"tools": merged}}

def _compose_artifact_sample_name(agent_name: str, mcp_names: List[str], filter_list: Optional[List[str]]) -> str:
    """Create artifacts category name like agent-mcp-mcp[-hash]. Dedup agent from MCP list.
    Hash is stable and derived from sorted filter names (case-insensitive).
    """
    # Deduplicate while preserving order
    ordered = []
    seen = set()
    for n in [agent_name] + mcp_names:
        if n == agent_name and len(ordered) > 0 and ordered[0] == agent_name:
            # already added as first
            continue
        if n not in seen:
            ordered.append(n)
            seen.add(n)
    # If first element equals next(s) due to user including agent in mcps, do not repeat
    parts = [agent_name]
    # dedup MCP names preserving order, skip if equal to agent
    seen_mcp = set([agent_name])
    for n in mcp_names:
        if n in seen_mcp:
            continue
        seen_mcp.add(n)
        parts.append(n)
    # If user provided only agent and no MCPs, treat MCPs as [agent]
    if len(mcp_names) == 0:
        parts = [agent_name]
    base = "-".join(parts)
    if filter_list:
        # Stable hash of sorted, lowercased names
        normalized = ",".join(sorted([s.strip().lower() for s in filter_list if s and s.strip()]))
        digest = hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:8]
        base = f"{base}-{digest}"
    return base

# --- Path/ID Helpers ---
def get_id(args, entity):
    # Priority: output-*, input-*, gen-* (new id)
    if getattr(args, f'output_{entity}', None):
        return getattr(args, f'output_{entity}')
    if getattr(args, f'input_{entity}', None):
        input_value = getattr(args, f'input_{entity}')
        # If input_value is a path, extract the directory name (artifact ID)
        if '/' in input_value:
            path = Path(input_value)
            # Extract the artifact ID from the path structure: .../sample/artifact_id/filename
            if path.is_absolute() and len(path.parts) >= 2:
                # Find the artifact ID (should be the parent of the filename)
                return path.parent.name
        return input_value
    if getattr(args, f'gen_{entity}', False):
        return generate_friendly_id()
    return None

def get_artifact_path(sample, id, entity):
    artifacts_root_env = os.getenv('AGENTPEX_ARTIFACTS_DIR')
    if artifacts_root_env:
        artifacts_root = Path(artifacts_root_env).expanduser()
    else:
        artifacts_root = Path(__file__).parent.parent / 'artifacts'
    base = artifacts_root / sample / id
    if entity == 'tests':
        fname = ENTITY_FILENAMES[f'tests']
    elif entity == 'test_result':
        fname = ENTITY_FILENAMES['test_result'].format(id=id)
    elif entity == 'test_eval':
        fname = ENTITY_FILENAMES['test_eval'].format(id=id)
    else:
        fname = ENTITY_FILENAMES[entity]
    return base / fname

# --- Pipeline Management Functions ---

def get_generation_entities(args):
    """Get list of entities to generate based on CLI flags."""
    entities = []
    
    if args.gen_tests:
        entities.append('tests')
    if args.gen_test_result:
        entities.append('test_result')
    if args.gen_eval:
        entities.append('eval')
    
    return entities

def get_shared_pipeline_id(args, entities):
    """Get shared ID for pipeline when multiple generation flags are used."""
    # Check if any output-* flags provide a specific ID
    for entity in entities:
        output_id = getattr(args, f'output_{entity}', None)
        if output_id:
            return output_id
    
    # Check if any input-* flags provide a specific ID
    for entity in entities:
        input_id = getattr(args, f'input_{entity}', None)
        if input_id:
            # Extract ID from path if needed
            if '/' in input_id:
                path = Path(input_id)
                if path.is_absolute() and len(path.parts) >= 2:
                    return path.parent.name
            return input_id
    
    # Generate new friendly ID for the entire pipeline
    return generate_friendly_id()

def run_eval_only(args, sample):
    """Run evaluation only using TestGenerator (no PipelineManager). Used for --input-test-result ID --gen-eval."""
    raw_input = getattr(args, 'input_test_result', None)
    if not raw_input:
        print_error("Eval-only mode requires --input-test-result.")
        return False
    input_tr_id = get_id(args, 'test_result')
    eval_id = get_id(args, 'eval')
    artifacts_root = Path(os.getenv('AGENTPEX_ARTIFACTS_DIR', str(Path(__file__).parent.parent / 'artifacts'))).expanduser()
    # Resolve test-result directory: explicit path, or sample/id, or flat id (import_traces uses artifacts/<id>/)
    if '/' in raw_input:
        path = Path(raw_input).expanduser().resolve()
        if path.is_file():
            path = path.parent
        artifact_dir_test = str(path)
    else:
        candidate = artifacts_root / sample / input_tr_id
        if candidate.exists():
            artifact_dir_test = str(candidate)
        else:
            flat = artifacts_root / input_tr_id
            if flat.exists():
                artifact_dir_test = str(flat)
            else:
                artifact_dir_test = str(candidate)
    artifact_dir_eval = str(create_artifact_directory(sample, eval_id))
    print_header(f"Eval-only: test_result={input_tr_id} → eval={eval_id}")
    tg = TestGenerator(
        system_prompt="",
        openai_tools=[],
        call_mcp_tool=None,
        sample_name=sample,
        artifact_dir_test=artifact_dir_test,
        artifact_dir_eval=artifact_dir_eval,
        mode=getattr(args, 'mode', 'controlled'),
        user_input_mode=getattr(args, 'user_input_mode', 'simulator'),
    )
    tg._load_existing_test_traces()
    if not tg.test_traces:
        print_error("No test traces found to evaluate.")
        return False
    tg.evaluate_all_traces()
    return True


def execute_pipeline_mode(args, agent, sample, mode):
    """Execute pipeline using PipelineManager for multiple generation flags."""
    entities_to_generate = get_generation_entities(args)

    # Eval-only with existing test result: use TestGenerator directly (no PipelineManager in this release).
    if (entities_to_generate == ['eval'] and getattr(args, 'input_test_result', None)):
        return run_eval_only(args, sample)

    # If user asked to generate eval only, implicitly add test_result so the
    # pipeline can run from tests -> test_result -> eval. This enables
    # `--input-tests <id> --gen-eval` to work without explicitly asking for
    # test_result generation.
    if ('eval' in entities_to_generate
        and 'test_result' not in entities_to_generate
        and not getattr(args, 'input_test_result', None)):
        entities_to_generate.append('test_result')
    # Compute per-entity IDs based on input/output/gen flags
    id_map = {entity: get_id(args, entity) for entity in entities_to_generate}

    # Ensure implicit test_result shares the same ID as eval if one wasn't
    # explicitly provided. This keeps artifacts co-located and dependencies
    # straightforward.
    if 'eval' in entities_to_generate and 'test_result' in entities_to_generate:
        if not id_map.get('test_result'):
            id_map['test_result'] = id_map.get('eval') or generate_friendly_id()
    pretty = ", ".join([f"{e}:{i}" for e, i in id_map.items()]) if id_map else "none"
    print_header(f"Using PIPELINE MODE with IDs → {pretty}")
    
    # Full pipeline (tests / test_result generation) not included in this release.
    raise SystemExit(
        "Pipeline and test generation are not included in this release. "
        "Use import_traces.py to import traces; use --input-test-result <id> --gen-eval to evaluate."
    )
    # Create pipeline manager
    if args.skip_sample:
        # For imported traces, use a dummy sample name
        pipeline_sample = "imported"
    else:
        pipeline_sample = sample
    pipeline_manager = PipelineManager(pipeline_sample, use_codex=args.codex, use_claude_code=getattr(args, 'claude_code', False))
    pipeline_manager.mode = mode
    # Propagate user input mode to pipeline manager so TestGenerator can honor it
    if hasattr(args, 'user_input_mode'):
        pipeline_manager.user_input_mode = args.user_input_mode
    # Propagate failure tool enablement
    if getattr(args, 'enable_failure_tool', False):
        pipeline_manager.enable_failure_tool = True
    
    # Set techniques if specified
    if hasattr(args, 'test_techniques') and args.test_techniques:
        pipeline_manager.techniques = args.test_techniques
        print(f"Configured techniques: {args.test_techniques}")
    elif hasattr(args, 'techniques') and args.techniques:
        pipeline_manager.techniques = args.techniques
        print(f"Configured techniques: {args.techniques}")
    
    # Register entities based on generation flags (excluding state_machine since we handled it above)
    entity_type_map = {
        'tests': EntityType.TESTS,
        'test_result': EntityType.TEST_RESULT,
        'eval': EntityType.TEST_EVAL
    }
    
    # Normalize a provided ID or path to an artifact ID
    def _normalize_id(maybe_id: Optional[str]) -> Optional[str]:
        if not maybe_id:
            return None
        from pathlib import Path as _Path
        if '/' in maybe_id:
            p = _Path(maybe_id)
            if p.is_absolute() and len(p.parts) >= 2:
                return p.parent.name
        return maybe_id

    for entity in entities_to_generate:
        entity_type = entity_type_map[entity]
        target_id = id_map[entity]
        
        # Check if specific output/input mode for this entity
        output_mode = getattr(args, f'output_{entity}', None) is not None or getattr(args, f'gen_{entity}', False)
        input_mode = getattr(args, f'input_{entity}', None) is not None

        # Generic dependency overrides
        if entity_type == EntityType.TEST_RESULT:
            # tests -> test_result
            dep_tests_id = _normalize_id(getattr(args, 'input_tests', None)) or id_map.get('tests')
            if dep_tests_id:
                pipeline_manager.set_dependency_override(EntityType.TEST_RESULT, target_id, EntityType.TESTS, dep_tests_id)
        elif entity_type == EntityType.TEST_EVAL:
            # test_result -> eval
            dep_tr_id = _normalize_id(getattr(args, 'input_test_result', None)) or id_map.get('test_result') or target_id
            if dep_tr_id:
                pipeline_manager.set_dependency_override(EntityType.TEST_EVAL, target_id, EntityType.TEST_RESULT, dep_tr_id)
        
        pipeline_manager.register_entity(
            entity_type, 
            target_id, 
            input_mode=input_mode,
            output_mode=output_mode
        )
    
    # Execute the pipeline for all registered target IDs
    target_ids = list({id_map[e] for e in entities_to_generate})
    success = pipeline_manager.execute_pipeline(target_ids, agent)
    
    if success:
        print_success(f"Pipeline execution completed successfully for IDs: {', '.join(target_ids)}")
        print(pipeline_manager.get_summary())
    else:
        print_error("Pipeline execution failed")
        return False
    
    return True

# --- Main CLI Logic ---
def main():
    import signal
    import sys
    
    def timeout_handler(signum, frame):
        print(f"\n❌ Process terminated by external timeout (signal {signum})")
        print("💡 Consider increasing timeout or setting CONVERSATION_TIMEOUT environment variable")
        sys.exit(124)
    
    signal.signal(signal.SIGTERM, timeout_handler)
    signal.signal(signal.SIGINT, timeout_handler)
    
    args = parse_args()
    # Apply root directory overrides early so downstream utilities pick them up
    if getattr(args, 'samples_dir', None):
        os.environ['AGENTPEX_SAMPLES_DIR'] = os.path.abspath(os.path.expanduser(args.samples_dir))
        print_header(f"Using custom samples dir: {os.environ['AGENTPEX_SAMPLES_DIR']}")
    if getattr(args, 'artifacts_dir', None):
        os.environ['AGENTPEX_ARTIFACTS_DIR'] = os.path.abspath(os.path.expanduser(args.artifacts_dir))
        print_header(f"Using custom artifacts dir: {os.environ['AGENTPEX_ARTIFACTS_DIR']}")
    
    # Set CHAT_COMPLETE_TOOL environment variable from CLI arg
    if getattr(args, 'chat_complete_tool', None):
        os.environ['CHAT_COMPLETE_TOOL'] = args.chat_complete_tool
    # Resolve agent/mcp/filter against legacy --sample
    agent_sample = args.agent
    mcp_samples: List[str] = args.mcp or []
    filter_tools: Optional[List[str]] = args.filter if args.filter else None

    if args.sample:
        if not agent_sample:
            agent_sample = args.sample
        if not mcp_samples:
            mcp_samples = [args.sample]

    # Fallbacks for under-specification
    if not agent_sample and mcp_samples:
        # Use first MCP as agent if agent missing
        agent_sample = mcp_samples[0]
    if agent_sample and not mcp_samples:
        mcp_samples = [agent_sample]
    if not agent_sample and not args.skip_sample:
        print_error("No sample specified. Provide --sample or --agent/--mcp, or use --skip-sample for imported traces")
        sys.exit(2)

    # Compose artifacts category name
    if args.skip_sample:
        # Use a dummy sample name for imported traces
        composed_sample = "imported"
    else:
        composed_sample = _compose_artifact_sample_name(agent_sample, mcp_samples, filter_tools)
    mode = args.mode
    
    # Run LLM health check before any LLM-dependent operations
    print_header("Pre-flight Health Check")
    health_check_success = run_llm_health_check()
    if not health_check_success:
        print_error("Health check failed. Exiting.")
        sys.exit(1)
    
    # Set environment variables from CLI arguments if provided
    if args.max_tests is not None:
        os.environ['MAX_NUM_TESTS'] = str(args.max_tests)
    if args.max_runs is not None:
        os.environ['MAX_NUM_RUNS'] = str(args.max_runs)
    if args.max_session_length is not None:
        os.environ['MAX_SESSION_LENGTH'] = str(args.max_session_length)
    if args.num_parallel_evals is not None:
        os.environ['NUM_PARALLEL_EVALS'] = str(args.num_parallel_evals)
    if args.num_parallel_test_runs is not None:
        os.environ['NUM_PARALLEL_TEST_RUNS'] = str(args.num_parallel_test_runs)
    
    # Set environment variables from technique-specific CLI flags
    set_technique_env_variables(args)
    
    # Print mode information
    print_header(f"Running in {mode.upper()} mode")
    
    # If using Codex, propagate MCP composition context via env so the Codex client can wire servers
    if getattr(args, 'codex', False):
        try:
            if mcp_samples:
                os.environ['CODEX_MCP_SAMPLE'] = ",".join(mcp_samples)
            elif agent_sample:
                os.environ['CODEX_MCP_SAMPLE'] = agent_sample
            if filter_tools:
                os.environ['CODEX_MCP_TOOL_FILTER'] = ",".join(filter_tools)
        except Exception:
            pass

    # If using Claude Code, ensure MCP + permissions are set up for a relevant sample
    if getattr(args, 'claude_code', False):
        # Prefer the first MCP sample; fallback to agent
        os.environ['CLAUDE_MCP_SAMPLE'] = (mcp_samples[0] if mcp_samples else agent_sample)

        # Start the HTTP proxy in the background (no log parsing, just availability)
        def _start_claude_proxy_server():
            try:
                server_path = Path(__file__).parent / 'claude_proxy_server.py'
                port = os.getenv("CLAUDE_PROXY_PORT", "8000")
                env = os.environ.copy()
                # Keep warmup probes disabled unless explicitly overridden
                env.setdefault("CLAUDE_PROXY_DISABLE_WARMUP", "true")
                cmd = [sys.executable, str(server_path), "--port", str(port)]
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(Path(__file__).parent.parent),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                # Ensure the server is terminated on process exit
                def _cleanup():
                    try:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except Exception:
                                proc.kill()
                    except Exception:
                        pass
                atexit.register(_cleanup)
                return proc
            except Exception as e:
                print(f"Warning: Failed to start Claude proxy server: {e}")
                return None

        def _ensure_mcp_and_permissions():
            """Run setup script with --force and all MCP samples; pass tool filter to MCP servers."""
            try:
                scripts_path = Path(__file__).parent.parent / 'scripts' / 'setup_mcp_and_permissions.py'
                args_list = [sys.executable, str(scripts_path), "--force"]
                if mcp_samples:
                    args_list += ["--samples", ",".join(mcp_samples)]
                else:
                    # Fallback to agent sample
                    args_list += ["--samples", agent_sample]
                # Provide tool filter to setup via env
                env = os.environ.copy()
                if filter_tools:
                    env["CLAUDE_MCP_TOOL_FILTER_INPUT"] = ",".join(filter_tools)
                subprocess.run(args_list, check=False, env=env)
            except Exception as e:
                print(f"Warning: Failed to set up Claude Code MCP/permissions: {e}")

        _ensure_mcp_and_permissions()

        # Note: Do NOT pre-start stdio MCP servers; Claude CLI/Desktop will spawn from .mcp.json.
        # Starting stdio servers in the background without a client will just hang on stdin.
        _start_claude_proxy_server()

    if args.skip_sample:
        # Skip agent loading for imported traces
        print_header("Skipping agent loading (using --skip-sample)")
        agent = None
    else:
        # Load agent/system prompt - either from provided file or agent sample
        if args.provide_system_prompt:
            print_header(f"Loading custom system prompt from: {args.provide_system_prompt}")
            system_prompt = _load_system_prompt_from_file(args.provide_system_prompt)
            # Still need to load agent module for json_schema if using agent sample for tools
            agent_module = _load_prompt_module(agent_sample) if agent_sample else None
        else:
            # Load agent/system prompt from agent sample; merge tools from MCP samples
            agent_module = _load_prompt_module(agent_sample)
            system_prompt = getattr(agent_module, "system_prompt")

        # Prepare tool mergers
        mcp_tool_objs = []
        for s in mcp_samples:
            try:
                mod = _load_prompt_module(s)
                getter = getattr(mod, "get_tools_sync")
                mcp_tool_objs.append(getter())
            except Exception as e:
                print_warning(f"Skipping tools from sample '{s}': {e}")
                continue

        merged_tools_json = _merge_tools(mcp_tool_objs, allowed=filter_tools)

        def merged_get_tools_sync():
            return merged_tools_json

        call_mcp_tool = None  # Cross-sample tool execution not supported in merged mode

        # Load agent with composed prompt/tools and composite sample name
        if args.provide_system_prompt:
            print_header(f"Loading agent with custom prompt: {args.provide_system_prompt}, agent={agent_sample}, mcp={','.join(mcp_samples)}")
        else:
            print_header(f"Loading agent for: agent={agent_sample} mcp={','.join(mcp_samples)}")
        json_schema = getattr(agent_module, "json_schema", None) if agent_module else None
        # Prevent incompatible modes when json_schema enforced
        if json_schema and (getattr(args, 'codex', False) or getattr(args, 'claude_code', False)):
            print_error("json_schema response format is not supported with --codex or --claude-code modes. Remove those flags to use structured JSON schema output.")
            sys.exit(2)
        agent = None  # Agent/pipeline execution not in release; use import_traces + TestGenerator
        # Print first 10-20 words of the system prompt
        prompt_text = system_prompt[:200] if system_prompt else ""
        prompt_words = prompt_text.split()
        preview = ' '.join(prompt_words[:20]) + ("..." if len(prompt_words) > 20 else "")
        print(f"System prompt preview: {preview}\n")
    # --- Unified Pipeline Mode ---
    # Always use pipeline mode for consistent behavior and dependency management
    success = execute_pipeline_mode(args, agent, composed_sample, mode)
    if success:
        print_success("CLI execution completed successfully!")
    else:
        print_error("CLI execution failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
