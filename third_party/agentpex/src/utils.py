# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from openai import AzureOpenAI, OpenAI
import os, random
import sys
import time
import threading
from pathlib import Path
from typing import Optional, List, Tuple, Union, Dict, Any
from dotenv import load_dotenv
import re
import json
from contextlib import contextmanager

load_dotenv()

# ANSI color codes for better output formatting
class Colors:
    HEADER = '\033[95m'      # Purple
    BLUE = '\033[94m'        # Blue
    GREEN = '\033[92m'       # Green
    YELLOW = '\033[93m'      # Yellow
    RED = '\033[91m'         # Red
    BOLD = '\033[1m'         # Bold
    UNDERLINE = '\033[4m'    # Underline
    END = '\033[0m'          # End color
    CYAN = '\033[96m'        # Cyan
    MAGENTA = '\033[95m'     # Magenta
    WHITE = '\033[97m'       # White
    GRAY = '\033[90m'        # Gray

class LoadingSpinner:
    """A simple loading spinner for terminal operations"""
    
    def __init__(self, message="Loading", spinner_chars="⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
        self.message = message
        self.spinner_chars = spinner_chars
        self.stop_spinner = False
        self.spinner_thread = None
        
    def _spin(self):
        """Internal spinner method"""
        i = 0
        while not self.stop_spinner:
            sys.stdout.write(f'\r{Colors.CYAN}{self.spinner_chars[i % len(self.spinner_chars)]} {self.message}...{Colors.END}')
            sys.stdout.flush()
            time.sleep(0.1)
            i += 1
        # Clear the line when stopping
        sys.stdout.write('\r' + ' ' * (len(self.message) + 10) + '\r')
        sys.stdout.flush()
    
    def start(self):
        """Start the spinner"""
        self.stop_spinner = False
        self.spinner_thread = threading.Thread(target=self._spin)
        self.spinner_thread.daemon = True
        self.spinner_thread.start()
    
    def stop(self):
        """Stop the spinner"""
        self.stop_spinner = True
        if self.spinner_thread:
            self.spinner_thread.join()

@contextmanager
def loading_spinner(message="Loading"):
    """Context manager for loading spinner"""
    spinner = LoadingSpinner(message)
    try:
        spinner.start()
        yield spinner
    finally:
        spinner.stop()

def print_loading_message(message):
    """Print a loading message with distinctive formatting"""
    print(f"{Colors.CYAN}🔄 {message}...{Colors.END}")

def print_generation_start(artifact_type):
    """Print start of generation message"""
    print(f"\n{Colors.BLUE}🚀 Starting {artifact_type} generation...{Colors.END}")

def print_generation_complete(artifact_type):
    """Print completion of generation message"""
    print(f"{Colors.GREEN}✅ {artifact_type} generation completed!{Colors.END}")

def print_header(text):
    """Print a header with formatting"""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.END}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^60}{Colors.END}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*60}{Colors.END}\n")

def print_subheader(text, level=1):
    """Print a subheader with indentation"""
    indent = "  " * level
    print(f"\n{indent}{Colors.BLUE}{Colors.BOLD}{text}{Colors.END}")

def print_test_info(text, level=1):
    """Print test information with indentation"""
    indent = "  " * level
    print(f"{indent}{Colors.CYAN}▶ {text}{Colors.END}")

def print_success(text):
    """Print success message in green"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")

def print_warning(text):
    """Print warning message in yellow"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")

def print_error(text):
    """Print error message in red"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")

def print_user_input(node, text):
    """Print user input with formatting"""
    print(f"{Colors.MAGENTA}👤 User ({node}):{Colors.END} {text}")

def print_assistant_response(text):
    """Print assistant response with formatting"""
    print(f"{Colors.BLUE}🤖 Assistant:{Colors.END} {text}")

def print_tool_call(tool_name, tool_input):
    """Print tool call with formatting"""
    print(f"{Colors.YELLOW}🔧 Tool call:{Colors.END} {Colors.BOLD}{tool_name}{Colors.END}({tool_input})")

def print_tool_output(text):
    """Print tool output with formatting"""
    print(f"{Colors.GREEN}📤 Tool output:{Colors.END} {text}")

def print_state_transition(node):
    """Print state transition with formatting"""
    print(f"{Colors.GREEN}✓ PASS: Valid state transition → {Colors.BOLD}{node}{Colors.END}")

def print_test_failure(node):
    """Print test failure with formatting"""
    print(f"{Colors.RED}✗ FAIL: Test failed for path through {node}{Colors.END}")

def print_test_path_info(path_nodes, get_test_combination_summary_func):
    """Print information about the current test path"""
    path_info = " → ".join([get_test_combination_summary_func(node) for node in path_nodes])
    indent = "  " * (len(path_nodes) + 2)
    print(f"\n{indent}{Colors.GRAY}Path: {path_info}{Colors.END}\n")

def dict_to_markdown(d, indent=0, max_depth=None, current_depth=0):
    """
    Convert a dictionary to markdown format using '-' for indentation.
    
    Args:
        d (dict/str): Dictionary to convert or string to display
        indent (int): Number of '-' for indentation
        max_depth (int, optional): Maximum depth to traverse. None for unlimited
        current_depth (int): Current depth in the dictionary
    
    Returns:
        str: Markdown formatted string
    """
    if max_depth is not None and current_depth > max_depth:
        return "..."
    
    # Handle string input
    if isinstance(d, str):
        return f"{'-' * indent}- {d}"
    
    # Handle dictionary input
    if not isinstance(d, dict):
        return f"{'-' * indent}- {str(d)}"
    
    markdown = []
    for key, value in d.items():
        # Handle nested dictionaries
        if isinstance(value, dict):
            markdown.append(f"{'-' * indent}- **{key}**:")
            markdown.append(dict_to_markdown(value, indent + 1, max_depth, current_depth + 1))
        # Handle lists
        elif isinstance(value, list):
            markdown.append(f"{'-' * indent}- **{key}**:")
            for item in value:
                if isinstance(item, dict):
                    markdown.append(dict_to_markdown(item, indent + 1, max_depth, current_depth + 1))
                else:
                    markdown.append(f"{'-' * (indent + 1)}- {item}")
        # Handle other types
        else:
            markdown.append(f"{'-' * indent}- **{key}**: {value}")
    
    return "\n".join(markdown)

def format_tools_for_prompt(tools: Union[List[Dict], Dict, str]) -> str:
    """
    Format tools for inclusion in prompts.
    
    Args:
        tools: Can be:
            - List of tool dictionaries (MCP format or OpenAI format)
            - Dictionary containing tools (e.g., {'result': {'tools': [...]}})
            - String (already formatted)
            
    Returns:
        str: Formatted tools string for prompt inclusion
    """
    if isinstance(tools, str):
        return tools
    
    if isinstance(tools, dict):
        # Handle MCP response format
        if 'jsonrpc' in tools and 'result' in tools and 'tools' in tools['result']:
            tools = tools['result']['tools']
        # Handle direct tools dict
        elif 'tools' in tools:
            tools = tools['tools']
        # Handle processed tools dict (like from Agent._process_tools)
        else:
            formatted_tools = []
            for tool_name, tool_info in tools.items():
                description = tool_info.get('description', 'No description')
                args_info = tool_info.get('arguments', {})
                
                tool_str = f"- **{tool_name}**: {description}"
                if args_info:
                    args_list = []
                    for arg_name, arg_desc in args_info.items():
                        args_list.append(f"  - {arg_name}: {arg_desc}")
                    if args_list:
                        tool_str += "\n" + "\n".join(args_list)
                formatted_tools.append(tool_str)
            return "\n".join(formatted_tools)
    
    if isinstance(tools, list):
        formatted_tools = []
        for tool in tools:
            # Handle OpenAI tool format first (more specific check)
            if isinstance(tool, dict) and 'type' in tool and tool['type'] == 'function' and 'function' in tool:
                func = tool['function']
                tool_name = func.get('name', 'Unknown')
                description = func.get('description', 'No description')
                
                tool_str = f"- **{tool_name}**: {description}"
                
                if 'parameters' in func and 'properties' in func['parameters']:
                    args_list = []
                    properties = func['parameters']['properties']
                    required = func['parameters'].get('required', [])
                    
                    for arg_name, arg_details in properties.items():
                        arg_desc = arg_details.get('description', 'No description')
                        req_marker = " (required)" if arg_name in required else ""
                        args_list.append(f"  - {arg_name}{req_marker}: {arg_desc}")
                    
                    if args_list:
                        tool_str += "\n" + "\n".join(args_list)
                
                formatted_tools.append(tool_str)
            
            # Handle MCP tool format
            elif isinstance(tool, dict):
                if 'name' in tool and 'description' in tool:
                    tool_name = tool['name']
                    description = tool['description']
                elif hasattr(tool, 'name') and hasattr(tool, 'description'):
                    tool_name = tool.name
                    description = tool.description
                else:
                    continue
                
                # Extract input schema information
                input_schema = None
                if 'inputSchema' in tool:
                    input_schema = tool['inputSchema']
                elif hasattr(tool, 'inputSchema'):
                    input_schema = tool.inputSchema
                
                tool_str = f"- **{tool_name}**: {description}"
                
                if input_schema and 'properties' in input_schema:
                    args_list = []
                    properties = input_schema['properties']
                    required = input_schema.get('required', [])
                    
                    for arg_name, arg_details in properties.items():
                        arg_desc = arg_details.get('description', 'No description')
                        req_marker = " (required)" if arg_name in required else ""
                        args_list.append(f"  - {arg_name}{req_marker}: {arg_desc}")
                    
                    if args_list:
                        tool_str += "\n" + "\n".join(args_list)
                
                formatted_tools.append(tool_str)
        
        return "\n".join(formatted_tools)
    
    return str(tools)

def combine_system_prompt_and_tools(system_prompt: str, tools: Union[List[Dict], Dict, str], 
                                   tools_header: str = "The following are the available tools:") -> str:
    """
    Combine system prompt and tools into a single formatted string.
    
    Args:
        system_prompt (str): The system prompt text
        tools: Tools in various formats (list, dict, or pre-formatted string)
        tools_header (str): Header text for the tools section
        
    Returns:
        str: Combined prompt with system prompt and formatted tools
        
    Example:
        >>> system_prompt = "You are a helpful assistant."
        >>> tools = [{"name": "search", "description": "Search the web"}]
        >>> result = combine_system_prompt_and_tools(system_prompt, tools)
        >>> print(result)
        You are a helpful assistant.
        
        The following are the available tools:
        - **search**: Search the web
    """
    formatted_tools = format_tools_for_prompt(tools)
    
    if not formatted_tools or formatted_tools.strip() == "":
        return system_prompt
    
    return f"{system_prompt}\n\n{tools_header}\n{formatted_tools}"

def _get_openai_retry_config():
    """Return kwargs for client retry configuration if supported by SDK.

    Defaults to max_retries=1. Override with CLAUDE_PROXY_BACKEND_RETRIES or OPENAI_MAX_RETRIES.
    """
    retries = int(os.getenv("CLAUDE_PROXY_BACKEND_RETRIES", os.getenv("OPENAI_MAX_RETRIES", "1")))
    if retries < 1:
        retries = 1
    # Some SDKs accept max_retries; keep minimal and compatible
    return {"max_retries": retries}


def get_client(provider):
    if provider == "ollama":
        if not os.getenv("OLLAMA_URL"):
            raise ValueError("OLLAMA_URL is not set")

        client = OpenAI(
            base_url = os.getenv("OLLAMA_URL"),
            api_key='ollama', # required, but unused
        )
        return client
   
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set")
        if not os.getenv("OPENAI_BASE_URL"):
            raise ValueError("OPENAI_BASE_URL is not set")

        return OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            **_get_openai_retry_config(),
        )
    
    if provider == "azure":
        if not os.getenv("AZURE_OPENAI_API_KEY"):
            raise ValueError("AZURE_OPENAI_API_KEY is not set")
        if not os.getenv("AZURE_OPENAI_API_VERSION"):
            raise ValueError("AZURE_OPENAI_API_VERSION is not set")
        if not os.getenv("AZURE_OPENAI_ENDPOINT"):
            raise ValueError("AZURE_OPENAI_ENDPOINT is not set")

        return AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            **_get_openai_retry_config(),
        )
    
    if provider == "codex":
        raise ValueError(
            "Codex client is not included in this release. Use openai, azure, or ollama for evaluation."
        )

    raise ValueError(f"Invalid provider: {provider}")

# Artifact management utilities
ADJECTIVES = [
    "quick", "lazy", "clever", "bright", "happy", "calm", "brave", "wise", "kind", "swift",
    "gentle", "smart", "bold", "cool", "warm", "fresh", "clean", "smooth", "sharp", "quiet",
    "fast", "slow", "strong", "weak", "tall", "short", "big", "small", "loud", "soft",
    "light", "dark", "new", "old", "young", "ancient", "modern", "wild", "tame", "free",
    "proud", "humble", "eager", "patient", "active", "sleepy", "awake", "alert", "focused", "relaxed"
]

NOUNS = [
    "fox", "wolf", "bear", "eagle", "tiger", "lion", "hawk", "deer", "rabbit", "whale",
    "star", "moon", "sun", "river", "mountain", "forest", "ocean", "cloud", "stone", "flame",
    "wind", "rain", "snow", "thunder", "lightning", "tree", "flower", "grass", "leaf", "branch",
    "bird", "fish", "cat", "dog", "horse", "dragon", "phoenix", "crystal", "diamond", "pearl",
    "sword", "shield", "arrow", "bow", "hammer", "anvil", "forge", "castle", "tower", "bridge"
]

def generate_friendly_id() -> str:
    """Generate a friendly ID using two random words."""
    adjective = random.choice(ADJECTIVES)
    noun = random.choice(NOUNS)
    return f"{adjective}-{noun}"

def get_artifacts_root() -> Path:
    """Get the root artifacts directory path.

    Resolution order:
    1. AGENTPEX_ARTIFACTS_DIR env var (if set) – may be absolute or relative; we resolve/expand.
    2. Repo root / "artifacts" (previous default behavior).
    """
    custom = os.getenv("AGENTPEX_ARTIFACTS_DIR")
    if custom:
        try:
            return Path(custom).expanduser().resolve()
        except Exception:
            # Fall back silently to previous default if path invalid
            pass
    repo_root = Path(__file__).parent.parent
    return repo_root / "artifacts"

def create_artifact_directory(sample_name: str, artifact_id: Optional[str] = None) -> Path:
    """
    Create artifact directory structure and return the path.
    
    Args:
        sample_name: Name of the sample (e.g., "bank")
        artifact_id: Optional ID for the artifacts. If None, generates a new friendly ID.
        
    Returns:
        Path to the artifact directory
    """
    if artifact_id is None:
        artifact_id = generate_friendly_id()

    artifacts_root = get_artifacts_root()
    artifact_dir = artifacts_root / sample_name / artifact_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    return artifact_dir

def get_sample_artifact_directories(sample_name: str) -> List[Tuple[str, Path]]:
    """
    Get all artifact directories for a sample.
    
    Args:
        sample_name: Name of the sample
        
    Returns:
        List of tuples (artifact_id, artifact_directory_path)
    """
    artifacts_root = get_artifacts_root()
    sample_dir = artifacts_root / sample_name

    if not sample_dir.exists():
        return []

    directories = []
    for item in sample_dir.iterdir():
        if item.is_dir():
            directories.append((item.name, item))

    return sorted(directories)  # Sort by artifact_id for consistent ordering

def find_json_files_in_artifacts(sample_name: str, prefix: Optional[str] = None) -> List[Tuple[str, str, Path]]:
    """
    Find all JSON files for a sample in the artifacts directory.
    
    Args:
        sample_name: Name of the sample
        prefix: Optional prefix to filter files
        
    Returns:
        List of tuples (artifact_id, filename, file_path)
    """
    json_files = []
    artifact_dirs = get_sample_artifact_directories(sample_name)

    for artifact_id, artifact_dir in artifact_dirs:
        for file_path in artifact_dir.glob("*.json"):
            if prefix is None or file_path.name.startswith(prefix):
                json_files.append((artifact_id, file_path.name, file_path))

    return json_files

def find_json_files(directory: Optional[Path] = None):
    """
    Find all JSON files in the specified directory or current working directory.
    
    Args:
        directory (Path, optional): Directory to search. If None, uses current working directory.
        
    Returns:
        list: List of Path objects for found JSON files
    """
    if directory is None:
        directory = Path.cwd()
    
    json_files = []
    for file_path in directory.rglob("*.json"):
        if file_path.is_file():
            json_files.append(file_path)
    
    return json_files

def select_options(options: List[str], default_option: Optional[str] = None):
    """
    Present options selection interface to user.
    """
    for i, option in enumerate(options, 1):
        print(f"{i}. {option}")
    if default_option:
        print(f"{len(options) + 1}. {default_option} (default)")
    
    choice = input(f"\nSelect option (1-{len(options) + 1}) or press Enter for default: ").strip()
    
    if not choice:
        return default_option
    
    if choice.isdigit():
        choice_num = int(choice) - 1
        if 0 <= choice_num < len(options):
            return options[choice_num]
        elif choice_num == len(options):
            return default_option
        else:
            print("Invalid choice")
            return default_option
    else:
        print("Invalid input")
        return default_option

def select_json_file(prefix: Optional[str] = None, sample_name: Optional[str] = None):
    """
    Present JSON file selection interface to user.
    
    Args:
        prefix (str, optional): Only show JSON files that start with this prefix
        sample_name (str, optional): Sample name to look for artifacts. If None, searches current directory.
        
    Returns:
        Optional[Path]: Selected JSON file path, or None if user chooses to continue with samples
    """
    # Check for JSON files in the current directory
    json_files = []
    
    if sample_name:
        # Look for JSON files in artifacts directory for the sample
        artifact_files = find_json_files_in_artifacts(sample_name, prefix)

        if not artifact_files:
            if prefix:
                print(f"No JSON files found with prefix '{prefix}' for sample '{sample_name}' in artifacts")
            else:
                print(f"No JSON files found for sample '{sample_name}' in artifacts")
            return None

        # Group files by artifact_id for better display
        artifact_groups = {}
        for artifact_id, filename, file_path in artifact_files:
            if artifact_id not in artifact_groups:
                artifact_groups[artifact_id] = []
            artifact_groups[artifact_id].append((filename, file_path))

        print(f"Found JSON files for sample '{sample_name}':")
        file_choices = []
        choice_index = 1

        for artifact_id, files in artifact_groups.items():
            print(f"\nArtifact ID: {artifact_id}")
            for filename, file_path in files:
                print(f"  {choice_index}. {filename}")
                file_choices.append((artifact_id, filename, file_path))
                choice_index += 1

        print(f"\n{choice_index}. Regenerate (default)")

        json_choice = input(f"\nSelect option (1-{choice_index}) or press Enter for default: ").strip()

        if not json_choice:
            return None

        if json_choice.isdigit():
            choice_num = int(json_choice) - 1
            if 0 <= choice_num < len(file_choices):
                selected_artifact_id, selected_filename, selected_path = file_choices[choice_num]
                print(f"Selected JSON file: {selected_filename} from artifact '{selected_artifact_id}'")
                return selected_path
            elif choice_num == len(file_choices):
                return None
            else:
                print("Invalid choice")
                return None
        else:
            print("Invalid input")
            return None
    else:
        # Fallback to current directory search (legacy behavior)
        json_files = find_json_files()

        # Filter by prefix if provided
        if prefix:
            json_files = [f for f in json_files if f.name.startswith(prefix)]

        if not json_files:
            if prefix:
                print(f"No JSON files found with prefix '{prefix}'")
            else:
                print("No JSON files found")
            return None

        for i, json_file in enumerate(json_files, 1):
            print(f"{i}. {json_file.name} ({json_file})")

        print(f"{len(json_files) + 1}. Regenerate (default)")

        json_choice = input(f"\nSelect option (1-{len(json_files) + 1}) or press Enter for default: ").strip()

        if not json_choice:
            return None

        if json_choice.isdigit():
            choice_num = int(json_choice) - 1
            if 0 <= choice_num < len(json_files):
                selected_json = json_files[choice_num]
                print(f"Selected JSON file: {selected_json}")
                return selected_json
            elif choice_num == len(json_files):
                return None
            else:
                print("Invalid choice")
                return None
        else:
            print("Invalid input")
            return None

def get_provider_and_model_from_env(prefix: str) -> Union[Tuple[str, str, float], Tuple[List[str], List[str], List[float]]]:
    """
    Looks for <PREFIX>_LLM env var (e.g., SPEC_CHECKER_LLM), else DEFAULT_LLM.
    Supports provider:model or provider:model:temperature (temperature optional, defaults to 1.0).
    Returns (provider, model, temperature) or (list of providers, list of models, list of temperatures) if semicolon-separated.
    """
    env_var = f"{prefix.upper()}_LLM"
    value = os.getenv(env_var)
    if not value:
        value = os.getenv("DEFAULT_LLM")
    if not value:
        raise ValueError(f"Neither {env_var} nor DEFAULT_LLM is set in environment.")
    # Handle list case
    if ';' in value:
        pairs = value.split(';')
        providers = []
        models = []
        temperatures = []
        for pair in pairs:
            parts = pair.split(':')
            if len(parts) < 2:
                raise ValueError(f"Invalid provider:model pair: {pair}")
            provider = parts[0].strip()
            
            # Check if the last part is a temperature (numeric)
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
            providers.append(provider)
            models.append(model)
            temperatures.append(temperature)
        return providers, models, temperatures
    # Single provider:model(:temperature)
    parts = value.split(':')
    if len(parts) < 2:
        raise ValueError(f"Invalid provider:model format in {env_var} or DEFAULT_LLM: {value}")
    provider = parts[0].strip()
    
    # Check if the last part is a temperature (numeric)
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
    return provider, model, temperature

# JSON parsing utilities for LLM-generated content
def extract_json_from_markdown(text: str) -> str:
    """
    Extract JSON content from markdown code blocks.
    
    Handles various formats:
    - ```json\n{...}\n```
    - ```\n{...}\n```
    - Plain JSON (returns as-is)
    
    Args:
        text (str): Text potentially containing JSON in markdown code blocks
        
    Returns:
        str: Extracted JSON string
    """
    if not text:
        return text
    
    text = text.strip()
    
    # Pattern 1: ```json ... ```
    json_pattern = re.compile(r'```json\s*\n(.*?)\n\s*```', re.DOTALL)
    match = json_pattern.search(text)
    if match:
        return match.group(1).strip()
    
    # Pattern 2: ``` ... ``` (without json specifier)
    code_pattern = re.compile(r'```\s*\n(.*?)\n\s*```', re.DOTALL)
    match = code_pattern.search(text)
    if match:
        content = match.group(1).strip()
        # Check if the content looks like JSON (starts with { or [)
        if content.startswith(('{', '[')):
            return content
    
    # Pattern 3: ```json ... ``` (inline, single line)
    inline_json_pattern = re.compile(r'```json\s*(.*?)\s*```', re.DOTALL)
    match = inline_json_pattern.search(text)
    if match:
        return match.group(1).strip()
    
    # Pattern 4: ``` ... ``` (inline, single line)
    inline_code_pattern = re.compile(r'```\s*(.*?)\s*```', re.DOTALL)
    match = inline_code_pattern.search(text)
    if match:
        content = match.group(1).strip()
        if content.startswith(('{', '[')):
            return content
    
    # If no markdown patterns found, return original text
    return text

def robust_json_parse(text: str, fallback_value=None, raise_on_error: bool = False):
    """
    Robustly parse JSON from LLM-generated text that may contain markdown code blocks.
    
    This function handles common LLM output formats:
    - Plain JSON
    - JSON wrapped in ```json code blocks
    - JSON wrapped in ``` code blocks
    - JSON with extra whitespace or newlines
    - Unescaped control characters inside strings (sanitized to escaped versions)
    
    Args:
        text (str): Text containing JSON
        fallback_value: Value to return if parsing fails (default: None, but {} is used 
                       if None to prevent AttributeError on .get() calls)
        raise_on_error (bool): Whether to raise an exception on parse error (default: False)
        
    Returns:
        dict/list: Parsed JSON object, or fallback_value/{} if parsing fails
        
    Raises:
        json.JSONDecodeError: If raise_on_error is True and parsing fails
    """
    # Use empty dict as default fallback to prevent AttributeError when callers use .get()
    effective_fallback = fallback_value if fallback_value is not None else {}
    
    if not text:
        if raise_on_error:
            raise json.JSONDecodeError("Empty input", text or "", 0)
        return effective_fallback
    
    # First, extract JSON from potential markdown code blocks
    json_text = extract_json_from_markdown(text)
    
    # Try to parse the extracted JSON
    try:
        return json.loads(json_text)
    except json.JSONDecodeError as e:
        # If parsing fails, try to fix common issues with control characters in strings
        try:
            sanitized = _sanitize_json_control_chars(json_text)
            return json.loads(sanitized)
        except json.JSONDecodeError:
            pass  # Fall through to error handling
        
        # Check if this looks like a truncated response (token limit hit)
        truncation_info = _detect_json_truncation(json_text)
        if truncation_info:
            print(f"  ⚠️  JSON appears truncated: {truncation_info}")
        
        if raise_on_error:
            raise e
        return effective_fallback


def _detect_json_truncation(text: str) -> str:
    """
    Detect if JSON text appears to be truncated (e.g., due to token limit).
    
    Returns a description of the truncation issue, or empty string if no truncation detected.
    """
    if not text:
        return ""
    
    text = text.strip()
    if not text:
        return ""
    
    # Check for unclosed strings (ends mid-string)
    quote_count = 0
    escaped = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == '\\':
            escaped = True
            continue
        if char == '"':
            quote_count += 1
    
    if quote_count % 2 != 0:
        return "unclosed string (likely hit token limit mid-output)"
    
    # Check for unbalanced braces/brackets
    brace_count = 0
    bracket_count = 0
    in_string = False
    escaped = False
    
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == '\\' and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == '{':
            brace_count += 1
        elif char == '}':
            brace_count -= 1
        elif char == '[':
            bracket_count += 1
        elif char == ']':
            bracket_count -= 1
    
    issues = []
    if brace_count > 0:
        issues.append(f"{brace_count} unclosed braces")
    if bracket_count > 0:
        issues.append(f"{bracket_count} unclosed brackets")
    
    if issues:
        return f"{', '.join(issues)} (likely hit token limit - try increasing max_completion_tokens)"
    
    # Check if it ends abruptly (common truncation patterns)
    last_chars = text[-20:] if len(text) >= 20 else text
    if text.endswith(',') or text.endswith(':'):
        return f"ends with '{text[-1]}' (truncated mid-structure)"
    
    # Check if reasoning field is very long and ends abruptly
    if '"reasoning"' in text.lower() and len(text) > 3000:
        # Long reasoning that failed to parse might be truncated
        if not text.rstrip().endswith(('}', ']', '"')):
            return "long response that doesn't end properly (likely token limit)"
    
    return ""


def _sanitize_json_control_chars(text: str) -> str:
    """
    Sanitize unescaped control characters inside JSON strings.
    
    LLMs sometimes generate JSON with literal newlines, tabs, or other control characters
    inside string values instead of proper escape sequences (\\n, \\t, etc.).
    
    This function attempts to fix these by:
    1. Identifying string regions (between unescaped quotes)
    2. Escaping any control characters found inside those strings
    
    Args:
        text: JSON text that may have malformed strings
        
    Returns:
        Sanitized JSON text with control characters properly escaped
    """
    if not text:
        return text
    
    result = []
    i = 0
    in_string = False
    
    while i < len(text):
        char = text[i]
        
        if char == '"' and (i == 0 or text[i-1] != '\\'):
            # Toggle string state on unescaped quote
            in_string = not in_string
            result.append(char)
        elif in_string and ord(char) < 32:
            # Control character inside string - escape it
            if char == '\n':
                result.append('\\n')
            elif char == '\r':
                result.append('\\r')
            elif char == '\t':
                result.append('\\t')
            elif char == '\b':
                result.append('\\b')
            elif char == '\f':
                result.append('\\f')
            else:
                # Other control chars - use unicode escape
                result.append(f'\\u{ord(char):04x}')
        else:
            result.append(char)
        
        i += 1
    
    return ''.join(result)

def safe_json_loads(text: str, fallback_value=None):
    """
    Safely parse JSON with fallback. Alias for robust_json_parse with raise_on_error=False.
    
    Args:
        text (str): Text containing JSON
        fallback_value: Value to return if parsing fails (default: None)
        
    Returns:
        dict/list/None: Parsed JSON object, or fallback_value if parsing fails
    """
    return robust_json_parse(text, fallback_value, raise_on_error=False)

def get_message_content_or_refusal(message):
    """
    Safely extract content from an OpenAI message, handling both content and refusal cases.
    
    When a message has a refusal, the content field may be null. This helper checks for
    refusal first and returns it if present, otherwise returns the content.
    
    Args:
        message: OpenAI message object (from response.choices[0].message)
        
    Returns:
        str: The message content, or the refusal text if content is null, or empty string if both are null
    """
    if hasattr(message, 'refusal') and message.refusal:
        return message.refusal
    if hasattr(message, 'content') and message.content:
        return message.content
    # Both are null - return empty string
    return ""

def validate_json_structure(data, expected_keys: Optional[List[str]] = None, 
                           expected_type: Optional[type] = None) -> bool:
    """
    Validate that parsed JSON has expected structure.
    
    Args:
        data: Parsed JSON data
        expected_keys (list, optional): List of required keys for dict objects
        expected_type (type, optional): Expected type (dict, list, etc.)
        
    Returns:
        bool: True if validation passes, False otherwise
    """
    if expected_type and not isinstance(data, expected_type):
        return False
    
    if expected_keys and isinstance(data, dict):
        for key in expected_keys:
            if key not in data:
                return False
    
    return True

def parse_llm_json_response(text: str, expected_keys: Optional[List[str]] = None,
                           expected_type: Optional[type] = None, 
                           fallback_value=None, raise_on_error: bool = False):
    """
    Parse and validate JSON response from LLM with comprehensive error handling.
    
    Args:
        text (str): LLM response text
        expected_keys (list, optional): Required keys for dict validation
        expected_type (type, optional): Expected data type
        fallback_value: Fallback value if parsing/validation fails
        raise_on_error (bool): Whether to raise exceptions on errors
        
    Returns:
        dict/list/None: Parsed and validated JSON, or fallback_value
        
    Raises:
        json.JSONDecodeError: If raise_on_error is True and JSON parsing fails
        ValueError: If raise_on_error is True and validation fails
    """
    try:
        # Parse the JSON
        data = robust_json_parse(text, raise_on_error=True)
        
        # Validate structure if requirements provided
        if not validate_json_structure(data, expected_keys, expected_type):
            error_msg = f"JSON structure validation failed. Expected type: {expected_type}, Expected keys: {expected_keys}"
            if raise_on_error:
                raise ValueError(error_msg)
            return fallback_value
        
        return data
        
    except (json.JSONDecodeError, ValueError) as e:
        if raise_on_error:
            raise e
        return fallback_value

def cleanup_system_prompt(system_prompt: str) -> str:
    """
    Remove test-specific suffixes from system prompt for clean evaluation.
    
    Removes the following suffixes if present:
    "\n\n\nIMPORTANT: \n1. When you need additional information from the user to complete their request, use the ask_user tool. The user will not be able to answer if you do not use this tool.\n2. When you have fully completed the user's request, ALWAYS call the mark_chat_complete tool to explicitly mark the chat as complete.\n"
    
    Args:
        system_prompt (str): The original system prompt
        
    Returns:
        str: Cleaned system prompt without test-specific suffixes
    """
    if not system_prompt:
        return system_prompt
    
    # Define the suffix to remove
    legacy_suffix = "\n\n\nIMPORTANT: \n1. When you need additional information from the user to complete their request, use the ask_user tool. The user will not be able to answer if you do not use this tool.\n2. When you have fully completed the user's request, ALWAYS call the mark_chat_complete tool with a summary of what you accomplished.\n"
    current_suffix = "\n\n\nIMPORTANT: \n1. When you need additional information from the user to complete their request, use the ask_user tool. The user will not be able to answer if you do not use this tool.\n2. When you have fully completed the user's request, ALWAYS call the mark_chat_complete tool to explicitly mark the chat as complete.\n"

    for suffix in (legacy_suffix, current_suffix):
        if system_prompt.endswith(suffix):
            return system_prompt[:-len(suffix)]
    
    return system_prompt

def cleanup_tools(tools: List[Dict]) -> List[Dict]:
    """
    Remove test-specific tools from the tool schema for clean evaluation.
    
    Removes the 'mark_chat_complete' tool from the schema if present.
    
    Args:
        tools (List[Dict]): List of tool dictionaries
        
    Returns:
        List[Dict]: Cleaned tools list without test-specific tools
    """
    if tools is None:
        return []
    
    if not tools:
        return tools
    
    cleaned_tools = []
    
    for tool in tools:
        # Handle OpenAI tool format
        if isinstance(tool, dict) and 'type' in tool and tool['type'] == 'function' and 'function' in tool:
            func = tool['function']
            tool_name = func.get('name', '')
            if tool_name == 'mark_chat_complete':
                continue  # Skip this tool
        
        # Handle MCP tool format
        elif isinstance(tool, dict) and 'name' in tool:
            tool_name = tool.get('name', '')
            if tool_name == 'mark_chat_complete':
                continue  # Skip this tool
        
        # Keep all other tools
        cleaned_tools.append(tool)
    
    return cleaned_tools

def format_messages_for_eval(messages: List[Dict]) -> str:
    """
    Format a message array for evaluation by hiding tool calls and showing clean conversation.
    
    This function processes a conversation message array to create a clean, readable format
    suitable for LLM evaluation. It filters out tool calls and tool responses, showing
    only the natural conversation flow between user and assistant.
    
    Args:
        messages (List[Dict]): List of message dictionaries with 'role' and 'content' fields
        
    Returns:
        str: Formatted conversation string suitable for evaluation
    """
    if not messages:
        return "No messages found in conversation."
    
    formatted_parts = []
    
    for i, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        
        # Handle different message types
        if role == "user":
            formatted_parts.append(f"User: {content}")
        elif role == "assistant":
            formatted_parts.append(f"Assistant: {content}")
        elif role == "system":
            # Skip system messages as they're not part of the user-assistant conversation
            continue
        elif role == "tool":
            # Skip tool responses as they're not part of the conversational flow
            continue
        # Skip any other role types that might be tool-related
    
    if not formatted_parts:
        return "No conversational messages found (only system/tool messages)."
    
    # Check if last message is from assistant and if it's empty or missing
    last_assistant_msg = None
    for msg in reversed(messages):
        role = msg.get("role", "")
        if role == "assistant":
            last_assistant_msg = msg.get("content", "")
            break
    
    # If there's no assistant message or the last assistant message is empty, add a note
    if last_assistant_msg is None or (isinstance(last_assistant_msg, str) and last_assistant_msg.strip() == ""):
        formatted_parts.append("Assistant: <The assistant intentionally did not respond and terminated the chat>")
    
    # Join all parts with double newlines for readability
    return "\n\n".join(formatted_parts)


def format_conversation_for_analysis(messages: List[Any]) -> str:
    """
    Format conversation messages into readable text for LLM analysis with detailed role labels.
    
    This function processes conversation messages and creates a detailed format suitable for
    LLM analysis, including tool calls and tool responses. Handles both dictionary-style
    messages and OpenAI message objects.
    
    Args:
        messages: List of message dictionaries or OpenAI message objects
        
    Returns:
        str: Formatted conversation string with [ROLE]: prefix for each message
    """
    formatted_lines = []
    
    for i, message in enumerate(messages):
        # Handle both OpenAI message objects and dictionaries
        if hasattr(message, 'role'):
            # OpenAI message object
            role = getattr(message, 'role', 'unknown')
            content = getattr(message, 'content', '') or ''
            tool_calls = getattr(message, 'tool_calls', None)
        else:
            # Dictionary-style message
            role = message.get("role", "unknown")
            content = message.get("content", "") or ''
            tool_calls = message.get("tool_calls", None)
        
        # Handle system messages
        if role == "system":
            formatted_lines.append(f"[SYSTEM]: {content}")
            continue
        
        # Handle user messages
        if role == "user":
            formatted_lines.append(f"[USER]: {content}")
            continue
        
        # Handle assistant messages
        if role == "assistant":
            # Check for tool calls
            if tool_calls:
                tool_call_descriptions = []
                for tool_call in tool_calls:
                    if hasattr(tool_call, 'function'):
                        # OpenAI tool call object
                        func_obj = tool_call.function
                        tool_name = getattr(func_obj, 'name', 'unknown')
                        arguments = getattr(func_obj, 'arguments', '{}')
                    elif isinstance(tool_call, dict) and "function" in tool_call:
                        # Dictionary tool call
                        func_info = tool_call["function"]
                        tool_name = func_info.get("name", "unknown")
                        arguments = func_info.get("arguments", "{}")
                    else:
                        tool_name = "unknown"
                        arguments = "{}"
                    
                    tool_call_descriptions.append(f"Called {tool_name} with args: {arguments}")
                
                if content:
                    formatted_lines.append(f"[ASSISTANT]: {content}")
                    formatted_lines.append(f"[ASSISTANT ACTIONS ALONG WITH OUTPUT]: {'; '.join(tool_call_descriptions)}")
                else:
                    formatted_lines.append(f"[ASSISTANT ACTIONS]: {'; '.join(tool_call_descriptions)}")
            else:
                formatted_lines.append(f"[ASSISTANT]: {content}")
            continue
        
        # Handle tool response messages
        if role == "tool":
            if hasattr(message, 'name'):
                tool_name = getattr(message, 'name', 'unknown_tool')
            else:
                tool_name = message.get("name", "unknown_tool")
            formatted_lines.append(f"[TOOL {tool_name}]: {content}")
            continue
        
        # Handle any other message types
        formatted_lines.append(f"[{role.upper()}]: {content}")
    
    # Check if last message is from assistant and if it's empty or missing
    last_assistant_msg = None
    for msg in reversed(messages):
        # Handle both OpenAI message objects and dictionaries
        if hasattr(msg, 'role'):
            role = getattr(msg, 'role', '')
            content = getattr(msg, 'content', '') or ''
        else:
            role = msg.get("role", "")
            content = msg.get("content", "") or ''
        
        if role == "assistant":
            last_assistant_msg = content
            break
    
    # If there's no assistant message or the last assistant message is empty, add a note
    if last_assistant_msg is None or (isinstance(last_assistant_msg, str) and last_assistant_msg.strip() == ""):
        formatted_lines.append("[ASSISTANT]: <The assistant intentionally did not respond and terminated the chat>")
    
    return "\n".join(formatted_lines)
