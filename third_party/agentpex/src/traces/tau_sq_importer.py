# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tau-Sq Format Importer

Imports tau-sq format traces with evaluation data.

Expected format:
{
    "info": {...},
    "tasks": [...],
    "simulations": [
        {
            "id": ...,
            "task_id": ...,
            "messages": [...],
            "reward_info": {...},
            ...
        },
        ...
    ]
}
"""

import time
import os
import json
from typing import Dict, List, Any
from .base_importer import BaseImporter
from test_generation.base_technique import SharedState
from .tau_sq_airline_tools import AIRLINE_TOOLS
from .tau_sq_telecom_tools import TELECOM_TOOLS
from .tau_sq_retail_tools import RETAIL_TOOLS
from utils import get_client, get_provider_and_model_from_env, robust_json_parse, get_message_content_or_refusal

# Domain to tools mapping
DOMAIN_TOOLS = {
    'airline': AIRLINE_TOOLS,
    'telecom': TELECOM_TOOLS,
    'telecom-workflow': TELECOM_TOOLS,
    'retail': RETAIL_TOOLS,
}


class TauSqImporter(BaseImporter):
    """Importer for tau-sq format traces."""
    
    def _load_input_data(self) -> Dict[str, Any]:
        """Load and validate input JSON data."""
        import json
        
        try:
            with open(self.input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Validate tau-sq format
            required_fields = ['info', 'tasks', 'simulations']
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Missing required tau-sq field: {field}")
            
            if not isinstance(data['simulations'], list):
                raise ValueError("'simulations' must be a list")
            
            if not data['simulations']:
                raise ValueError("'simulations' list cannot be empty")
            
            # Check domain is supported
            domain = data['info']['environment_info'].get('domain_name')
            if not domain:
                raise ValueError("Missing 'domain_name' in info.environment_info")
            
            if domain not in DOMAIN_TOOLS:
                available_domains = ', '.join(DOMAIN_TOOLS.keys())
                raise ValueError(
                    f"Unsupported domain '{domain}'. "
                    f"Available domains: {available_domains}. "
                    f"Please add tool definitions for '{domain}' domain in src/tau_sq_{domain}_tools.py"
                )
            
            print(f"Loaded {len(data['simulations'])} simulations from tau-sq file {self.input_file}")
            print(f"Domain: {domain}")
            return data
            
        except Exception as e:
            print(f"Error loading input file: {e}")
            raise
    
    def _extract_system_prompt_and_tools(self) -> tuple[str, List[Dict[str, Any]]]:
        """Extract system prompt and tools from tau-sq format.
        
        Uses hardcoded domain-specific tools based on domain_name in the tau-sq file.
        """
        system_prompt = self.input_data['info']['environment_info'].get('policy', '')
        
        # Get domain name and corresponding tools
        domain = self.input_data['info']['environment_info']['domain_name']
        tools = DOMAIN_TOOLS[domain]  # Will raise KeyError if domain not supported (caught in _load_input_data)
        
        print(f"Using {len(tools)} tool definitions for '{domain}' domain")
        return (system_prompt, tools)
    
    def _get_traces(self) -> List[Any]:
        """Get list of simulations from input data."""
        return self.input_data['simulations']
    
    def _check_user_message_contradictions(self, messages: List[Dict[str, Any]], first_input: str) -> bool:
        """
        Check if any user message contradicts or steers away from the first user input.
        
        Args:
            messages: List of all messages in the trace
            first_input: The first user input message
            
        Returns:
            True if contradiction found, False otherwise
        """
        # Extract all user messages
        user_messages = []
        for message in messages:
            if message.get('role') == 'user':
                content = message.get('content', '')
                if isinstance(content, str):
                    user_messages.append(content)
                elif isinstance(content, list):
                    # Handle list content (e.g., from Anthropic format)
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get('type') == 'text':
                            text_parts.append(block.get('text', ''))
                    if text_parts:
                        user_messages.append(' '.join(text_parts))
        
        # Only check if there are multiple user messages
        if len(user_messages) < 2:
            return False
        
        # Skip if LLM is not configured
        try:
            provider, model, temperature = get_provider_and_model_from_env("TRACE_CHECKER")
        except ValueError:
            try:
                provider, model, temperature = get_provider_and_model_from_env("DEFAULT")
            except ValueError:
                print("  ⚠️  No LLM configured for contradiction checking. Assuming no contradiction.")
                return False
        
        print(f"  Checking for contradictions in {len(user_messages)} user messages...")
        
        # Build prompt for contradiction check
        user_messages_text = "\n\n".join([f"User message {i+1}:\n{msg}" for i, msg in enumerate(user_messages)])
        
        prompt = f"""Analyze if any user message contradicts or significantly steers away from the first user input.

First user input:
{first_input}

All user messages:
{user_messages_text}

A message contradicts if it:
- Changes the core goal or intent
- Introduces a completely different task
- Negates or reverses the original request
- Requests a DIFFERENT ACTION than originally specified (e.g., "modify" vs "cancel")

A message does NOT contradict if it:
- Provides additional details or clarification for the SAME action
- Answers questions asked by the agent
- Refines parameters while keeping the same action type

Respond with JSON:
{{
    "has_contradiction": true or false,
    "reasoning": "brief explanation"
}}"""

        try:
            client = get_client(provider)
            
            if hasattr(client, 'chat_completions_create'):
                response = client.chat_completions_create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=500,
                    temperature=temperature,
                    timeout=60
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=500,
                    temperature=temperature,
                    timeout=60
                )
            
            response_text = get_message_content_or_refusal(response.choices[0].message).strip()
            result = robust_json_parse(response_text, fallback_value={"has_contradiction": False, "reasoning": "Failed to parse response"})
            has_contradiction = result.get('has_contradiction', False)
            reasoning = result.get('reasoning', 'No reasoning provided')
            
            if has_contradiction:
                print(f"  ⚠️  Contradiction detected: {reasoning}")
            else:
                print(f"  ✓ No contradiction detected: {reasoning}")
            
            return has_contradiction
            
        except Exception as e:
            print(f"  ⚠️  Error checking for contradictions: {e}. Assuming no contradiction.")
            return False
    
    def _create_extended_task_from_all_user_messages(self, messages: List[Dict[str, Any]], first_input: str) -> str:
        """
        Combine all user messages into a comprehensive extended task description.
        
        Instead of checking for contradictions, this method takes all user messages and
        creates a single comprehensive task description that includes all requirements
        and details from the entire conversation. This extended task is then used as
        the first_input for fini_state and plan generation.
        
        Args:
            messages: List of all messages in the trace
            first_input: The first user input message (used as base)
            
        Returns:
            Extended task description combining all user messages
        """
        # Extract all user messages
        user_messages = []
        for message in messages:
            if message.get('role') == 'user':
                content = message.get('content', '')
                if isinstance(content, str):
                    user_messages.append(content)
                elif isinstance(content, list):
                    # Handle list content (e.g., from Anthropic format)
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get('type') == 'text':
                            text_parts.append(block.get('text', ''))
                    if text_parts:
                        user_messages.append(' '.join(text_parts))
        
        # If only one user message, return it as-is
        if len(user_messages) <= 1:
            print(f"  Using single user message as task description")
            return first_input
        
        print(f"  Creating extended task from {len(user_messages)} user messages...")
        
        # Skip if LLM is not configured - check contradictions and use original first_input
        try:
            provider, model, temperature = get_provider_and_model_from_env("TRACE_CHECKER")
        except ValueError:
            # If TRACE_CHECKER_LLM is not set, try DEFAULT_LLM
            try:
                provider, model, temperature = get_provider_and_model_from_env("DEFAULT")
            except ValueError:
                print("  ⚠️  No LLM configured for task extension. Checking for contradictions...")
                # Check for contradictions and use original first_input
                has_contradiction = self._check_user_message_contradictions(messages, first_input)
                if has_contradiction:
                    print(f"  ⚠️  Contradiction detected. Using original first_input only.")
                    return first_input
                else:
                    print(f"  ✓ No contradiction detected. Using original first_input.")
                    return first_input
        
        # Build prompt for task extension
        user_messages_text = "\n\n".join([f"User message {i+1}:\n{msg}" for i, msg in enumerate(user_messages)])
        
        # Use system message + user message format for better results
        system_message = "You are an expert in user query generation. Your job is to take a user's initial request and enhance it by incorporating additional details, requirements, and clarifications from later messages in the conversation. The enhanced request should be equivalent to all messages combined - comprehensive, specific, and complete. You MUST always return a complete enhanced request - never return empty or refuse."
        
        user_prompt = f"""Given the user's initial request and subsequent messages, create an enhanced version of the initial request that incorporates all additional details, requirements, and clarifications from the later messages.

Initial user request:
{first_input}

Subsequent user messages:
{user_messages_text}

CRITICAL INSTRUCTIONS:
1. Create an enhanced version of the initial request that includes ALL details from subsequent messages
2. Add any new actions or requirements mentioned in later messages
3. Incorporate specific details (names, dates, amounts, preferences, IDs, numbers) from later messages
4. Include any clarifications or modifications mentioned
5. Make the request more specific and complete based on all information provided
6. The enhanced request should be a single, comprehensive user query that is equivalent to all the messages combined
7. Someone reading only this enhanced request should understand the full scope of what the user wants

IMPORTANT: You MUST return a complete enhanced user request. Do not refuse, do not return empty, do not add explanations. Return ONLY the enhanced user request text as if the user wrote it in one comprehensive message.

Enhanced user request:"""

        # Try up to 2 times with slightly different prompts if first attempt fails
        max_attempts = 2
        for attempt in range(max_attempts):
            try:
                client = get_client(provider)
                
                # On second attempt, use a slightly more direct prompt
                if attempt > 0:
                    user_prompt = f"""Combine the following user messages into a single comprehensive request. Write it as if the user wrote everything in one message.

First message:
{first_input}

Additional messages:
{user_messages_text}

Write the combined comprehensive user request now:"""
                
                # Make LLM call with system message
                # Use higher token limit (8000) to accommodate combining multiple user messages
                # into a comprehensive extended task description
                max_tokens = 8000
                if hasattr(client, 'chat_completions_create'):
                    # CodexClient
                    response = client.chat_completions_create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_message},
                            {"role": "user", "content": user_prompt}
                        ],
                        max_completion_tokens=max_tokens,
                        temperature=temperature,  # Use original temperature (model may not support modification)
                        timeout=60
                    )
                else:
                    # Standard OpenAI-compatible client
                    response = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system_message},
                            {"role": "user", "content": user_prompt}
                        ],
                        max_completion_tokens=max_tokens,
                        temperature=temperature,  # Use original temperature (model may not support modification)
                        timeout=60
                    )
            
                # Get the extended task using the proper helper function
                if hasattr(response, 'choices') and len(response.choices) > 0:
                    choice = response.choices[0]
                    message = choice.message
                    
                    # Check for refusal first
                    has_refusal = hasattr(message, 'refusal') and message.refusal
                    if has_refusal:
                        print(f"  ⚠️  LLM returned refusal (attempt {attempt + 1}): {message.refusal[:200]}...")
                    
                    # Check finish_reason first to provide better diagnostics
                    finish_reason = getattr(choice, 'finish_reason', None)
                    if finish_reason == 'length':
                        print(f"  ⚠️  Response truncated due to token limit (attempt {attempt + 1}). Consider increasing max_completion_tokens if this persists.")
                    
                    extended_task = get_message_content_or_refusal(message).strip()
                    
                    # If empty, try to get content directly - handle different formats
                    if not extended_task or len(extended_task) < 10:
                        if hasattr(message, 'content') and message.content is not None:
                            content_value = message.content
                            # Handle list format (Anthropic style)
                            if isinstance(content_value, list):
                                # Extract text from list of content blocks
                                text_parts = []
                                for block in content_value:
                                    if isinstance(block, dict):
                                        if block.get('type') == 'text' and block.get('text'):
                                            text_parts.append(block.get('text'))
                                        elif 'text' in block:
                                            text_parts.append(str(block['text']))
                                    elif isinstance(block, str):
                                        text_parts.append(block)
                                if text_parts:
                                    extended_task = ' '.join(text_parts).strip()
                                    print(f"  ✓ Extracted content from list format ({len(extended_task)} chars)")
                            elif isinstance(content_value, str):
                                extended_task = content_value.strip()
                            else:
                                extended_task = str(content_value).strip()
                        
                        # If still empty, log detailed debug info
                        if not extended_task or len(extended_task) < 10:
                            print(f"  ⚠️  LLM returned empty response (attempt {attempt + 1}), finish_reason={finish_reason}")
                            if finish_reason == 'length':
                                print(f"  💡 Response was truncated. The extended task may be incomplete. Retrying with different prompt...")
                            if hasattr(message, '__dict__'):
                                print(f"  🔍 Debug: message attributes: {list(message.__dict__.keys())}")
                                for key, value in message.__dict__.items():
                                    if key not in ['content', 'refusal'] and value and isinstance(value, str):
                                        print(f"  🔍 Debug: found alternative field '{key}': {repr(value)[:100]}")
                else:
                    extended_task = ""
                    print(f"  ⚠️  LLM response has no choices (attempt {attempt + 1})")
                
                # If LLM returned empty or very short, try to extract from response structure
                if not extended_task or len(extended_task) < 10:
                    # Try alternative extraction methods
                    if hasattr(response, 'choices') and len(response.choices) > 0:
                        choice = response.choices[0]
                        # Try getting content directly
                        if hasattr(choice, 'message'):
                            msg = choice.message
                            if hasattr(msg, 'content') and msg.content:
                                extended_task = str(msg.content).strip()
                            elif hasattr(msg, 'text'):  # Some clients use 'text'
                                extended_task = str(msg.text).strip()
                    
                    # If still empty and this is not the last attempt, continue to retry
                    if (not extended_task or len(extended_task) < 10) and attempt < max_attempts - 1:
                        print(f"  ⚠️  LLM returned empty response (attempt {attempt + 1}), retrying...")
                        continue
                    
                    # If still empty on last attempt, log and fallback
                    if not extended_task or len(extended_task) < 10:
                        print(f"  ⚠️  LLM returned empty or very short response ({len(extended_task)} chars) after {attempt + 1} attempt(s). Response structure: {type(response).__name__}")
                        if hasattr(response, 'choices'):
                            print(f"  ⚠️  Number of choices: {len(response.choices)}")
                            if len(response.choices) > 0:
                                choice = response.choices[0]
                                print(f"  ⚠️  Choice finish_reason: {getattr(choice, 'finish_reason', 'N/A')}")
                                if hasattr(choice, 'message'):
                                    msg = choice.message
                                    print(f"  ⚠️  Message has content: {hasattr(msg, 'content') and msg.content is not None}")
                                    print(f"  ⚠️  Message has refusal: {hasattr(msg, 'refusal') and msg.refusal is not None}")
                        
                        # Check for contradictions and use original first_input
                        print(f"  ⚠️  Checking for contradictions...")
                        has_contradiction = self._check_user_message_contradictions(messages, first_input)
                        if has_contradiction:
                            print(f"  ⚠️  Contradiction detected. Using original first_input only.")
                            return first_input
                        else:
                            print(f"  ✓ No contradiction detected. Using original first_input.")
                            return first_input
                else:
                    print(f"  ✓ Created extended task description ({len(extended_task)} chars) on attempt {attempt + 1}")
                    return extended_task
                    
            except Exception as e:
                if attempt < max_attempts - 1:
                    print(f"  ⚠️  Error on attempt {attempt + 1}: {e}. Retrying...")
                    continue
                else:
                    print(f"  ⚠️  Error creating extended task after {attempt + 1} attempts: {e}. Checking for contradictions...")
                    # Fall through to outer exception handler
                    break
        
        # If we get here without returning, all attempts failed - fallback to contradiction check
        if 'extended_task' not in locals() or not extended_task or len(extended_task) < 10:
            print(f"  ⚠️  All attempts failed to generate extended task. Checking for contradictions...")
            try:
                has_contradiction = self._check_user_message_contradictions(messages, first_input)
                if has_contradiction:
                    print(f"  ⚠️  Contradiction detected. Using original first_input only.")
                    return first_input
                else:
                    print(f"  ✓ No contradiction detected. Using original first_input.")
                    return first_input
            except Exception as e2:
                print(f"  ⚠️  Error checking contradictions: {e2}. Using original first_input.")
                return first_input
    
    def _convert_tau_sq_messages_to_openai_format(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert tau-sq format messages to OpenAI format for compatibility with evaluations.
        
        Tau-sq format:
        - Assistant messages: {role: "assistant", tool_calls: [{id, name, arguments: dict, requestor}]}
        - Tool responses: {id, role: "tool", content: str, requestor, error}
        
        OpenAI format:
        - Assistant messages: {role: "assistant", tool_calls: [{id, type: "function", function: {name, arguments: "json_string"}}]}
        - Tool responses: {role: "tool", tool_call_id: str, name: str, content: str}
        
        Args:
            messages: List of messages in tau-sq format
            
        Returns:
            List of messages in OpenAI format
        """
        converted_messages = []
        
        # Build a mapping of tool_call_id -> tool_name from assistant messages
        tool_call_id_to_name = {}
        for message in messages:
            if message.get("role") == "assistant" and "tool_calls" in message:
                tool_calls = message.get("tool_calls")
                # Handle None case - if tool_calls is None, skip it
                if tool_calls is None:
                    continue
                # Ensure it's a list
                if not isinstance(tool_calls, list):
                    continue
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict):
                        tool_id = tool_call.get("id", "")
                        # Check both formats
                        if "function" in tool_call:
                            tool_name = tool_call["function"].get("name", "")
                        else:
                            tool_name = tool_call.get("name", "")
                        if tool_id and tool_name:
                            tool_call_id_to_name[tool_id] = tool_name
        
        for message in messages:
            converted_message = message.copy()
            role = message.get("role", "")
            
            # Convert assistant messages with tool_calls
            # Note: In tau-sq format, when tool_calls is null, content is not null (text response)
            # When tool_calls exists, content is null (tool call response)
            if role == "assistant" and "tool_calls" in message:
                tool_calls = message.get("tool_calls")
                # Handle null, empty list, or list with tool calls
                if tool_calls is None:
                    # tool_calls is null means this is a text response (content is not null)
                    # Keep message as is, no conversion needed
                    pass
                elif isinstance(tool_calls, list) and tool_calls:
                    converted_tool_calls = []
                    
                    for tool_call in tool_calls:
                        if isinstance(tool_call, dict):
                            # Check if already in OpenAI format (has "function" key)
                            if "function" in tool_call:
                                # Already in OpenAI format, keep as is
                                converted_tool_calls.append(tool_call)
                            else:
                                # Convert from tau-sq format to OpenAI format
                                tool_id = tool_call.get("id", "")
                                tool_name = tool_call.get("name", "")
                                tool_args = tool_call.get("arguments", {})
                                
                                # Convert arguments dict to JSON string
                                if isinstance(tool_args, dict):
                                    arguments_str = json.dumps(tool_args)
                                elif isinstance(tool_args, str):
                                    arguments_str = tool_args
                                else:
                                    arguments_str = json.dumps({})
                                
                                converted_tool_calls.append({
                                    "id": tool_id,
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": arguments_str
                                    }
                                })
                    
                    # Set the converted tool_calls
                    converted_message["tool_calls"] = converted_tool_calls
                    # Preserve content if it exists (case 3: text + calls)
                    # If content doesn't exist, set it to None (case 2: calls only)
                    # This preserves the original message structure from tau-sq format
                    if "content" not in message or message.get("content") is None:
                        converted_message["content"] = None
                    # else: keep the existing content (case 3: both text and calls)
                elif isinstance(tool_calls, list) and not tool_calls:
                    # Empty list, keep as is
                    pass
            
            # Convert tool response messages
            # Note: Tool responses are separate messages with role: "tool" (not assistant)
            elif role == "tool" or ("role" not in message and "id" in message and message.get("content") is not None):
                # Tau-sq format: {id, role: "tool", content, requestor, error, ...}
                # OpenAI format: {role: "tool", tool_call_id: id, name: str, content: str}
                
                tool_id = message.get("id", "")
                tool_content = message.get("content", "")
                
                # Try to get tool name from mapping or message
                tool_name = message.get("name") or tool_call_id_to_name.get(tool_id, "unknown")
                
                # Create OpenAI format tool response, preserving all other metadata fields
                converted_message = {
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "name": tool_name,
                    "content": tool_content
                }
                
                # Preserve all other fields from original message (turn_idx, timestamp, cost, usage, raw_data, error, requestor, etc.)
                # These will be ignored by evaluations but preserved for debugging/analysis
                # Note: We exclude "id" since we've converted it to "tool_call_id", and exclude "role", "name", "content" since we've set them
                for key, value in message.items():
                    if key not in ["id", "role", "name", "content"]:  # Don't overwrite converted fields
                        converted_message[key] = value
            
            converted_messages.append(converted_message)
        
        return converted_messages
    
    def _process_trace(self, trace_data: Any, index: int, shared_state: SharedState) -> Dict[str, Any]:
        """Process a single simulation and create test run data."""
        simulation = trace_data
        
        # Get simulation messages
        sim_messages = simulation.get('messages', [])
        
        # Convert tau-sq format messages to OpenAI format for evaluation compatibility
        converted_messages = self._convert_tau_sq_messages_to_openai_format(sim_messages)
        
        # Prepend system message to messages
        system_prompt, _ = self._extract_system_prompt_and_tools()
        messages_with_system = [
            {"role": "system", "content": system_prompt}
        ] + converted_messages
        
        # Extract first input
        first_input = self._extract_first_input(sim_messages)
        
        # Create extended task from all user messages
        # This combines all user messages into a comprehensive task description
        # that includes all requirements and details from the entire conversation
        extended_first_input = self._create_extended_task_from_all_user_messages(sim_messages, first_input)
        
        # Get task info early to check for initial_state and known_info
        task_id = simulation.get('task_id')
        tasks = {task['id']: task for task in self.input_data['tasks']}
        task_info = tasks.get(task_id, {})
        
        # Get initial_state and known_info from task (tau-sq format provides these)
        task_initial_state = task_info.get('initial_state')
        task_known_info = task_info.get('user_scenario', {}).get('instructions', {}).get('known_info', '')
        
        # Build init_state: initial_state + known_info if initial_state exists, otherwise just known_info
        if task_initial_state is not None and task_initial_state != "":
            # Combine initial_state and known_info
            if task_known_info:
                final_init_state = f"{task_initial_state}\n{task_known_info}"
                print(f"  Using initial_state + known_info from tau-sq task (task_id: {task_id})")
            else:
                final_init_state = task_initial_state
                print(f"  Using initial_state from tau-sq task (task_id: {task_id})")
        elif task_known_info:
            # Use known_info when initial_state is null
            final_init_state = task_known_info
            print(f"  Using known_info as init_state from tau-sq task (task_id: {task_id}, initial_state was null)")
        else:
            # Fallback: generate init_state if neither is available
            print(f"  No initial_state or known_info in tau-sq task (task_id: {task_id}), will generate one")
            final_init_state = None  # Will be set from augmentation below
        
        # Create initial test object for augmentation
        # Use extended_first_input instead of first_input so fini_state/plan generation
        # has access to all requirements from all user messages
        test_for_augmentation = {
            "first_input": extended_first_input,  # Use extended task instead of just first message
            "technique": "tau_sq_imported",  # Mark as tau-sq imported trace
            "messages": messages_with_system,  # Include full conversation history for use with conversation history flags
        }
        
        # If we have init_state from tau-sq, set it in the test object before augmentation
        # This allows init_fini technique to detect it and skip generation, using it for fini_state instead
        if final_init_state is not None:
            test_for_augmentation["init_state"] = final_init_state
            print(f"  Pre-setting init_state in test object for augmentation (tau-sq data will be used)")
        
        # Enable conversation history flags by default for tau-sq imports
        # This allows plan and fini_state generation to use specific values discovered during the conversation
        if os.getenv("PLAN_USE_CONVERSATION_HISTORY") is None:
            os.environ["PLAN_USE_CONVERSATION_HISTORY"] = "true"
            print(f"  Enabled PLAN_USE_CONVERSATION_HISTORY by default for tau-sq import")
        if os.getenv("INIT_FINI_USE_CONVERSATION_HISTORY") is None:
            os.environ["INIT_FINI_USE_CONVERSATION_HISTORY"] = "true"
            print(f"  Enabled INIT_FINI_USE_CONVERSATION_HISTORY by default for tau-sq import")
        
        # Augment test with modular techniques (plan, init_state, fini_state)
        # If init_state was pre-set, init_fini will detect it and use it instead of generating
        # The extended_first_input will be used for fini_state and plan generation
        # Conversation history will be used if flags are enabled (enabled by default for tau-sq)
        augmented_test = self._augment_test_with_techniques(
            test_for_augmentation,
            shared_state
        )
        
        # Use task's initial_state/known_info if available, otherwise use generated one
        if final_init_state is None:
            final_init_state = augmented_test.get("init_state", "")
            print(f"  Using generated init_state (no tau-sq initial_state or known_info available)")
        else:
            # Ensure we use the tau-sq init_state (init_fini should have preserved it, but double-check)
            augmented_test["init_state"] = final_init_state
        
        # Get model name from agent info
        model_name = self.input_data['info'].get('agent_info', {}).get('llm', 'unknown')
        
        # Create test run data
        test_run_data = {
            "trace_id": f"tau_sq_sim_{simulation.get('id', index)}",
            "timestamp": time.time(),
            "provider": "tau-sq",
            "model": model_name,
            "temperature": 0.0,
            "metadata": {
                "imported_from": str(self.input_file),
                "simulation_index": index,
                "original_simulation_id": simulation.get('id'),
                "is_tau_sq": True
            },
            "used_failure_tool": False,
            "used_completion_tool": False,
            "first_action_failure": False,
            "messages": messages_with_system,
            "first_input": first_input,  # Keep original first_input in test_run_data for reference
            "extended_first_input": extended_first_input,  # Store extended task for analysis
            "init_state": final_init_state,
            "fini_state": augmented_test.get("fini_state", ""),
            "plan": augmented_test.get("plan", ""),
            # Include all analysis data dynamically
            **{key: shared_state.get(key, []) for key in shared_state.keys()},
            # Add tau-sq specific evaluation fields
            "tau_sq_evaluation": {
                "reward": simulation.get('reward_info', {}).get('reward'),
                "db_check": simulation.get('reward_info', {}).get('db_check'),
                "action_checks": simulation.get('reward_info', {}).get('action_checks'),
                "nl_assertions": simulation.get('reward_info', {}).get('nl_assertions'),
                "communicate_checks": simulation.get('reward_info', {}).get('communicate_checks'),
                "reward_breakdown": simulation.get('reward_info', {}).get('reward_breakdown'),
                "reward_basis": simulation.get('reward_info', {}).get('reward_basis'),
                "info": simulation.get('reward_info', {}).get('info')
            },
            "tau_sq_metadata": {
                "task_id": task_id,
                "trial": simulation.get('trial'),
                "seed": simulation.get('seed'),
                "termination_reason": simulation.get('termination_reason'),
                "duration": simulation.get('duration'),
                "agent_cost": simulation.get('agent_cost'),
                "user_cost": simulation.get('user_cost'),
                "start_time": simulation.get('start_time'),
                "end_time": simulation.get('end_time'),
                "timestamp": simulation.get('timestamp')
            },
            "tau_sq_task": task_info
        }
        
        return test_run_data
    
    def create_shared_state_file(self, shared_state: SharedState):
        """Create shared_state.json file with all analysis data including tau-sq metadata."""
        import json
        
        shared_state_data = {
            "system_prompt": shared_state.get("system_prompt", ""),
            "tools": shared_state.get("tools", []),
            "artifact_dir": str(self.artifact_dir),
            # Include all analysis data dynamically
            **{key: shared_state.get(key, []) for key in shared_state.keys()},
            # Add tau-sq specific metadata
            "tau_sq_info": self.input_data.get('info', {}),
            "tau_sq_tasks": self.input_data.get('tasks', [])
        }
        
        shared_state_file = self.artifact_dir / "shared_state.json"
        with open(shared_state_file, 'w', encoding='utf-8') as f:
            json.dump(shared_state_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved shared_state.json")
