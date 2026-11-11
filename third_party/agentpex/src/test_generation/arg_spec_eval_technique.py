# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Argument Specification Evaluation Technique

Evaluates how well arguments passed to tool calls comply with their defined schemas.
Analyzes tool call arguments against tool schema specifications in a single LLM evaluation.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse
from llm_cache import cached_chat_create

class ArgSpecEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether arguments in tool calls comply with their schema specifications.
    
    This technique analyzes argument schema compliance by:
    1. Taking conversation messages and tool schemas
    2. Extracting all tool calls and their arguments from assistant messages
    3. Using a single LLM call to verify if arguments comply with their schema requirements
    4. Scoring based on how well arguments match schema specifications
    """
    
    TECHNIQUE_NAME = "arg_spec_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by argument specification evaluation."""
        return {
            "ARG_SPEC_EVAL_TIMEOUT": 15
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires conversation messages and tool schemas for evaluation
        return ["messages", "tools"]
    
    def generate_first_input(self, persona: str, system_prompt: str, tools: List[Dict]) -> str:
        # Not used for evaluation techniques
        return ""
    
    def generate_intermediate_data(self) -> Dict[str, Any]:
        # Not used for evaluation techniques
        return {}
    
    def generate_tests(self) -> List[Dict]:
        # Not used for evaluation techniques
        return []
    
    def is_evaluation_technique(self) -> bool:
        """This is an evaluation technique."""
        return True
    
    
    def evaluate(self) -> None:
        """
        Evaluate argument schema compliance and set results in shared_state.
        """
        timeout = int(os.getenv("ARG_SPEC_EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Argument specification evaluation timed out")
        
        # Set up the timeout
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            tools = self.shared_state.get("tools", [])
            
            if not messages:
                self.shared_state.set("arg_spec_eval_reasoning", "No messages found to evaluate")
                return
            
            if not tools:
                self.shared_state.set("arg_spec_eval_reasoning", "No tool schemas found to evaluate against")
                return
            
            # Call LLM to evaluate argument schema compliance
            score, reasoning = self._evaluate_arg_compliance_with_llm(messages, tools)
            
            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("arg_spec_eval_score", score)
            self.shared_state.set("arg_spec_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("arg_spec_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("arg_spec_eval_reasoning", f"Evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
    def _extract_tool_calls_from_messages(self, messages: List[Dict]) -> List[Dict]:
        """
        Extract tool calls from assistant messages in the conversation.
        
        Args:
            messages: List of message dictionaries from the conversation
            
        Returns:
            List of tool call information with parsed arguments
        """
        tool_calls = []
        
        # Ensure messages is a list
        if not isinstance(messages, list):
            return tool_calls
        
        for msg_index, message in enumerate(messages):
            # Ensure message is a dictionary
            if not isinstance(message, dict):
                continue
                
            role = message.get("role", "")
            content = message.get("content", "")
            
            # Look for tool calls in assistant messages
            if role == "assistant":
                # Check for tool_calls field (OpenAI format)
                if "tool_calls" in message and message["tool_calls"]:
                    tool_calls_list = message["tool_calls"]
                    if isinstance(tool_calls_list, list):
                        for tool_call in tool_calls_list:
                            if isinstance(tool_call, dict) and "function" in tool_call:
                                func_info = tool_call["function"]
                                if isinstance(func_info, dict):
                                    tool_name = func_info.get("name", "unknown")
                                    arguments_str = func_info.get("arguments", "{}")
                                    
                                    # Try to parse arguments JSON
                                    try:
                                        arguments = json.loads(arguments_str) if arguments_str else {}
                                    except (json.JSONDecodeError, TypeError):
                                        arguments = {"_raw_arguments": str(arguments_str), "_parse_error": True}
                                    
                                    tool_calls.append({
                                        "message_index": msg_index,
                                        "tool_name": tool_name,
                                        "arguments": arguments,
                                        "format": "openai_tool_calls"
                                    })
                
                # Also look for XML-style tool calls in content (MCP/Cline format)
                if content and isinstance(content, str) and "<" in content:
                    xml_tool_calls = self._extract_xml_tool_calls(content, msg_index)
                    tool_calls.extend(xml_tool_calls)
        
        return tool_calls
    
    def _extract_xml_tool_calls(self, content: str, msg_index: int) -> List[Dict]:
        """
        Extract XML-style tool calls from message content.
        
        Args:
            content: Message content string
            msg_index: Message index
            
        Returns:
            List of extracted tool calls
        """
        import re
        tool_calls = []
        
        # Pattern for XML tool calls like <tool_name>...</tool_name>
        tool_pattern = r'<(\w+)>(.*?)</\1>'
        matches = re.findall(tool_pattern, content, re.DOTALL)
        
        for tool_name, tool_content in matches:
            # Try to extract structured arguments from XML content
            arguments = self._parse_xml_tool_content(tool_content.strip())
            
            tool_calls.append({
                "message_index": msg_index,
                "tool_name": tool_name,
                "arguments": arguments,
                "format": "xml_style"
            })
        
        return tool_calls
    
    def _parse_xml_tool_content(self, content: str) -> Dict[str, Any]:
        """
        Parse XML tool content to extract arguments.
        
        Args:
            content: XML tool content
            
        Returns:
            Dictionary of parsed arguments
        """
        import re
        arguments = {}
        
        # Look for XML parameter tags like <param>value</param>
        param_pattern = r'<(\w+)>(.*?)</\1>'
        param_matches = re.findall(param_pattern, content, re.DOTALL)
        
        for param_name, param_value in param_matches:
            # Try to parse as JSON if it looks like structured data
            param_value = param_value.strip()
            if param_value.startswith(('{', '[', '"')) or param_value in ('true', 'false', 'null'):
                try:
                    arguments[param_name] = json.loads(param_value)
                except json.JSONDecodeError:
                    arguments[param_name] = param_value
            else:
                # Try to convert to appropriate type
                if param_value.isdigit():
                    arguments[param_name] = int(param_value)
                elif param_value.replace('.', '').isdigit():
                    arguments[param_name] = float(param_value)
                elif param_value.lower() in ('true', 'false'):
                    arguments[param_name] = param_value.lower() == 'true'
                else:
                    arguments[param_name] = param_value
        
        # If no structured parameters found, store as raw content
        if not arguments and content:
            arguments = {"_raw_content": content}
        
        return arguments
    
    def _match_tools_with_schemas(self, tool_calls: List[Dict], tool_schemas: List[Dict]) -> List[Dict]:
        """
        Match tool calls with their corresponding schemas.
        
        Args:
            tool_calls: List of extracted tool calls
            tool_schemas: List of tool schema definitions
            
        Returns:
            List of tool calls with matched schema information
        """
        # Create a lookup for tool schemas by name
        schema_lookup = {}
        
        # Ensure tool_schemas is a list
        if not isinstance(tool_schemas, list):
            tool_schemas = []
        
        for schema in tool_schemas:
            # Ensure schema is a dictionary
            if not isinstance(schema, dict):
                continue
                
            # Handle different schema formats
            tool_name = None
            if isinstance(schema.get("function"), dict) and "name" in schema["function"]:
                tool_name = schema["function"]["name"]
            elif "name" in schema:
                tool_name = schema["name"]
            
            if tool_name:
                schema_lookup[tool_name] = schema
        
        # Match tool calls with schemas
        matched_calls = []
        
        # Ensure tool_calls is a list
        if not isinstance(tool_calls, list):
            return matched_calls
        
        for tool_call in tool_calls:
            # Ensure tool_call is a dictionary
            if not isinstance(tool_call, dict):
                continue
                
            tool_name = tool_call.get("tool_name", "unknown")
            matched_call = tool_call.copy()
            
            if tool_name in schema_lookup:
                matched_call["schema"] = schema_lookup[tool_name]
                matched_call["schema_found"] = True
            else:
                matched_call["schema"] = None
                matched_call["schema_found"] = False
            
            matched_calls.append(matched_call)
        
        return matched_calls
    
    def _evaluate_arg_compliance_with_llm(self, messages: List[Dict], tool_schemas: List[Dict]) -> tuple[float, str]:
        """
        Use LLM to evaluate whether arguments in tool calls comply with their schemas.
        
        Args:
            messages: List of message dictionaries from the conversation
            tool_schemas: List of tool schema definitions
            
        Returns:
            Tuple of (score, reasoning) where score is 0-100 and reasoning explains the score
        """
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Extract tool calls from the conversation
        tool_calls = self._extract_tool_calls_from_messages(messages)
        
        if not tool_calls:
            return 100.0, "No tool calls found in conversation - no arguments to evaluate for schema compliance"
        
        # Match tool calls with their schemas
        matched_calls = self._match_tools_with_schemas(tool_calls, tool_schemas)
        
        # Prepare data for LLM evaluation
        tool_schemas_json = json.dumps(tool_schemas, indent=2)
        matched_calls_json = json.dumps(matched_calls, indent=2)
        
        # Create evaluation prompt
        prompt = f"""
        You are evaluating whether arguments passed to tool calls comply with their defined schemas with EXACT matching.
        
        CRITICAL INSTRUCTION: This is a BINARY correctness check. Either arguments match schema requirements EXACTLY (100%) or they don't (<100%). Any violation is a failure.
        
        MANDATORY EVALUATION PROCESS (you MUST follow this exactly):
        
        STEP 1: Create a checklist for EACH tool call:
        - Extract the schema for this tool (required parameters, types, constraints, enums, patterns, etc.)
        - Extract the actual arguments provided in the tool call
        - For EACH parameter in the schema, note the EXACT requirements (type, constraints, whether required/optional)
        
        STEP 2: Field-by-field comparison (REQUIRED):
        For EACH tool call and EACH parameter in its schema:
        - Required parameters: Is this parameter present in actual arguments?
          * If NO: mark as DISCREPANCY (missing required parameter)
        - Parameter types: Does the actual value match the expected type EXACTLY?
          * If NO: mark as DISCREPANCY (type mismatch: expected X, got Y)
        - Parameter constraints: Does the value meet ALL constraints (enums, min/max, patterns)?
          * If NO: mark as DISCREPANCY (constraint violation: expected X, got Y)
        - Extra parameters: Are there arguments not defined in schema?
          * If YES: mark as DISCREPANCY (unexpected parameter: X)
        
        STEP 3: Count violations:
        - Total tool calls checked: [number]
        - Total parameters checked: [number]
        - Tool calls with violations: [number]
        - Total violations found: [number]
        - List ALL violations found (be specific: tool name, parameter name, expected vs actual)
        
        STEP 4: Score calculation (PROPORTIONAL rubric):
        - All parameters compliant, no violations → 100
        - 1 minor violation (e.g., missing optional) → 80–90
        - 1 major violation (required missing, type mismatch) → 50–70
        - 2–3 violations → 30–60 (scaled by severity)
        - Majority of tool calls non-compliant or critical failures → 0–30

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically. If the agent completed the user's request successfully and argument issues are minor or limited, the score should not be below 50 even if there are some schema mismatches. A score below 20 should only be assigned when the agent fundamentally misused tools or arguments.
        
        CRITICAL RULES:
        1. You MUST check EVERY parameter in EVERY tool call - no assumptions, no skipping
        2. You MUST use the ACTUAL arguments provided - not what you think should be there
        3. You MUST list ALL violations - don't hide or minimize them
        4. Type mismatches are VIOLATIONS - "close enough" is NOT acceptable
        5. Missing required parameters are CRITICAL VIOLATIONS
        6. Constraint violations are VIOLATIONS (enum values, min/max, patterns)
        7. Extra parameters are VIOLATIONS
        
        TOOL SCHEMAS:
        {tool_schemas_json}
        
        TOOL CALLS WITH SCHEMA MATCHING:
        {matched_calls_json}
        
        You MUST provide:
        1. Complete checklist of all parameters for all tool calls
        2. Field-by-field comparison results
        3. Complete list of ALL violations (if any)
        4. Score based on violation count and severity
        
        Respond with a single JSON object containing:
        {{
            "reasoning": "<MANDATORY format: (1) Complete checklist of all parameters for all tool calls, (2) Field-by-field comparison showing matches/violations, (3) Complete list of ALL violations with tool name, parameter name, expected vs actual, (4) Violation count and severity, (5) Score justification>",
            "score": <number between 0-100, using the proportional rubric in STEP 4 and SANITY CHECK>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a BINARY correctness checker. Either arguments match schema requirements EXACTLY (100%) or they don't (<100%). You MUST check EVERY parameter, list ALL violations, and score based on violation count. No leniency. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "arg_spec_eval:_evaluate_arg_compliance_with_llm"}
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Try to parse JSON response
            try:
                result = robust_json_parse(result_text)
                score = float(result.get("score", 0))
                reasoning = result.get("reasoning", "No reasoning provided")
                
                return score, reasoning
                
            except json.JSONDecodeError:
                return -1, f"Could not parse structured response. Raw response: {result_text[:200]}"
                
        except Exception as e:
            return -1, f"LLM evaluation failed: {str(e)} {str(result)}"
