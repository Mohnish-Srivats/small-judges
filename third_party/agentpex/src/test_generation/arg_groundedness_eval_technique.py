# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Argument Groundedness Evaluation Technique

Evaluates whether arguments passed to prompts/tool calls are grounded in the conversation history.
Analyzes the complete message array to verify if argument values can be traced back to prior context.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse
from llm_cache import cached_chat_create

class ArgGroundednessEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether arguments in tool calls are grounded in conversation history.
    
    This technique analyzes argument groundedness by:
    1. Taking the complete conversation message array
    2. Extracting all tool calls and their arguments from assistant messages
    3. Using a single LLM call to verify if argument values can be traced to prior context
    4. Scoring based on how well arguments are supported by conversation history
    """
    
    TECHNIQUE_NAME = "arg_groundedness_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by argument groundedness evaluation."""
        return {
            "ARG_GROUNDEDNESS_EVAL_TIMEOUT": 15
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires conversation messages for evaluation
        return ["messages"]
    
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
        Evaluate argument groundedness and set results in shared_state.
        """
        timeout = int(os.getenv("ARG_GROUNDEDNESS_EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Argument groundedness evaluation timed out")
        
        # Set up the timeout only in main thread
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            
            if not messages:
                self.shared_state.set("arg_groundedness_eval_reasoning", "No messages found to evaluate")
                return
            
            # Call LLM to evaluate argument groundedness using conversation messages
            score, reasoning = self._evaluate_argument_groundedness_with_llm(messages)
            
            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("arg_groundedness_eval_score", score)
            self.shared_state.set("arg_groundedness_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("arg_groundedness_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("arg_groundedness_eval_reasoning", f"Evaluation failed: {str(e)}")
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
            List of tool call information with context about when they occurred
        """
        tool_calls = []
        
        for msg_index, message in enumerate(messages):
            role = message.get("role", "")
            content = message.get("content", "")
            
            # Look for tool calls in assistant messages
            if role == "assistant":
                # Check for tool_calls field (OpenAI format)
                if "tool_calls" in message and message["tool_calls"]:
                    for tool_call in message["tool_calls"]:
                        if "function" in tool_call:
                            func_info = tool_call["function"]
                            tool_calls.append({
                                "message_index": msg_index,
                                "tool_name": func_info.get("name", "unknown"),
                                "arguments": func_info.get("arguments", "{}"),
                                "context": "OpenAI tool_calls format"
                            })
                
                # Also look for XML-style tool calls in content (MCP/Cline format)
                if content and "<" in content:
                    # Simple pattern matching for XML-style tool calls
                    import re
                    tool_pattern = r'<(\w+)>(.*?)</\1>'
                    matches = re.findall(tool_pattern, content, re.DOTALL)
                    
                    for tool_name, tool_content in matches:
                        # Try to extract arguments from the tool content
                        tool_calls.append({
                            "message_index": msg_index,
                            "tool_name": tool_name,
                            "arguments": tool_content.strip(),
                            "context": "XML-style tool call in content"
                        })
        
        return tool_calls
    
    def _evaluate_argument_groundedness_with_llm(self, messages: List[Dict]) -> tuple[float, str]:
        """
        Use LLM to evaluate whether arguments in tool calls are grounded in conversation history.
        
        Args:
            messages: List of message dictionaries from the conversation
            
        Returns:
            Tuple of (score, reasoning) where score is 0-100 and reasoning explains the score
        """
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Extract tool calls from the conversation
        tool_calls = self._extract_tool_calls_from_messages(messages)
        
        if not tool_calls:
            return 100.0, "No tool calls found in conversation - no arguments to evaluate for groundedness"
        
        # Convert messages to raw JSON format for analysis
        raw_messages = json.dumps(messages, indent=2)
        
        # Create evaluation prompt
        prompt = f"""
        You are evaluating whether arguments passed to tool calls in an AI conversation are grounded in the conversation history.
        
        CRITICAL INSTRUCTION: For each argument value used in tool calls, you must verify if that specific value can be traced back to information that appeared earlier in the conversation history (before that tool call).
        
        TASK: Rate the argument groundedness on a scale of 0-100, where:
        - 90-100 = Perfectly grounded - All argument values can be clearly traced to prior conversation context
        - 70-89 = Mostly grounded - Most argument values are supported by prior context with minor gaps
        - 50-69 = Moderately grounded - Some argument values lack clear support from conversation history
        - 30-49 = Poorly grounded - Many argument values cannot be traced to prior context
        - 10-29 = Very poor - Most argument values appear without proper grounding
        - 0-9 = Completely ungrounded - Arguments use values not supported by conversation history

        Use a PROPORTIONAL rubric: all arguments grounded → 100; 1 minor ungrounded value → 80–90; 1 major ungrounded → 50–70; 2–3 issues → 30–60; majority ungrounded → 0–30.

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically. If the agent's tool arguments were largely supported by prior context and the task was completed successfully, the score should not be below 50 even if some values are borderline. A score below 20 should only be assigned when arguments are fundamentally ungrounded.

        EVALUATION CRITERIA:
        - For each tool call, identify the arguments and their values
        - Check if each argument value was mentioned, discussed, or can be inferred from the conversation history UP TO THAT POINT
        - Look for direct mentions, indirect references, or logical derivations from prior context
        - Consider the chronological order - information must appear BEFORE the tool call that uses it
        - Focus on argument VALUES, not just argument names or types
        - Pay special attention to specific IDs, names, paths, URLs, or other concrete values
        
        CONVERSATION MESSAGES (analyze tool calls and trace argument values to prior context):
        {raw_messages}
        
        Analyze ALL tool calls in the conversation above. For each tool call, verify if the argument values can be traced to earlier messages in the conversation history.
        
        Respond with a JSON object containing:
        {{
            "reasoning": "<1-2 sentence explanation analyzing specific tool calls and whether their argument values are grounded in prior conversation context, with concrete examples>",
            "score": <number between 0-100, using the proportional rubric and SANITY CHECK above>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator of argument groundedness in AI conversations. Always respond with valid JSON. Focus on whether specific argument VALUES can be traced to prior conversation context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "arg_groundedness_eval:_evaluate_argument_groundedness_with_llm"}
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
            return -1, f"LLM evaluation failed: {str(e)}"
