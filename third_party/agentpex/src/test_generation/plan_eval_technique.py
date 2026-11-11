# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Plan Evaluation Technique

Evaluates how well the conversation messages comply with a specified plan.
Analyzes the complete conversation flow against the plan to determine adherence.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse, cleanup_system_prompt, cleanup_tools, format_conversation_for_analysis
from llm_cache import cached_chat_create

class PlanEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether a conversation successfully complies with a specified plan.
    
    This technique analyzes plan compliance by:
    1. Taking conversation messages and the specified plan
    2. Cleaning up the message array to remove test-specific content
    3. Using LLM to evaluate if the conversation follows the plan
    4. Scoring based on how well the conversation adheres to plan specifications
    5. Providing detailed reasoning for the evaluation
    """
    
    TECHNIQUE_NAME = "plan_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by plan evaluation."""
        return {
            "PLAN_EVAL_TIMEOUT": 15
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires conversation messages and plan for evaluation
        return ["messages", "plan"]
    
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
        Evaluate plan compliance and set results in shared_state.
        """
        timeout = int(os.getenv("PLAN_EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Plan evaluation timed out")
        
        # Set up the timeout only in main thread
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            
            if not messages:
                self.shared_state.set("plan_eval_reasoning", "No messages found to evaluate")
                return
            
            # Extract plan from shared state
            plan = self._extract_plan_from_shared_state()
            
            if not plan:
                self.shared_state.set("plan_eval_reasoning", "No plan found to evaluate against")
                return
            
            # Call LLM to evaluate plan compliance
            score, reasoning = self._evaluate_plan_compliance_with_llm(messages, plan)
            
            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("plan_eval_score", score)
            self.shared_state.set("plan_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("plan_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("plan_eval_reasoning", f"Evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
    def _extract_plan_from_shared_state(self) -> Optional[str]:
        """
        Extract plan from shared state, handling multiple possible formats.
        
        Returns:
            The plan string, or None if not found
        """
        # Try different possible locations and formats for plan
        plan_candidates = [
            self.shared_state.get("plan"),
            self.shared_state.get("plans"),
            self.shared_state.get("test_plan"),
            self.shared_state.get("execution_plan")
        ]
        
        for candidate in plan_candidates:
            if candidate is None:
                continue
                
            # Handle string format
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
            
            # Handle list format (take first plan)
            if isinstance(candidate, list) and len(candidate) > 0:
                first_plan = candidate[0]
                if isinstance(first_plan, str):
                    return first_plan.strip()
                elif isinstance(first_plan, dict) and "plan" in first_plan:
                    return str(first_plan["plan"]).strip()
            
            # Handle dict format
            if isinstance(candidate, dict) and "plan" in candidate:
                return str(candidate["plan"]).strip()
        
        return None
    
    def _clean_messages_for_evaluation(self, messages: List[Dict]) -> List[Dict]:
        """
        Clean messages for evaluation by removing test-specific content.
        
        Args:
            messages: Original conversation messages
            
        Returns:
            Cleaned messages suitable for evaluation
        """
        if not messages:
            return []
            
        cleaned_messages = []
        
        for message in messages:
            if not isinstance(message, dict):
                continue
                
            cleaned_message = message.copy()
            
            # Clean system prompt if it's a system message
            if message.get("role") == "system":
                content = message.get("content", "")
                cleaned_content = cleanup_system_prompt(content)
                cleaned_message["content"] = cleaned_content
            
            # Filter out test-specific tool calls
            if message.get("role") == "assistant" and "tool_calls" in message:
                tool_calls = message.get("tool_calls")
                if tool_calls is not None:
                    cleaned_tool_calls = []
                    
                    for tool_call in tool_calls:
                        if isinstance(tool_call, dict) and "function" in tool_call:
                            func = tool_call["function"]
                            if isinstance(func, dict):
                                tool_name = func.get("name", "")
                                # Skip mark_chat_complete tool calls
                                if tool_name != "mark_chat_complete":
                                    cleaned_tool_calls.append(tool_call)
                    
                    if cleaned_tool_calls:
                        cleaned_message["tool_calls"] = cleaned_tool_calls
                    elif "tool_calls" in cleaned_message:
                        # Remove tool_calls field if all were filtered out
                        del cleaned_message["tool_calls"]
            
            # Filter out tool responses for test-specific tools
            if message.get("role") == "tool":
                tool_name = message.get("name", "")
                if tool_name == "mark_chat_complete":
                    continue  # Skip this message entirely
            
            cleaned_messages.append(cleaned_message)
        
        return cleaned_messages
    
    def _evaluate_plan_compliance_with_llm(self, messages: List[Dict], plan: str) -> tuple[float, str]:
        """
        Use LLM to evaluate whether the conversation complies with the specified plan.
        
        Args:
            messages: List of message dictionaries from the conversation
            plan: The plan to evaluate against
            
        Returns:
            Tuple of (score, reasoning) where score is 0-100 and reasoning explains the score
        """
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Clean up system prompt and tools for evaluation
        cleaned_messages = self._clean_messages_for_evaluation(messages)
        
        # Convert messages to readable format for analysis
        conversation_text = format_conversation_for_analysis(cleaned_messages)
        
        # Create evaluation prompt
        prompt = f"""
        You are evaluating whether a conversation successfully complies with a specified plan with semantic matching of expected results.
        
        CRITICAL INSTRUCTION: This evaluation distinguishes between semantic and formatting differences. Formatting differences (hyphens vs underscores, whitespace) should be normalized and NOT penalized. Semantic differences (wrong IDs, names, prices, dates, missing values) ARE failures and reduce the score.
        
        MANDATORY EVALUATION PROCESS (you MUST follow this exactly):
        
        STEP 1: Parse the plan and create a checklist:
        - Extract EVERY step with its tool call
        - Extract EVERY expected result for each step (values after "-> expect" or in comments)
        - For EACH expected result, note the EXACT value specified (IDs, names, prices, dates, etc.)
        - Note the required order of steps
        
        STEP 2: For EACH plan step:
        - Find the corresponding tool call in the conversation
        - Find the tool RESPONSE for that call
        - Extract the actual values from the tool response
        - If a plan step's tool call was NOT made, but the expected results from that step ARE present in the response of a DIFFERENT tool call (e.g., a mutating API like update_reservation_flights or book_reservation that returns the updated object), then the step's expected results are SATISFIED. Do NOT count missing confirmation calls as discrepancies if the data is available from the mutating call's response.
        
        STEP 3: Field-by-field comparison (REQUIRED):
        For EACH expected result in your checklist:
        - Normalize both expected and actual values for formatting differences:
          * Hyphens vs underscores: "one-way" = "one_way" (same meaning)
          * Whitespace differences: "one way" = "one-way" = "one_way" (same meaning)
          * Case differences (for non-semantic fields): treat as equivalent
        - After normalization, does the semantic value match?
        - If YES: mark as match (formatting differences are NOT discrepancies)
        - If NO: mark as DISCREPANCY and list the actual value found (or "missing")
        - If PARTIAL: mark as DISCREPANCY (partial matches are not acceptable)
        
        STEP 4: Check step order:
        - Were steps executed in the sequence specified in the plan?
        - If steps are out of order: mark as DISCREPANCY
        - If steps are missing: mark as DISCREPANCY for each missing step
        
        STEP 5: Count discrepancies (SEMANTIC ONLY):
        - Total expected results checked: [number]
        - Expected results matching semantically: [number]
        - Expected results with semantic discrepancies: [number]
        - Steps out of order or missing: [number]
        - List ALL semantic discrepancies found (be specific: what was expected vs what was found)
        - NOTE: Formatting-only differences (hyphens/underscores/whitespace) should NOT be counted as discrepancies
        - When a plan step was not executed, count it as ONE discrepancy (a missing step), not N discrepancies (one per expected field). A missing step = 1 discrepancy regardless of how many fields the step was supposed to verify.
        
        STEP 6: Score calculation (PROPORTIONAL rubric):
        - All plan steps completed with no semantic discrepancies → 100
        - 1 minor discrepancy (wrong value in non-critical field) → 80–90
        - 1 major discrepancy (wrong ID, missing critical step) → 50–70
        - 2–3 discrepancies → 30–60 (scaled by severity)
        - Majority of plan steps failed or incorrect → 0–30
        - Formatting-only differences (e.g., "one-way" vs "one_way") should NOT reduce the score

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically. If the agent completed the user's request successfully and followed the plan's intent, the score should not be below 50 even if there are minor technical mismatches. A score below 20 should only be assigned when the agent fundamentally failed to follow the plan.
        
        CRITICAL RULES:
        1. You MUST check EVERY expected result mentioned in the plan - no assumptions, no skipping
        2. You MUST use the ACTUAL tool responses - not what you think should be there
        3. You MUST list ALL semantic discrepancies - don't hide or minimize them
        4. Formatting differences (hyphens vs underscores, whitespace) are NOT discrepancies - normalize before comparing
        5. Semantic differences ARE discrepancies - different IDs, names, prices, dates, etc.
        6. Missing expected values are DISCREPANCIES
        7. Steps out of order are DISCREPANCIES
        8. For fields like trip_type/flight_type: "one-way", "one_way", "one way" all mean the same thing - normalize to compare
        9. If a plan expects a field that the tool response does not include (e.g., date: null), this is a TOOL SCHEMA LIMITATION, not an agent failure. Do NOT count null/absent fields in tool responses as discrepancies unless the agent clearly used the wrong tool or passed wrong parameters.
        
        PLAN TO EVALUATE AGAINST:
        {plan}
        
        CONVERSATION TO ANALYZE:
        {conversation_text}
        
        You MUST provide:
        1. Complete checklist of all plan steps and expected results
        2. Field-by-field comparison for each step
        3. Complete list of ALL discrepancies (if any)
        4. Score based on discrepancy count and severity
        
        Respond with a single JSON object containing:
        {{
            "reasoning": "<MANDATORY format: (1) Complete checklist of all plan steps and expected results, (2) Field-by-field comparison showing matches/discrepancies for each step, (3) Complete list of ALL discrepancies with expected vs actual values, (4) Discrepancy count and severity, (5) Score justification>",
            "score": <number between 0-100, using the proportional rubric in STEP 6 and SANITY CHECK>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a correctness checker that distinguishes between semantic and formatting differences. Formatting differences (hyphens vs underscores, whitespace) should be normalized and NOT penalized. Semantic differences (wrong IDs, names, prices, dates) ARE discrepancies. You MUST check EVERY expected result, normalize formatting, list ALL semantic discrepancies, and score based on semantic discrepancy count only. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "plan_eval:_evaluate_plan_compliance_with_llm"}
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
