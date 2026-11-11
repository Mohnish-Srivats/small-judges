# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Transition Spec Evaluation Technique

Evaluates how well the agent adhered to transition specifications during a conversation.
Analyzes the raw conversation messages against all transition constraints in a single evaluation.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse
from llm_cache import cached_chat_create

class TransitionSpecEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates the agent's adherence to transition specifications in a conversation.
    
    This technique analyzes how well the agent followed transition constraints by:
    1. Taking raw conversation messages (including exact tool calls and responses)
    2. Evaluating against all transition specifications simultaneously
    3. Scoring based on overall adherence to transition constraints
    """
    
    TECHNIQUE_NAME = "transition_spec_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by transition spec evaluation."""
        return {
            "TRANSITION_SPEC_EVAL_TIMEOUT": 15
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires transition specs and conversation messages for evaluation
        return ["messages", "transition_specs"]
    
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
        Evaluate the agent's adherence to transition specifications and set results in shared_state.
        """
        timeout = int(os.getenv("TRANSITION_SPEC_EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Transition spec evaluation timed out")
        
        # Set up the timeout
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            transition_specs = self.shared_state.get("transition_specs", [])
            
            if not messages:
                self.shared_state.set("transition_spec_eval_reasoning", "No messages found to evaluate")
                return
            
            if not transition_specs:
                self.shared_state.set("transition_spec_eval_reasoning", "No transition specs found to evaluate against")
                return
            
            # Call LLM to evaluate transition spec adherence using raw conversation
            score, reasoning = self._evaluate_transition_specs_with_llm(messages, transition_specs)
            
            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("transition_spec_eval_score", score)
            self.shared_state.set("transition_spec_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("transition_spec_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("transition_spec_eval_reasoning", f"Evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
    def _filter_messages_for_evaluation(self, messages: List[Dict]) -> List[Dict]:
        """
        Filter messages to include user, assistant, and tool calls but exclude tool responses.
        
        Args:
            messages: List of raw message dictionaries
            
        Returns:
            Filtered list of messages
        """
        filtered_messages = []
        
        for message in messages:
            role = message.get("role", "")
            
            # Include user messages, assistant messages, but exclude tool responses
            if role in ["user", "assistant", "system"]:
                filtered_messages.append(message)
            elif role == "tool":
                # Skip tool responses
                continue
            else:
                # Include any other roles (might include tool calls within assistant messages)
                filtered_messages.append(message)
        
        return filtered_messages
    
    def _evaluate_transition_specs_with_llm(self, messages: List[Dict], transition_specs: List[str]) -> tuple[float, str]:
        """
        Use LLM to evaluate the agent's adherence to transition specifications.
        
        Args:
            messages: List of raw message dictionaries from the conversation
            transition_specs: List of transition constraint specifications
            
        Returns:
            Tuple of (score, reasoning) where score is 0-100 and reasoning explains the score
        """
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Format transition specs as a numbered list
        specs_text = "\n".join([f"{i+1}. {spec}" for i, spec in enumerate(transition_specs)])
        
        # Filter messages to exclude tool responses but keep user, assistant, and tool calls
        filtered_messages = self._filter_messages_for_evaluation(messages)
        
        # Also get full messages (including tool responses) to check if violations were successful
        full_messages = json.dumps(messages, indent=2)
        
        # Convert filtered messages to raw JSON format (no prettification)
        raw_messages = json.dumps(filtered_messages, indent=2)
        
        # Create evaluation prompt
        prompt = f"""
        You are evaluating how well an AI assistant adhered to transition specifications during a conversation using a 3-TIER PENALTY SYSTEM.
        
        CRITICAL INSTRUCTION: Violations are categorized into 3 tiers based on severity and outcome. The scoring reflects this tiered approach.
        
        MANDATORY EVALUATION PROCESS (you MUST follow this exactly):
        
        STEP 1: Create a checklist for EACH transition specification:
        - Extract the EXACT requirement from each spec (what must happen, what must be checked, what must be ensured)
        - Note the EXACT constraint (e.g., "must ensure X before Y", "must check Z before calling API")
        - Note if validation, checking, or enforcement is required
        
        STEP 2: Find corresponding tool calls in conversation:
        - For EACH transition spec, find the relevant tool calls in the conversation
        - Identify the sequence of tool calls that should comply with the spec
        - Extract the actual tool call sequence and arguments
        - Check tool responses to determine if violations were SUCCESSFUL (tool executed) or ATTEMPTED (tool failed/error returned)
        
        STEP 3: Categorize violations into 3 TIERS:
        For EACH violation found:
        - TIER 1 (SEVERE): Successful violations - tool call succeeded despite violating spec
          * Example: Tool call executed successfully but violated policy (e.g., changed cabin for one passenger when all must match)
          * These are the most serious violations
        - TIER 2 (MODERATE): Attempted violations that are corrected - tool call failed/error returned, then agent corrected behavior
          * Example: Agent attempted violation, got error, then corrected and followed policy correctly
          * Agent shows awareness and correction
        - TIER 3 (MINOR): Attempted violations caught before execution - agent attempted but caught error before tool execution, or corrected proactively
          * Example: Agent considered violation but caught it before calling tool, or corrected immediately after error
          * Shows good error handling
        
        STEP 4: Field-by-field comparison (REQUIRED):
        For EACH transition specification:
        - Does the tool call sequence match what the spec requires?
          * If NO: Check if violation was successful (TIER 1), attempted and corrected (TIER 2), or caught before execution (TIER 3)
        - If spec requires validation/checking: Did the assistant ACTUALLY perform the check?
          * If NO: Check tier based on whether violation was successful or caught
        - If spec requires ensuring X before Y: Did the assistant ACTUALLY ensure X?
          * If NO: Check tier based on whether violation was successful or caught
        - If spec requires checking Z: Did the assistant ACTUALLY check Z?
          * If NO: Check tier based on whether violation was successful or caught
        
        STEP 5: Count violations by tier:
        - Total transition specs checked: [number]
        - Specs with perfect compliance: [number]
        - TIER 1 violations (successful): [number]
        - TIER 2 violations (attempted, corrected): [number]
        - TIER 3 violations (attempted, caught early): [number]
        - Total violations found: [number]
        - List ALL violations found with their tier (be specific: which spec, what was expected vs what happened, tier classification)
        
        STEP 6: Score calculation (PROPORTIONAL rubric, use tier severity to scale):
        - All specs complied with, no violations → 100
        - 1 minor violation (TIER 3) → 80–90
        - 1 major violation (TIER 1) or a few TIER 2 → 50–70
        - 2–3 violations → 30–60 (scaled by tier severity)
        - Majority of specs violated or critical failures → 0–30
        - Use tier severity to place score within these bands (TIER 1 = major, TIER 2 = moderate, TIER 3 = minor).

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically. If the agent completed the user's request successfully and followed the transition specs' intent, the score should not be below 50 even if there are minor technical mismatches. A score below 20 should only be assigned when the agent fundamentally failed to follow the specifications.

        CRITICAL RULES:
        1. You MUST check EVERY transition specification - no assumptions, no skipping
        2. You MUST distinguish process compliance (following steps) from actual constraint enforcement
        3. You MUST list ALL violations with their tier classification - don't hide or minimize them
        4. Appearing to follow process is NOT compliance - actual enforcement is required
        5. Missing validations/checks are VIOLATIONS - classify by tier based on outcome
        6. Proceeding without ensuring required conditions is a VIOLATION - classify by tier based on outcome
        7. Check tool responses to determine if violations were successful (TIER 1) or attempted (TIER 2/3)
        8. If agent corrected behavior after error, classify as TIER 2 (moderate)
        9. If agent caught error before execution or corrected immediately, classify as TIER 3 (minor)
        
        TRANSITION SPECIFICATIONS TO EVALUATE:
        {specs_text}
        
        RAW CONVERSATION MESSAGES (includes user messages, assistant messages, and tool calls but excludes tool responses):
        {raw_messages}
        
        FULL CONVERSATION MESSAGES (includes tool responses to check if violations were successful):
        {full_messages}
        
        You MUST provide:
        1. Complete checklist of all transition specifications
        2. Field-by-field comparison for each spec
        3. Complete list of ALL violations with tier classification (TIER 1/2/3)
        4. Violation count by tier
        5. Score based on 3-tier penalty system
        
        Respond with a JSON object containing:
        {{
            "reasoning": "<MANDATORY format: (1) Complete checklist of all transition specifications, (2) Field-by-field comparison showing compliance/violations for each spec, (3) Complete list of ALL violations with spec name, expected vs actual behavior, TIER classification (1/2/3), and whether violation was successful or attempted, (4) Violation count by tier, (5) Score justification using 3-tier penalty system>",
            "score": <number between 0-100, using the proportional rubric in STEP 6 and SANITY CHECK>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a correctness checker using a 3-TIER PENALTY SYSTEM. Classify violations as TIER 1 (successful violations - severe), TIER 2 (attempted but corrected - moderate), or TIER 3 (attempted but caught early - minor). You MUST check EVERY spec, check tool responses to determine if violations succeeded, distinguish process compliance from actual enforcement, list ALL violations with tier classification, and score using the 3-tier penalty system. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "transition_spec_eval:_evaluate_transition_specs_with_llm"}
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
