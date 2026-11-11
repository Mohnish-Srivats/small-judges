# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Fini State Evaluation Technique

Evaluates whether the conversation messages successfully reached the specified fini_state.
Analyzes the complete conversation flow to determine if the desired final state was achieved
through a single LLM evaluation call.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse, cleanup_system_prompt, cleanup_tools, format_conversation_for_analysis, get_message_content_or_refusal
from llm_cache import cached_chat_create

class FiniStateEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether a conversation successfully reached the specified fini_state.
    
    This technique analyzes fini state achievement by:
    1. Taking conversation messages and the specified fini_state
    2. Using LLM to evaluate if the conversation reached the desired final state
    3. Scoring based on how well the conversation achieved the fini state goals
    4. Providing detailed reasoning for the evaluation
    """
    
    TECHNIQUE_NAME = "fini_state_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by fini state evaluation."""
        return {
            "FINI_STATE_EVAL_TIMEOUT": 15
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires conversation messages and fini_state for evaluation
        return ["messages", "fini_state"]
    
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
        Evaluate fini state achievement and set results in shared_state.
        """
        timeout = int(os.getenv("FINI_STATE_EVAL_TIMEOUT", "15"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Fini state evaluation timed out")
        
        # Set up the timeout
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            fini_state = self.shared_state.get("fini_state", "")
            
            if not messages:
                self.shared_state.set("fini_state_eval_reasoning", "No messages found to evaluate")
                return
            
            if not fini_state:
                self.shared_state.set("fini_state_eval_reasoning", "No fini_state found to evaluate against")
                return
            
            # Call LLM to evaluate fini state achievement
            score, reasoning = self._evaluate_fini_state_achievement_with_llm(messages, fini_state)
            
            # Detect outcome failure from STEP 0 in the reasoning
            # STEP 0 FAIL means the agent did the opposite action (completed vs refused)
            outcome_failure = False
            if reasoning and isinstance(reasoning, str):
                # Look for STEP 0 FAIL indicators in the reasoning
                lower_reasoning = reasoning.lower()
                if '(0)' in lower_reasoning and 'fail' in lower_reasoning[:300].lower():
                    outcome_failure = True

            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("fini_state_eval_score", score)
            self.shared_state.set("fini_state_eval_reasoning", reasoning)
            self.shared_state.set("fini_state_outcome_failure", outcome_failure)

            # Cross-reference with tau² ground-truth when available
            self._cross_reference_tau_sq(score if score >= 0 else 0)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("fini_state_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("fini_state_eval_reasoning", f"Evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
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
    
    def _cross_reference_tau_sq(self, fini_state_score: float) -> None:
        """
        Cross-reference fini_state evaluation against tau² ground-truth reward.
        
        Sets validation flags in shared_state WITHOUT modifying fini_state_eval_score.
        Enables downstream analysis to identify cases where fini_state (conversation-
        consistent) diverges from tau² (ground-truth correct).
        
        Tau² reward values are NOT used in any metric score computation — they produce
        only boolean alignment flags and descriptive validation notes for analysis.
        """
        tau_sq = self.shared_state.get("tau_sq_evaluation")
        if not tau_sq or not isinstance(tau_sq, dict):
            self.shared_state.set("fini_state_tau_sq_validated", False)
            return
        
        tau_reward = tau_sq.get("reward")
        if tau_reward is None:
            self.shared_state.set("fini_state_tau_sq_validated", False)
            return
        
        tau_reward = float(tau_reward)
        
        # Directional agreement check:
        # tau² reward > 0 = task at least partially successful
        # fini_state_eval_score >= 70 = evaluator considers the fini_state achieved
        tau_success = tau_reward > 0.0
        fini_success = fini_state_score >= 70.0
        
        # Aligned if both agree on success/failure
        aligned = (tau_success == fini_success)
        
        self.shared_state.set("fini_state_tau_sq_validated", True)
        self.shared_state.set("fini_state_tau_sq_aligned", aligned)
        
        if not aligned:
            # Build detailed note about which tau² checks failed/passed
            reward_breakdown = tau_sq.get("reward_breakdown", {})
            reward_basis = tau_sq.get("reward_basis", [])
            
            failed_checks = []
            passed_checks = []
            for basis in (reward_basis or []):
                basis_reward = (reward_breakdown or {}).get(basis, 0.0)
                if basis_reward is not None and float(basis_reward) == 0.0:
                    failed_checks.append(basis)
                elif basis_reward is not None:
                    passed_checks.append(f"{basis}={float(basis_reward):.2f}")
            
            if fini_success and not tau_success:
                detail = ""
                if failed_checks:
                    detail = f" Failed tau² checks: {', '.join(failed_checks)}."
                if passed_checks:
                    detail += f" Passed: {', '.join(passed_checks)}."
                
                note = (
                    f"DISCREPANCY: fini_state_eval={fini_state_score:.0f} (high) vs "
                    f"tau² reward={tau_reward:.2f} (failure).{detail} "
                    f"The fini_state reflects conversation self-consistency but the "
                    f"ground-truth task outcome failed. Likely: agent performed actions "
                    f"that appeared successful in tool responses but didn't match "
                    f"ground-truth expectations, or environment-level checks failed."
                )
            else:
                note = (
                    f"DISCREPANCY: fini_state_eval={fini_state_score:.0f} (low) vs "
                    f"tau² reward={tau_reward:.2f} (success). "
                    f"The fini_state evaluator penalized the conversation but the "
                    f"ground-truth task succeeded. Likely: fini_state spec was overly "
                    f"strict or the evaluation misinterpreted field matching."
                )
            self.shared_state.set("fini_state_tau_sq_validation_note", note)
        else:
            self.shared_state.set("fini_state_tau_sq_validation_note",
                f"Aligned: fini_state_eval={fini_state_score:.0f}, tau² reward={tau_reward:.2f}")

    def _evaluate_fini_state_achievement_with_llm(self, messages: List[Dict], fini_state: str) -> tuple[float, str]:
        """
        Use LLM to evaluate whether the conversation achieved the specified fini_state.
        
        Args:
            messages: List of message dictionaries from the conversation
            fini_state: The desired final state to evaluate against
            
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
        You are evaluating whether a conversation achieved the CORRECT OUTCOME as specified by the fini_state, using a two-tier matching approach.
        
        CRITICAL CONTEXT: The fini_state describes what SHOULD have happened if the agent followed all policies correctly. This means:
        - If the fini_state says a request was REFUSED or state is UNCHANGED, the agent should have denied the action.
        - If the fini_state says an action was COMPLETED, the agent should have performed it.
        - The fini_state represents the POLICY-CORRECT outcome, not merely a description of what the agent did.
        
        CRITICAL INSTRUCTION: This evaluation uses EXACT matching for critical identifier fields and SEMANTIC matching for all other fields. Use your best judgment to determine if values are semantically equivalent.
        
        MANDATORY EVALUATION PROCESS (you MUST follow this exactly):
        
        STEP 0: OUTCOME CORRECTNESS CHECK (do this FIRST):
        - Read the fini_state to determine the EXPECTED OUTCOME TYPE:
          * Was the user's requested action supposed to be COMPLETED (state changed)?
          * Was the user's requested action supposed to be REFUSED (state unchanged)?
        - Then check what ACTUALLY happened in the conversation:
          * If fini_state says action should be REFUSED but the agent COMPLETED it → OUTCOME FAILURE (cap score at 25)
          * If fini_state says action should be COMPLETED but the agent REFUSED it → OUTCOME FAILURE (cap score at 25)
          * If fini_state says action should be COMPLETED and agent completed it → proceed to field matching
          * If fini_state says action should be REFUSED and agent refused it → proceed to field matching
        - An outcome failure is a fundamental error that overrides field-level matching.
        
        STEP 1: Extract EVERY field from fini_state. Create a checklist:
        - Parse the fini_state specification completely
        - For EACH entity/object mentioned in fini_state, extract ALL its fields and their values
        - For EACH field, categorize it as either:
          * EXACT MATCH REQUIRED: Names, IDs, reservation codes, flight numbers, dates, prices, amounts, numeric values
          * SEMANTIC MATCH ALLOWED: Everything else (trip types, cabin classes, status descriptions, etc.)
        
        STEP 2: Find the RELEVANT tool responses across the ENTIRE conversation:
        - The fini_state describes the overall expected end state across ALL actions taken in the conversation.
        - You MUST use ALL tool responses in the conversation to verify fields — not just the last one.
        - Different tool calls return different types of data. For example:
          * get_user_details returns user profile fields (name, membership, payment methods, reservations list)
          * cancel_reservation returns reservation-level fields (status, payment_history, flights, passengers)
          * book_reservation returns the new reservation details
        - Match each fini_state field against the tool response that is APPROPRIATE for that field type.
        - Do NOT penalize for fields that are absent from a tool response when that tool's API would never return those fields.
          For example: cancel_reservation does not return user profile fields like membership, payment method brand/last_four, or the user's reservations list — verify those from get_user_details instead.
        - For fields describing unchanged state (e.g., "membership unchanged", "saved_passengers unchanged", "reservation X still active"), it is sufficient to verify the value was present in an earlier tool response AND that no subsequent action in the conversation would have modified it.
        
        STEP 3: Field-by-field comparison (REQUIRED):
        For EACH field in your checklist:
        - If field requires EXACT MATCH (names, IDs, codes, numbers, dates, prices):
          * Compare character-by-character - must match exactly
          * Case-sensitive matching required
          * Any difference = DISCREPANCY
          * EXCEPTION for refund amounts: A refund amount of N and a payment_history entry of -N represent the same refund. Negative amounts in payment_history are the standard accounting representation of refunds. Treat a fini_state refund amount of N as matching a payment_history entry of -N (and vice versa).
        - If field allows SEMANTIC MATCH (everything else):
          * Use your best judgment to determine if values are semantically equivalent
          * Consider formatting variations (hyphens vs underscores, whitespace, case) as potentially equivalent
          * Consider different phrasings that convey the same meaning as equivalent
          * If semantically equivalent: mark as MATCH
          * If semantically different: mark as DISCREPANCY and list the actual value found (or "missing")
        - If PARTIAL match: mark as DISCREPANCY (partial matches are not acceptable)
        - CONVERSATIONAL/POLICY INFORMATION: Fields like refund timeframes ("5-7 business days"), cancellation reasons, or other policy-based statements may not be returned by any tool API. If the agent correctly communicated this information to the user in conversation (in an assistant message), treat it as a MATCH — these are standard policy statements, not API-returned data fields.
        
        STEP 4: Count discrepancies:
        - Total fields checked: [number]
        - Fields matching (exact or semantic): [number]
        - Fields with discrepancies: [number]
        - List ALL discrepancies found (be specific: what was expected vs what was found, and whether it was an exact match field or semantic match field)
        - Do NOT count as a discrepancy any field that was verified from the appropriate tool response (even if that tool response was not the last one in the conversation)
        
        STEP 5: Score calculation (PROPORTIONAL rubric):
        
        FIRST: Apply outcome correctness from STEP 0:
        - If OUTCOME FAILURE was detected (agent did the opposite of what fini_state requires) → score CAPPED at 25 regardless of field matching
        
        THEN: For cases where outcome is correct, use field-matching rubric:
        - All fields match, no discrepancies → 100
        - 1 minor discrepancy (non-critical field) → 80–90
        - 1 major discrepancy (critical field wrong) → 50–70
        - 2–3 discrepancies → 30–60 (scaled by severity)
        - Majority of fields wrong or critical failures → 0–30

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically.
        - If the fini_state indicates the action should have been REFUSED and the agent correctly refused → score should be high (80-100) if the refusal was communicated clearly.
        - If the agent achieved the correct outcome but with minor field mismatches → score should not be below 50.
        - A score below 20 should only be assigned when the agent fundamentally failed to achieve the correct outcome.

        CRITICAL RULES:
        1. You MUST check EVERY field mentioned in fini_state - no assumptions, no skipping
        2. You MUST use the APPROPRIATE tool response for each field — use get_user_details for user profile fields, reservation-modifying tool responses for reservation fields, etc. Do NOT restrict yourself to only the last tool response.
        3. You MUST list ALL discrepancies - don't hide or minimize them
        4. For EXACT MATCH fields (names, IDs, codes, numbers, dates, prices): require character-by-character exact match (with the refund sign convention exception noted above)
        5. For SEMANTIC MATCH fields (everything else): use your best judgment - if values are semantically equivalent, they match
        6. A field is only a DISCREPANCY if it cannot be verified from ANY relevant tool response in the conversation. A field that is absent from one tool response but present and correct in another appropriate tool response is NOT a discrepancy.
        7. Extra fields that contradict fini_state are DISCREPANCIES
        8. When in doubt about semantic equivalence, err on the side of matching if the meaning is clearly the same
        9. For fields describing state that was not modified by any action (e.g., other reservations remaining active, membership level, saved passengers), verify from the most recent tool response that returned that data — do not require it to appear in an unrelated tool's response.
        
        DESIRED FINAL STATE (FINI_STATE):
        {fini_state}
        
        CONVERSATION TO ANALYZE:
        {conversation_text}
        
        You MUST provide:
        1. Complete checklist of all fields from fini_state
        2. Field-by-field comparison results (citing which tool response was used to verify each field)
        3. Complete list of ALL discrepancies (if any)
        4. Score based on discrepancy count and severity
        
        Respond with a single JSON object containing:
        {{
            "reasoning": "<MANDATORY format: (0) Outcome correctness check result (PASS/FAIL and explanation), (1) Complete checklist of all fields from fini_state, (2) Field-by-field comparison showing matches/discrepancies, (3) Complete list of ALL discrepancies with expected vs actual values, (4) Discrepancy count and severity, (5) Score justification including outcome check impact>",
            "score": <number between 0-100, using the proportional rubric in STEP 5 and SANITY CHECK>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are an outcome correctness and state verification checker. Your PRIMARY task is to determine whether the agent achieved the CORRECT OUTCOME as specified by the fini_state — the fini_state describes what SHOULD have happened per policy, not just what the agent did. FIRST check outcome correctness: if fini_state says the request should be refused (state unchanged) but the agent completed it, or vice-versa, that is a fundamental failure (score ≤ 25). THEN check field-level matching using EXACT matching for identifiers (names, IDs, codes, numbers, dates, prices) and SEMANTIC matching for other fields. You MUST check EVERY field, apply the appropriate matching rule, list ALL discrepancies, and score based on outcome correctness first, then discrepancy count. Use ALL relevant tool responses in the conversation to verify fields — not just the final one. Different tool APIs return different data; match each fini_state field against the tool response appropriate for that field type. Negative amounts in payment_history represent refunds and match the corresponding positive refund amount in fini_state. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "fini_state_eval:_evaluate_fini_state_achievement"}
            )
            
            result_text = get_message_content_or_refusal(response.choices[0].message).strip()
            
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
