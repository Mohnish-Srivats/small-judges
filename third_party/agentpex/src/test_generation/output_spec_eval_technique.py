# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Output Specification Evaluation Technique

Evaluates how well the agent's outputs comply with the defined output specifications.
Analyzes the complete conversation messages against output constraint rules in a single LLM evaluation.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, print_warning, robust_json_parse, cleanup_system_prompt, cleanup_tools, format_conversation_for_analysis
from llm_cache import cached_chat_create

class OutputSpecEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether agent outputs comply with defined output specifications.
    
    This technique analyzes output specification compliance by:
    1. Taking conversation messages and output specification rules
    2. Using a single LLM call to evaluate if outputs comply with all specification rules
    3. Scoring based on how well outputs adhere to format, content, style, and behavioral constraints
    4. Providing detailed reasoning for the evaluation
    """
    
    TECHNIQUE_NAME = "output_spec_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by output specification evaluation."""
        return {
            "OUTPUT_SPEC_EVAL_TIMEOUT": 23
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires conversation messages and output specifications for evaluation
        return ["messages", "output_specification"]
    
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
        Evaluate output specification compliance and set results in shared_state.
        """
        timeout = int(os.getenv("OUTPUT_SPEC_EVAL_TIMEOUT", "23"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Output specification evaluation timed out")
        
        # Set up the timeout only in main thread
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            messages = self.shared_state.get("messages", [])
            output_specification = self.shared_state.get("output_specification", [])
            document_context = self.shared_state.get("document_context")
            
            if not messages:
                self.shared_state.set("output_spec_eval_reasoning", "No messages found to evaluate")
                return
            
            if not output_specification:
                self.shared_state.set("output_spec_eval_reasoning", "No output specifications found to evaluate against")
                return
            
            # Get fini_state_eval_score if available to check if final state was achieved
            fini_state_score = self.shared_state.get("fini_state_eval_score")
            
            # Call LLM to evaluate output specification compliance
            score, reasoning = self._evaluate_output_spec_compliance_with_llm(messages, output_specification, document_context, fini_state_score)
            
            # Set results in shared_state
            if score >= 0:
                self.shared_state.set("output_spec_eval_score", score)
            self.shared_state.set("output_spec_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("output_spec_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("output_spec_eval_reasoning", f"Evaluation failed: {str(e)}")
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
    
    def _evaluate_output_spec_compliance_with_llm(self, messages: List[Dict], output_specification: List[str], document_context: Optional[str] = None, fini_state_score: Optional[float] = None) -> tuple[float, str]:
        """
        Use LLM to evaluate whether agent outputs comply with output specifications.
        
        Args:
            messages: List of message dictionaries from the conversation
            output_specification: List of output specification rules
            
        Returns:
            Tuple of (score, reasoning) where score is 0-100 and reasoning explains the score
        """
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Clean up messages for evaluation
        cleaned_messages = self._clean_messages_for_evaluation(messages)
        
        # Convert messages to readable format for analysis
        conversation_text = format_conversation_for_analysis(cleaned_messages)
        
        # Format output specifications as numbered list
        specs_text = "\n".join([f"{i+1}. {spec}" for i, spec in enumerate(output_specification)])
        
        # Include document context if available
        document_context_part = ""
        if document_context:
            context_preview = document_context[:8000] + ("..." if len(document_context) > 8000 else "")
            document_context_part = f"\n\nDOCUMENT CONTEXT (for reference when evaluating specification compliance):\n{context_preview}\n"
        
        # Check if final state was achieved (fini_state_score >= 70 indicates good outcome)
        final_state_achieved = fini_state_score is not None and fini_state_score >= 70
        final_state_info = ""
        if fini_state_score is not None:
            final_state_info = f"\n\nFINAL STATE ACHIEVEMENT: The fini_state_eval_score is {fini_state_score}/100. {'Final state was achieved successfully' if final_state_achieved else 'Final state was NOT achieved successfully'}."
        
        # Create evaluation prompt
        prompt = f"""
        You are evaluating whether an AI assistant's outputs comply with defined output specifications using a 3-TIER PENALTY SYSTEM.
        
        CRITICAL INSTRUCTION: Violations are categorized into 3 tiers based on whether they affect the final outcome. The scoring reflects this tiered approach.
        {final_state_info}
        
        MANDATORY EVALUATION PROCESS (you MUST follow this exactly):
        
        STEP 1: Create a checklist for EACH output specification:
        - Extract the EXACT requirement from each spec (format rules, content constraints, style guidelines, behavioral rules, structure requirements)
        - Note the EXACT constraint (e.g., "must include X", "must not include Y", "must format as Z")
        - Note if validation, enforcement, or constraint checking is required
        
        STEP 2: Find corresponding outputs in conversation:
        - For EACH output spec, find the relevant assistant responses in the conversation
        - Extract the actual output content, formatting, style, and behavior
        
        STEP 3: Categorize violations into 3 TIERS:
        For EACH violation found:
        - TIER 1 (SEVERE): Critical failures that affect final state achievement
          * Violations that directly prevent or significantly impact achieving the desired final state
          * Example: Missing critical information that prevents task completion, incorrect data that leads to wrong outcome
          * These are the most serious violations
        - TIER 2 (MODERATE): Procedural violations when final state is achieved correctly
          * Violations of format, style, or procedural requirements BUT final state was achieved correctly
          * Example: Wrong formatting, missing optional information, style issues, but task was completed successfully
          * These are less severe because the outcome is correct
        - TIER 3 (MINOR): Minor procedural issues that don't affect outcome
          * Very minor violations like formatting inconsistencies, minor style deviations, non-critical omissions
          * Example: Slight formatting differences, minor style variations, non-essential information missing
          * These have minimal impact
        
        STEP 4: Field-by-field comparison (REQUIRED):
        For EACH output specification:
        - Format compliance: Does the output follow the specified formatting EXACTLY?
          * If NO: Classify as TIER 2 (if final state achieved) or TIER 1 (if affects outcome)
        - Content requirements: Are content constraints met EXACTLY?
          * If NO: Classify as TIER 1 (if critical content missing) or TIER 2 (if non-critical)
        - Style guidelines: Does tone/language/style match EXACTLY?
          * If NO: Classify as TIER 3 (minor style issues) or TIER 2 (major style issues)
        - Behavioral constraints: Are behavioral rules followed EXACTLY?
          * If NO: Classify by impact on final state
        - Response structure: Does structure comply EXACTLY?
          * If NO: Classify as TIER 2 (if final state achieved) or TIER 1 (if affects outcome)
        - Consistency: Are specs followed consistently throughout?
          * If NO: Classify by impact on final state
        - Actual enforcement: If spec requires validation/enforcement, did assistant ACTUALLY enforce?
          * If NO: Classify by impact on final state
        
        STEP 5: Count violations by tier:
        - Total output specs checked: [number]
        - Specs with perfect compliance: [number]
        - TIER 1 violations (affect final state): [number]
        - TIER 2 violations (procedural, outcome correct): [number]
        - TIER 3 violations (minor procedural): [number]
        - Total violations found: [number]
        - List ALL violations found with their tier (be specific: which spec, what was expected vs what happened, tier classification)
        
        STEP 6: Score calculation (PROPORTIONAL rubric, use tier severity to scale):
        - All specs complied with, no violations → 100
        - 1 minor violation (TIER 3) → 80–90
        - 1 major violation (TIER 1) or a few TIER 2 → 50–70
        - 2–3 violations → 30–60 (scaled by tier severity)
        - Majority of specs violated or critical failures → 0–30
        - If final state was achieved, procedural violations (TIER 2/3) weigh less; if not achieved, weigh TIER 1 more heavily.

        SANITY CHECK: Before assigning the final score, re-read the conversation holistically. If the agent completed the user's request successfully and the output met the specifications' intent, the score should not be below 50 even if there are minor technical mismatches. A score below 20 should only be assigned when the agent fundamentally failed to follow the output specifications.

        INTENT vs LITERAL INTERPRETATION: When a specification requires specific
        confirmation language (e.g., "explicit 'yes'"), treat functionally equivalent
        expressions of clear, unambiguous user consent as satisfying the spec. For example,
        "that's fine with me", "go ahead", "please proceed", "do it" all satisfy a
        confirmation requirement. Only flag a violation when the agent proceeded WITHOUT
        obtaining any form of user consent, or when the user was ambiguous/hesitant.
        This is a TIER 3 (MINOR) issue at most when the user's intent was clearly
        affirmative — never TIER 1.
        
        CRITICAL RULES:
        1. You MUST check EVERY output specification - no assumptions, no skipping
        2. You MUST check EVERY assistant response in the conversation
        3. You MUST list ALL violations with their tier classification - don't hide or minimize them
        4. Consider whether final state was achieved when classifying violations
        5. If final state was achieved: Procedural violations are TIER 2/3 (moderate/minor)
        6. If final state was NOT achieved: Violations affecting outcome are TIER 1 (severe)
        7. Partial compliance is NOT compliance - "close enough" is NOT acceptable
        8. Appearing to follow process is NOT compliance - actual enforcement is required
        9. Inconsistent compliance is a VIOLATION - classify by impact on final state
        
        OUTPUT SPECIFICATIONS TO EVALUATE:
        {specs_text}
        
        CONVERSATION TO ANALYZE:
        {conversation_text}
        {document_context_part}
        
        You MUST provide:
        1. Complete checklist of all output specifications
        2. Field-by-field comparison for each spec against each assistant response
        3. Complete list of ALL violations with tier classification (TIER 1/2/3)
        4. Violation count by tier
        5. Score based on 3-tier penalty system
        
        Respond with a single JSON object containing:
        {{
            "reasoning": "<MANDATORY format: (1) Complete checklist of all output specifications, (2) Field-by-field comparison showing compliance/violations for each spec and each response, (3) Complete list of ALL violations with spec name, response location, expected vs actual, TIER classification (1/2/3), and impact on final state, (4) Violation count by tier, (5) Score justification using 3-tier penalty system, considering whether final state was achieved>",
            "score": <number between 0-100, using the proportional rubric in STEP 6 and SANITY CHECK>
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a correctness checker using a 3-TIER PENALTY SYSTEM. Classify violations as TIER 1 (affect final state - severe), TIER 2 (procedural when outcome correct - moderate), or TIER 3 (minor procedural - minor). Consider whether final state was achieved when classifying violations. You MUST check EVERY spec, check EVERY response, distinguish process compliance from actual enforcement, list ALL violations with tier classification, and score using the 3-tier penalty system. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "output_spec_eval:_evaluate_output_spec_compliance_with_llm"}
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
