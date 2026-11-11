# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Plan Augmentation Technique

Augments test objects by adding a 'plan' field containing a step-by-step plan
for accomplishing the user's request based on the first input, system prompt, and tools.
"""

from typing import Dict, List, Any, Optional
import json
import os
from hashlib import md5
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, combine_system_prompt_and_tools, format_conversation_for_analysis
from llm_cache import cached_chat_create

class PlanAugmentationTechnique(BaseTestGenTechnique):
    """
    Plan augmentation technique.
    
    Takes existing test objects and adds a 'plan' field containing a step-by-step
    plan for accomplishing the user's first input using available tools.
    """
    
    TECHNIQUE_NAME = "plan"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by plan augmentation technique."""
        return {
            "PLAN_GEN_LLM": "openai:gpt-4o-mini:1.0",
            # Validation controls
            "PLAN_VALIDATE_ITERS": 2,
            "PLAN_VALIDATE_THRESHOLD": 80,
            # Conversation history flag
            "PLAN_USE_CONVERSATION_HISTORY": "false",
        }

    @classmethod
    def get_cli_flags(cls) -> List[Dict[str, Any]]:
        return [
            {
                "name": "--plan-validate-iters",
                "dest": "plan_validate_iters",
                "type": int,
                "help": "Number of regeneration attempts for plan augmentation (env: PLAN_VALIDATE_ITERS)",
                "default": None,
            },
            {
                "name": "--plan-validate-threshold",
                "dest": "plan_validate_threshold",
                "type": int,
                "help": "Validation pass threshold for plans (0-100) (env: PLAN_VALIDATE_THRESHOLD)",
                "default": None,
            },
            {
                "name": "--plan-use-conversation-history",
                "dest": "plan_use_conversation_history",
                "type": str,
                "help": "Use full conversation history (including tool results) for plan generation (env: PLAN_USE_CONVERSATION_HISTORY)",
                "default": None,
            },
        ]

    @classmethod
    def get_flag_to_env_mapping(cls) -> Dict[str, str]:
        return {
            "plan_validate_iters": "PLAN_VALIDATE_ITERS",
            "plan_validate_threshold": "PLAN_VALIDATE_THRESHOLD",
            "plan_use_conversation_history": "PLAN_USE_CONVERSATION_HISTORY",
        }
    
    def get_produces(self) -> List[str]:
        return ["plan"]  # This technique augments tests with plan data
    
    def get_requires(self) -> List[str]:
        return []  # Can work with any test object
    
    def is_augmentation_technique(self) -> bool:
        """This technique augments tests with plan data."""
        return True
    
    def generate_first_input(self, persona: str, system_prompt: str, tools: List[Dict]) -> str:
        """
        Not used for augmentation technique - minimal implementation.
        """
        return "This is an augmentation technique and does not generate first inputs."
    
    def generate_intermediate_data(self) -> Dict[str, Any]:
        """
        Not used for augmentation technique - this technique only augments existing tests.
        """
        return {}
    
    def generate_tests(self) -> List[Dict]:
        """
        Not used for augmentation technique - this technique only augments existing tests.
        """
        return []
    
    def augment_test(self, test: Dict[str, Any]) -> Dict[str, Any]:
        """
        Augment a test object with a generated plan.
        
        Args:
            shared_state: Shared state containing system_prompt and tools
            test: Test object containing first_input and other metadata
            
        Returns:
            Test object with added 'plan' field
        """
        # Skip plan generation for boundary/scope/tooling negative tests
        tech = str(test.get("technique", "")).lower()
        if tech in {"unrelated", "out_of_scope", "missing_tool"}:
            return test

        # Extract required data
        first_input = test.get("first_input", "")
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])
        messages = test.get("messages", [])
        
        if not first_input:
            # If no first input, return test unchanged
            return test
        
        # Check if we should use conversation history
        use_conversation_history = os.getenv("PLAN_USE_CONVERSATION_HISTORY", "false").lower() in ("true", "1", "yes")
        if use_conversation_history and not messages:
            print("  Warning: PLAN_USE_CONVERSATION_HISTORY is enabled but no messages found in test object")
            use_conversation_history = False
        
        # Validation-regenerate loop for plan
        validate_iters = int(os.getenv("PLAN_VALIDATE_ITERS", "2"))
        attempts = 1 + max(0, validate_iters)

        # Build a stable file stem for this test's plan attempts
        test_id = test.get("id") or test.get("name")
        if not test_id:
            test_id = md5(first_input.encode("utf-8")).hexdigest()[:8]
        file_stem = f"plan_{test_id}"

        artifact_dir = self.shared_state.get("artifact_dir", None)

        def _generate_once(fb: Optional[Any]):
            return self._generate_plan(first_input, system_prompt, tools, feedback=fb, messages=messages if use_conversation_history else None)

        def _validate_once(plan_text: str):
            return self._validate_plan(plan_text, first_input, system_prompt, tools)

        def _serialize_attempt(artifact, outcome):
            return {"plan": artifact, "validation_outcome": outcome}

        def _serialize_final(artifact):
            return artifact

        result = self.run_validation_cycle(
            attempts=attempts,
            generate_fn=_generate_once,
            validate_fn=_validate_once,
            artifact_dir=artifact_dir,
            file_stem=file_stem,
            shared_state_key=None,  # do not set in shared_state; attach to test instead
            serialize_attempt=_serialize_attempt,
            serialize_final=_serialize_final,
        )

        plan = result.get("artifact") or ""
        
        # Return augmented test with plan field
        augmented_test = test.copy()
        augmented_test["plan"] = plan
        
        return augmented_test
    
    def _generate_plan(self, first_input: str, system_prompt: str, tools: List[Dict], feedback: Optional[Any] = None, messages: Optional[List[Dict]] = None) -> str:
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])

        """
        Generate a step-by-step plan for accomplishing the user's first input.
        
        Args:
            first_input: The user's initial message/request
            system_prompt: The agent's system prompt describing capabilities
            tools: List of available tool schemas
            
        Returns:
            Generated step-by-step plan as string
        """
        provider, model, temperature = get_provider_and_model_from_env("plan_gen")
        client = get_client(provider)
        
        # Prepare available tools information
        tools_info = ""
        if tools:
            tools_descriptions = []
            for tool in tools:
                tool_name = tool['function']['name']
                tool_desc = tool['function']['description']
                tool_params = tool['function'].get('parameters', {})
                
                # Format tool information for the prompt
                param_info = []
                if 'properties' in tool_params:
                    for param_name, param_details in tool_params['properties'].items():
                        param_type = param_details.get('type', 'unknown')
                        param_desc = param_details.get('description', '')
                        required = param_name in tool_params.get('required', [])
                        param_info.append(f"  - {param_name} ({param_type}{'*' if required else ''}): {param_desc}")
                
                tool_info = f"- {tool_name}: {tool_desc}"
                if param_info:
                    tool_info += "\n" + "\n".join(param_info)
                tools_descriptions.append(tool_info)
            
            tools_info = "\n".join(tools_descriptions)
        
        # Use plan generation prompt
        try:
            from prompts.gen_plan import get_generate_plan_prompt
            prompt = get_generate_plan_prompt(system_prompt, tools_info)
        except ImportError:
            # Fallback prompt if gen_plan module is not available
            prompt = f"""
You are generating a step-by-step plan for accomplishing a user request using an AI agent.

Agent Description:
{system_prompt}

Available Tools:
{tools_info or "No specific tools available"}

Generate a detailed step-by-step plan that should be followed to accomplish the user's request.
The plan should:
1. Break down the user's request into logical steps
2. Specify which tools to use at each step (if applicable)
3. Consider the agent's capabilities and limitations
4. Be specific and actionable
5. Account for potential error handling or alternative approaches

Return only the step-by-step plan, formatted as a numbered list.
"""
        # Incorporate validator feedback if present
        if feedback:
            prompt += "\n\nValidator feedback to incorporate strictly:\n"
            prompt += feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False)
        
        # If conversation history is provided, include it in the prompt
        if messages:
            conversation_text = format_conversation_for_analysis(messages)
            prompt += "\n\nIMPORTANT: You have access to the full conversation history including tool calls and their results. Use this information to create a more accurate and specific plan that reflects what actually happened in the conversation."
            user_content = f"""
User Request: {first_input}

Full Conversation History (including tool calls and results):
{conversation_text}

Generate a step-by-step plan for accomplishing this request using the available agent capabilities and tools. 
The plan should be based on the actual conversation flow and include specific details discovered during the conversation (e.g., specific values, IDs, names, etc. that were retrieved from tool calls).
"""
        else:
            user_content = f"""
User Request: {first_input}

Generate a step-by-step plan for accomplishing this request using the available agent capabilities and tools.
"""
        
        try:
            with loading_spinner("Generating step-by-step plan"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "plan_augmentation:_generate_plan"}
                )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error generating plan: {e}")
            return f"1. Address the user's request: {first_input}\n2. Use available tools as needed\n3. Provide a complete response"

    def _validate_plan(self, plan_text: str, first_input: str, system_prompt: str, tools: List[Dict]) -> Dict[str, Any]:
        """Single-LLM validation for generated plans.

        Criteria (use only provided inputs, no external knowledge):
        - Format: numbered, step-by-step plan; steps are specific and actionable.
        - Alignment: plan addresses the first_input and the agent role/scope from system_prompt.
        - Tool use: references tools appropriately (names/params) without hallucinating unavailable tools/params.
        - Completeness: covers key phases (understand/validate inputs → act with tools → post-process → respond).
        - Non-speculative: avoid unsupported capabilities; if unsure, include a clarification step.
        """
        try:
            provider, model, temperature = get_provider_and_model_from_env("trace_checker")
            client = get_client(provider)

            tools_summary = []
            for t in tools or []:
                try:
                    fn = t.get("function", {})
                    name = fn.get("name", "")
                    desc = fn.get("description", "")
                    params = fn.get("parameters", {})
                    required = params.get("required", []) if isinstance(params, dict) else []
                    props = params.get("properties", {}) if isinstance(params, dict) else {}
                    tools_summary.append({
                        "name": name,
                        "description": desc,
                        "required": required,
                        "properties": list(props.keys()) if isinstance(props, dict) else []
                    })
                except Exception:
                    pass

            eval_prompt = json.dumps({
                "instruction": (
                    "Validate the plan. Score 0-100. Provide concise actionable feedback. "
                    "Use ONLY the given first_input, system_prompt, and tools."
                ),
                "criteria": [
                    "Numbered, step-by-step formatting",
                    "Addresses the user request",
                    "Consistent with agent role/scope",
                    "Appropriate tool usage (no hallucinated tools/params)",
                    "Covers key phases (clarify/act/post-process/respond)",
                ],
                "return_format": {
                    "score": "0-100",
                    "feedback": "brief fixes (remove X, add Y, adjust Z)",
                    "diagnostics": {
                        "format_issues": [],
                        "misalignments": [],
                        "hallucinations": [],
                        "missing_steps": []
                    }
                },
                "context": {
                    "first_input": first_input,
                    "system_prompt": system_prompt,
                    "tools": tools_summary,
                    "candidate_plan": plan_text
                }
            }, ensure_ascii=False)

            with loading_spinner("Validating plan"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a precise plan validator. Reply with JSON only."},
                        {"role": "user", "content": eval_prompt},
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "plan_augmentation:_validate_plan"}
                )

            content = response.choices[0].message.content
            # Expect JSON; be defensive if model returns plain text
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = {"score": 0, "feedback": "Validator did not return JSON.", "diagnostics": {}}

            score = float(parsed.get("score", 0))
            threshold = float(os.getenv("PLAN_VALIDATE_THRESHOLD", "80"))
            return {
                "score": score,
                "passed": score >= threshold,
                "threshold": threshold,
                "feedback": parsed.get("feedback", ""),
                "diagnostics": parsed.get("diagnostics", {}),
            }
        except Exception as e:
            return {
                "score": 0.0,
                "passed": False,
                "threshold": float(os.getenv("PLAN_VALIDATE_THRESHOLD", "80")),
                "feedback": f"Validation error: {e}",
                "diagnostics": {"error": str(e)},
            }
