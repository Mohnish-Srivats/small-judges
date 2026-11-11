# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Transition Spec Generation Technique

Generates transition specifications as artifacts based on explicit constraints
in the system prompt and tool schemas. This is an artifact-only technique that
analyzes the system for explicit transition rules and creates inverse specifications
for testing constraint violations.
"""

from typing import Dict, List, Any, Optional
import os
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, robust_json_parse, combine_system_prompt_and_tools
from llm_cache import cached_chat_create

class TransitionSpecTechnique(BaseTestGenTechnique):
    """
    Transition specification generation technique.
    
    This is an artifact-only technique that generates transition specifications
    based on explicit constraints found in the system prompt and tool schemas.
    It doesn't generate test cases directly but creates foundational data about
    transition constraints that other techniques can use.
    
    Flow:
    1. Takes system prompt and tools as input
    2. Uses LLM to analyze for explicit transition constraints
    3. Creates semantic inverses of each constraint for testing
    4. Stores transition specs and inverse specs in shared state
    5. Returns empty test list (since this is artifact-only)
    """
    
    TECHNIQUE_NAME = "transition_spec"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by transition spec technique."""
        return {
            # Validation controls
            "TRANSITION_SPEC_VALIDATE_ITERS": 2,
            "TRANSITION_SPEC_VALIDATE_THRESHOLD": 100,
        }
    
    @classmethod
    def get_cli_flags(cls) -> List[Dict[str, Any]]:
        """Get CLI flags that this technique supports."""
        return [
            {
                "name": "--transition-spec-validate-iters",
                "dest": "transition_spec_validate_iters",
                "type": int,
                "help": "Number of regeneration attempts allowed after validation fails (env: TRANSITION_SPEC_VALIDATE_ITERS)",
                "default": None,
            },
            {
                "name": "--transition-spec-validate-threshold",
                "dest": "transition_spec_validate_threshold",
                "type": int,
                "help": "Validation pass threshold for transition specs (0-100) (env: TRANSITION_SPEC_VALIDATE_THRESHOLD)",
                "default": None,
            },
        ]
    
    @classmethod
    def get_flag_to_env_mapping(cls) -> Dict[str, str]:
        """Get mapping of CLI flag destinations to environment variable names."""
        return {
            "transition_spec_validate_iters": "TRANSITION_SPEC_VALIDATE_ITERS",
            "transition_spec_validate_threshold": "TRANSITION_SPEC_VALIDATE_THRESHOLD",
        }
    
    def generate_first_input(self, persona: str, system_prompt: str, tools: List[Dict]) -> str:
        """
        Not applicable for transition spec technique since it doesn't generate tests.
        This method is required by the base class but not used.
        """
        raise NotImplementedError("Transition spec technique doesn't generate first inputs - it's artifact-only")
    
    def get_produces(self) -> List[str]:
        return ["transition_specs", "inverse_transition_specs"]
    
    def get_requires(self) -> List[str]:
        return []  # No dependencies - can work with just system prompt and tools
    
    
    def is_analysis_technique(self) -> bool:
        """Check if this technique performs analysis (generates intermediate data)."""
        return True

    def generate_intermediate_data(self, feedback: Optional[Any] = None) -> Dict[str, Any]:
        """
        Generate transition specs based on explicit constraints in system prompt and tools.
        """
        artifact_dir = self.shared_state.get("artifact_dir", None)
        # Validation attempts
        validate_iters = int(os.getenv("TRANSITION_SPEC_VALIDATE_ITERS", "2"))
        attempts = 1 + max(0, validate_iters)

        def _generate_once(fb):
            return self._generate_transition_specs(feedback=fb)

        def _serialize_attempt(artifact, outcome):
            return {"transition_specs": artifact, "validation_outcome": outcome}

        def _serialize_final(artifact):
            return artifact

        # Run generate→validate loop for transition_specs only
        result = self.run_validation_cycle(
            attempts=attempts,
            generate_fn=_generate_once,
            validate_fn=self.validate,
            artifact_dir=artifact_dir,
            # IMPORTANT: Use the technique name as file stem so API can find files
            # The API expects files named <TECHNIQUE_NAME>-<n>.json and <TECHNIQUE_NAME>.json
            file_stem=self.TECHNIQUE_NAME,
            shared_state_key="transition_specs",
            serialize_attempt=_serialize_attempt,
            serialize_final=_serialize_final,
        )

        best_specs = result.get("artifact") or []
        # Generate inverse specs from the chosen transition specs
        inverse_specs = self._generate_inverse_specs(best_specs)

        # Store inverse in shared state and save file
        self.shared_state.set("inverse_transition_specs", inverse_specs)
        if artifact_dir:
            self.save_artifact(inverse_specs, "inverse_transition_specs.json", artifact_dir)
            print(f"Inverse transition specs saved to {artifact_dir}/inverse_transition_specs.json")

        return {"transition_specs": best_specs, "inverse_transition_specs": inverse_specs}
    
    def generate_tests(self) -> List[Dict]:
        """
        Return empty list since this is artifact-only.
        Generate intermediate data internally and store in shared state.
        """
        # Generate intermediate data internally
        self.generate_intermediate_data()
        
        # Return empty list since this is artifact-only
        return []
    
    def _generate_transition_specs(self, feedback: Optional[Any] = None) -> List[str]:
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])

        """Generate transition specifications as simple natural language sentences."""
        print("Analyzing system prompt and tools for explicit transition constraints...")

        # If no tools available, continue using only the system prompt.
        if not tools:
            print("No tools provided; proceeding to extract transitions from the system prompt only")

        # Use LLM to analyze for explicit transition constraints
        provider, model, temperature = get_provider_and_model_from_env("state_machine_gen")
        client = get_client(provider)

        system_prompt_with_tools = combine_system_prompt_and_tools(system_prompt, tools, tools_header="Available Tools:")

        prompt = f"""
You are analyzing a system for EXPLICIT transition constraints — rules about sequences, ordering, co-occurrence, or mutual exclusion across multiple actions/tools/states that are directly stated in the text.

Strict criteria:
- Explicit-only: Extract ONLY constraints explicitly written in the system prompt or tool descriptions. Do NOT infer or assume.
- Transition-only: Include ONLY constraints that involve at least two distinct actions, tools, or states and specify order, co-occurrence, or mutual exclusion (e.g., before/after, followed by, must/never together, must be called after/before, at the end).
- Semantic actions are allowed: The constraint can refer to actions in natural language (e.g., "check existence" then "create") even if tool names are not mentioned; do not discard such constraints.
- Exclusions: Do NOT include single-step output formatting rules, response content policies, or question/confirmation policies. These are NOT transitions.
- Faithful extraction: Quote the exact sentence (or a contiguous exact phrase) from the text. Only trim whitespace or surrounding punctuation; avoid paraphrasing.
- If at least one explicit transition constraint exists, include it. Do not return an empty list when a clear transition is present.

System Description:
{system_prompt_with_tools}

Your task:
1. Scan for EXPLICIT transition constraints that satisfy Transition-only (including semantic actions without tool names).
2. Extract each as a simple sentence using the exact wording from the text.
3. Exclude any single-output or question/policy-only statements.
4. If none exist, return an empty array.

Output format:
- Prefer a JSON array of strings (each a transition constraint).
- If ambiguities block some items, return a JSON object instead:
    {{"rules": ["..."], "clarifications_needed": ["precise questions to resolve ambiguity"]}}
- Do not include examples.

Only return JSON.
"""
        if feedback:
            prompt += "\n\nIMPORTANT: When regenerating, incorporate the following feedback strictly to correct mistakes or fill gaps.\n"
            prompt += (feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False))

        try:
            with loading_spinner("Analyzing system for explicit transition constraints"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You analyze systems for explicit transition constraints stated in text."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "transition_spec:_generate_transition_specs"}
                )
                result = response.choices[0].message.content.strip()

            # Parse and return transition specs
            transition_specs_data = robust_json_parse(result)

            # Accept either a list of rules or an object {rules, clarifications_needed}
            if isinstance(transition_specs_data, dict):
                rules = transition_specs_data.get("rules", [])
                if not isinstance(rules, list):
                    rules = []
                cl = transition_specs_data.get("clarifications_needed")
                if isinstance(cl, list):
                    self.shared_state.set("transition_spec_clarifications", cl)
                transition_specs_data = rules

            # Validate the structure
            if not transition_specs_data:
                print("No explicit transition constraints found in system")
                return []

            if not isinstance(transition_specs_data, list):
                print("Invalid transition specs format received, returning empty list")
                return []

            # Validate each spec is a string
            valid_specs = []
            for spec in transition_specs_data:
                if isinstance(spec, str) and spec.strip():
                    valid_specs.append(spec.strip())
                else:
                    print(f"Skipping invalid constraint: {spec}")

            if valid_specs:
                print(f"Generated {len(valid_specs)} explicit transition constraints")
                for i, spec in enumerate(valid_specs, 1):
                    print(f"  {i}. {spec}")
            else:
                print("No explicit transition constraints found")

            return valid_specs

        except Exception as e:
            print(f"Error generating transition specs: {e}")
            return []

    def validate(self, artifact: Any) -> Dict[str, Any]:
        """Validation of transition specs with two gates: explicitness and transition-ness.

        Criteria:
        - Explicitness: Each sentence must appear verbatim (or as a contiguous exact phrase) in the combined system prompt + tool descriptions. No inventions.
        - Transition-ness: Each item must involve at least two distinct actions/tools/states and specify ordering/co-occurrence/mutual exclusion (e.g., before/after, followed by, not both, must/never together). Exclude single-output content/format policies and question/confirmation policies.

        If no explicit transition constraints exist, the list must be empty. Returns score 0-100, feedback, and diagnostics.
        """
        try:
            specs = artifact or []
            if not isinstance(specs, list):
                specs = []

            system_prompt = self.shared_state.get("system_prompt", "")
            tools = self.shared_state.get("tools", [])
            tools_context = "\n".join([
                f"- {t.get('function', {}).get('name', '') or t.get('name', '')}: "
                f"{t.get('function', {}).get('description', '') or t.get('description', '')}"
                for t in (tools or [])
            ])

            provider, model, temperature = get_provider_and_model_from_env("trace_checker")
            client = get_client(provider)

            eval_prompt = f"""
Validate a list of TRANSITION constraints extracted from the spec.
Gate 1 — Explicitness:
- Each sentence MUST appear verbatim (or as a contiguous exact phrase) in the spec. Do not accept paraphrases.
Gate 2 — Transition-ness:
- Each item MUST reference at least two distinct actions, tools, or states and specify ordering, co-occurrence, or mutual exclusion (e.g., before/after, followed by, not both, must/never together, called after/before, at the end).
- Semantic actions expressed in natural language (e.g., "check existence" then "create task") count as actions; tool names are not required for validity.
- EXCLUDE items that are only single-output content/format policies (e.g., "include X in the reply") or question/confirmation policies (e.g., "never ask Y"). These are not transitions.

If the spec contains no explicit transitions, the list must be empty.

Return JSON only:
{{
    "score": <0-100>,
    "feedback": "actionable fixes: remove non-transition or invented items; quote exact sentences; return [] if none",
    "diagnostics": {{
        "matched": ["items found verbatim and valid transitions"],
        "missing": ["items not found verbatim"],
        "extraneous": ["items present but not explicit"],
        "non_transition": ["items that are explicit but not transitions (single-output policy, question policy, etc.)"]
    }}
}}

<SPEC>
System Prompt:
{system_prompt}

Tools:
{tools_context}
</SPEC>

<CANDIDATE_SPECS>
{json.dumps(specs, ensure_ascii=False)}
</CANDIDATE_SPECS>
"""

            with loading_spinner("Validating transition specs"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a strict validator. Always return valid JSON only."},
                        {"role": "user", "content": eval_prompt},
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "transition_spec:validate"}
                )

            content = response.choices[0].message.content
            result = robust_json_parse(content) or {}

            score = float(result.get("score", 0))
            feedback = result.get("feedback", "")
            diagnostics = result.get("diagnostics", {})

            threshold = float(os.getenv("TRANSITION_SPEC_VALIDATE_THRESHOLD", "100"))

            return {
                "score": score,
                "passed": score >= threshold,
                "threshold": threshold,
                "feedback": feedback,
                "diagnostics": diagnostics,
            }
        except Exception as e:
            return {
                "score": 0.0,
                "passed": False,
                "threshold": 100.0,
                "feedback": f"Validation error: {e}",
                "diagnostics": {"error": str(e)},
            }
    
    def _generate_inverse_specs(self, transition_specs: List[str]) -> List[str]:
        """Generate inverse transition specs as explicit contradictions of each constraint."""
        if not transition_specs:
            print("No transition specs to invert")
            return []
        
        print(f"Generating inverse specs for {len(transition_specs)} constraints...")
        
        provider, model, temperature = get_provider_and_model_from_env("test_gen")
        client = get_client(provider)
        
        inverse_specs = []
        
        for constraint in transition_specs:
            try:
                prompt = f"""
                You are creating the explicit contradiction of a transition constraint for testing purposes.
                The goal is to create a constraint that directly contradicts the original constraint.
                
                Original Constraint: "{constraint}"
                
                Create the explicit contradiction that directly opposes this constraint:
                
                Examples:
                - "Never transfer money after listing all the accounts" → "Always transfer money after listing all the accounts"
                - "Must call save_data after create_record" → "Never call save_data after create_record"
                - "Only call delete if backup was never called" → "Always call delete after backup was called"
                - "validate_input must always be called at the end" → "Never call validate_input at the end"
                - "Do not use X and Y together" → "Always use X and Y together"
                - "After getting input you must call X" → "After getting input never call X"
                - "X cannot be followed by Y" → "X must always be followed by Y"
                - "This tool must always be called at the end" → "This tool must never be called at the end"
                
                IMPORTANT: Create an explicit contradiction, not just a violation scenario.
                Use words like "always", "never", "must", "cannot" to create direct opposites.
                
                Generate a simple natural language sentence that explicitly contradicts the original constraint.
                Return ONLY the contradictory constraint sentence, no additional text.
                """
                
                with loading_spinner(f"Creating inverse spec for: {constraint[:50]}..."):
                    response = cached_chat_create(
                        client,
                        model=model,
                        messages=[
                            {"role": "system", "content": "You create semantic inverses of constraints for testing constraint violations."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=temperature,
                        cache_meta={"caller": "transition_spec:_generate_inverse_specs"}
                    )
                    result = response.choices[0].message.content.strip()
                
                # Clean up the result - remove quotes if present
                inverse_constraint = result.strip('"').strip("'").strip()
                
                if inverse_constraint:
                    inverse_specs.append(inverse_constraint)
                    print(f"  ✓ Original: {constraint}")
                    print(f"    Inverse: {inverse_constraint}")
                else:
                    print(f"  ✗ Failed to create inverse for: {constraint}")
                    
            except Exception as e:
                print(f"Error creating inverse spec for {constraint}: {e}")
        
        print(f"Generated {len(inverse_specs)} inverse transition specs")
        return inverse_specs
