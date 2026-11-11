# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Forbidden Edges Generation Technique

Generates forbidden tool transitions as artifacts based on explicit constraints
in the system prompt and tool schemas. This is an artifact-only technique that
analyzes the system for explicit restrictions and creates a list of tool
transitions that should never occur during execution.
"""

from typing import Dict, List, Any, Optional
import os
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, robust_json_parse, combine_system_prompt_and_tools
from llm_cache import cached_chat_create

class ForbiddenEdgesTechnique(BaseTestGenTechnique):
    """
    Forbidden edges generation technique.
    
    This is an artifact-only technique that generates forbidden tool transitions
    based on explicit constraints found in the system prompt and tool schemas.
    It doesn't generate test cases directly but creates foundational data about
    tool restrictions that other techniques can use.
    
    Flow:
    1. Takes system prompt and tools as input
    2. Uses LLM to analyze for explicit tool restrictions
    3. Generates list of forbidden edges (tool transitions that cannot occur)
    4. Stores forbidden edges in shared state for other techniques to use
    5. Returns empty test list (since this is artifact-only)
    """
    
    TECHNIQUE_NAME = "forbidden_edges"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
        self.max_forbidden_edges = None
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by forbidden edges technique."""
        return {
            "MAX_FORBIDDEN_EDGES": 0,  # 0 means no limit
            # Validation controls (technique-specific)
            "FORBIDDEN_EDGES_VALIDATE_ITERS": 2,
            "FORBIDDEN_EDGES_VALIDATE_THRESHOLD": 100,
        }
    
    @classmethod
    def get_cli_flags(cls) -> List[Dict[str, Any]]:
        """Get CLI flags that this technique supports."""
        return [
            {
                "name": "--max-forbidden-edges",
                "dest": "max_forbidden_edges",
                "type": int,
                "help": "Maximum number of forbidden edges to generate (env: MAX_FORBIDDEN_EDGES). Set to 0 for no limit.",
                "default": None
            },
            {
                "name": "--forbidden-edges-validate-iters",
                "dest": "forbidden_edges_validate_iters",
                "type": int,
                "help": "Number of regeneration attempts allowed after validation fails (env: FORBIDDEN_EDGES_VALIDATE_ITERS)",
                "default": None
            },
            {
                "name": "--forbidden-edges-validate-threshold",
                "dest": "forbidden_edges_validate_threshold",
                "type": int,
                "help": "Validation pass threshold for forbidden edges (0-100) (env: FORBIDDEN_EDGES_VALIDATE_THRESHOLD)",
                "default": None
            },
        ]
    
    @classmethod
    def get_flag_to_env_mapping(cls) -> Dict[str, str]:
        """Get mapping of CLI flag destinations to environment variable names."""
        return {
            "max_forbidden_edges": "MAX_FORBIDDEN_EDGES",
            "forbidden_edges_validate_iters": "FORBIDDEN_EDGES_VALIDATE_ITERS",
            "forbidden_edges_validate_threshold": "FORBIDDEN_EDGES_VALIDATE_THRESHOLD",
        }
    
    def generate_first_input(self, persona: str, system_prompt: str, tools: List[Dict]) -> str:
        """
        Not applicable for forbidden edges technique since it doesn't generate tests.
        This method is required by the base class but not used.
        """
        raise NotImplementedError("Forbidden edges technique doesn't generate first inputs - it's artifact-only")
    
    def get_produces(self) -> List[str]:
        return ["forbidden_edges"]
    
    def get_requires(self) -> List[str]:
        return []  # No dependencies - can work with just system prompt and tools
    
    
    def is_analysis_technique(self) -> bool:
        """Check if this technique performs analysis (generates intermediate data)."""
        return True

    def generate_intermediate_data(self, feedback: Optional[Any] = None) -> Dict[str, Any]:
        """
        Generate forbidden edges based on explicit constraints in system prompt and tools.
        """
        artifact_dir = self.shared_state.get("artifact_dir", "")
        # Get environment limits
        self.max_forbidden_edges = int(os.getenv("MAX_FORBIDDEN_EDGES", "0"))
        validate_iters = int(os.getenv("FORBIDDEN_EDGES_VALIDATE_ITERS", "2"))

        attempts = 1 + max(0, validate_iters)

        def _generate_once(fb):
            return self._generate_forbidden_edges(feedback=fb)

        def _serialize_attempt(artifact, outcome):
            return {"forbidden_edges": artifact, "validation_outcome": outcome}

        def _serialize_final(artifact):
            return artifact

        result = self.run_validation_cycle(
            attempts=attempts,
            generate_fn=_generate_once,
            validate_fn=self.validate,
            artifact_dir=artifact_dir,
            file_stem="forbidden_edges",
            shared_state_key="forbidden_edges",
            serialize_attempt=_serialize_attempt,
            serialize_final=_serialize_final,
        )

        best_edges = result.get("artifact") or []
        return {"forbidden_edges": best_edges}
    
    def generate_tests(self, feedback: Optional[Any] = None) -> List[Dict]:
        """
        Return empty list since this is artifact-only.
        Generate intermediate data internally and store in shared state.
        """
        # Ensure artifacts are generated (and validated)
        try:
            self.generate_intermediate_data(feedback)
        except Exception:
            pass
        # Return empty list since this is artifact-only
        return []
    
    def _generate_forbidden_edges(self, feedback: Optional[Any] = None) -> List[Dict]:
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])

        """Generate forbidden tool edges based on explicit constraints in system prompt and tools."""
        print("Analyzing system prompt and tools for forbidden edges...")
        
        # If no tools available, return empty list
        if not tools:
            print("No tools available, no forbidden edges to generate")
            return []
        
        # Extract tool names for analysis
        tool_names = []
        tool_descriptions = []
        for tool in tools:
            tool_name = tool.get("function", {}).get("name", "") or tool.get("name", "")
            tool_desc = tool.get("function", {}).get("description", "") or tool.get("description", "")
            if tool_name:
                tool_names.append(tool_name)
                tool_descriptions.append(f"- {tool_name}: {tool_desc}")
        
        if not tool_names:
            print("No valid tool names found, no forbidden edges to generate")
            return []
        
        # Use LLM to analyze for forbidden edges
        provider, model, temperature = get_provider_and_model_from_env("state_machine_gen")
        client = get_client(provider)
        
        tools_context = "\n".join(tool_descriptions)
        
        prompt = f"""
        You are analyzing a system for FORBIDDEN tool transitions - tool sequences that should NEVER occur during execution.
        
        CRITICAL: Only identify forbidden edges when there are EXPLICIT constraints stated in the system prompt or tool schemas. 
        Do NOT infer restrictions based on "logical flow" or "best practices" - only explicit prohibitions.
        
        System Prompt:
        {system_prompt}
        
        Available Tools:
        {tools_context}
        
        Your task:
        1. Scan the system prompt for EXPLICIT statements about forbidden tool combinations or sequences
        2. Look for phrases like:
           - "Never call X after Y"
           - "Tool A and Tool B are mutually exclusive"
           - "Do not use X and Y together"
           - "Tool X cannot be followed by Tool Y"
           - "Forbidden to call X then Y"
        3. Examine tool descriptions for explicit incompatibility statements
        4. ONLY generate forbidden edges when explicit restrictions are found
        5. If NO explicit restrictions exist, return an empty list
        
        Generate a JSON array of forbidden edges in this format:
        [
            {{"from": "tool1", "to": "tool2", "reason": "explicit reason from system prompt"}},
            {{"from": "toolA", "to": "toolB", "reason": "explicit constraint found"}}
        ]
        
        Important:
        - Only include edges that are EXPLICITLY forbidden by the system prompt or tool descriptions
        - Include the specific reason/constraint that forbids each edge
        - If no explicit forbiddens are found, return: []
        - Do not make assumptions or infer logical restrictions
        
        Only return the JSON array, no additional text.
        """

        if feedback:
            prompt += "\n\nIMPORTANT: When regenerating, incorporate the following feedback strictly to correct mistakes or fill gaps.\n"
            prompt += (feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False))
        
        try:
            with loading_spinner("Analyzing system for forbidden tool edges"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You analyze systems for explicit tool usage constraints and restrictions."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "forbidden_edges:_generate_forbidden_edges"}
                )
                result = response.choices[0].message.content.strip()

            # Parse and return forbidden edges
            forbidden_edges_data = robust_json_parse(result)
            
            # Validate the structure
            if not forbidden_edges_data:
                print("No forbidden edges found in system - all tool transitions are allowed")
                return []
            
            if not isinstance(forbidden_edges_data, list):
                print("Invalid forbidden edges format received, returning empty list")
                return []
            
            # Validate each edge has required fields
            valid_edges = []
            for edge in forbidden_edges_data:
                if isinstance(edge, dict) and "from" in edge and "to" in edge:
                    # Ensure the tools exist
                    if edge["from"] in tool_names and edge["to"] in tool_names:
                        if "reason" not in edge:
                            edge["reason"] = "Explicit constraint found in system"
                        valid_edges.append(edge)
                    else:
                        print(f"Skipping invalid forbidden edge: {edge['from']} -> {edge['to']} (tools not found)")
            
            # Apply limit if specified
            if self.max_forbidden_edges > 0 and len(valid_edges) > self.max_forbidden_edges:
                print(f"Limiting forbidden edges from {len(valid_edges)} to {self.max_forbidden_edges}")
                valid_edges = valid_edges[:self.max_forbidden_edges]
            
            if valid_edges:
                print(f"Generated {len(valid_edges)} forbidden edges based on explicit constraints")
                for edge in valid_edges:
                    print(f"  - {edge['from']} -> {edge['to']}: {edge['reason']}")
            else:
                print("No explicit forbidden edges found - all tool transitions are allowed")
            
            return valid_edges
            
        except Exception as e:
            print(f"Error generating forbidden edges: {e}")
            return []

    def validate(self, artifact: Any) -> Dict[str, Any]:
        """Single-LLM validation: enforce exact extraction from prompt; if none in prompt, output must be empty.

        Scoring:
        - 100 if output is empty when no explicit constraints exist
        - 100 if every edge maps to an explicit statement in the prompt/tools and no extra edges exist
        - Otherwise a proportional score with actionable feedback
        """
        try:
            edges = artifact or []
            if not isinstance(edges, list):
                edges = []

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
            You validate a list of forbidden tool transitions extracted from a chatbot spec. Rule: accept ONLY edges that are explicitly forbidden in the spec; if the spec has no explicit forbiddens, then the list must be empty.

            Return a single JSON object with fields: score (0-100), feedback (actionable fix), diagnostics (object), and a boolean exact_match indicating whether each edge is explicitly justified and no extras are present. Consider missing edges vs extra edges.

            <SPEC>
            System Prompt:
            {system_prompt}

            Tools:
            {tools_context}
            </SPEC>

            <CANDIDATE_EDGES>
            {json.dumps(edges, ensure_ascii=False)}
            </CANDIDATE_EDGES>
            """

            with loading_spinner("Validating forbidden edges"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a strict validator. Always return valid JSON only."},
                        {"role": "user", "content": eval_prompt},
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "forbidden_edges:validate"}
                )

            content = response.choices[0].message.content
            result = robust_json_parse(content) or {}

            score = float(result.get("score", 0))
            feedback = result.get("feedback", "")
            diagnostics = result.get("diagnostics", {})

            import os as _os
            threshold = float(_os.getenv("FORBIDDEN_EDGES_VALIDATE_THRESHOLD", "100"))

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
