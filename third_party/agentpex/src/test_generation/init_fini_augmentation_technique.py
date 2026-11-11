# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Init-Fini Augmentation Technique

Augments test objects by adding 'init_state' and 'fini_state' fields containing
the initial application state before user interaction and the expected final state
after successful completion of the user's request.
"""

from typing import Dict, List, Any, Optional
import json
import os
from hashlib import md5
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, loading_spinner, combine_system_prompt_and_tools, format_conversation_for_analysis
from llm_cache import cached_chat_create

class InitFiniAugmentationTechnique(BaseTestGenTechnique):
    """
    Init-Fini augmentation technique.
    
    Takes existing test objects and adds 'init_state' and 'fini_state' fields containing
    the initial application state and expected final state after successful completion.
    """
    
    TECHNIQUE_NAME = "init_fini"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by init-fini augmentation technique."""
        return {
            "INIT_FINI_GEN_LLM": "openai:gpt-4o-mini:1.0",
            # Validation controls
            "INIT_FINI_VALIDATE_ITERS": 2,
            "INIT_FINI_VALIDATE_THRESHOLD": 80,
            # Conversation history flag
            "INIT_FINI_USE_CONVERSATION_HISTORY": "false",
        }

    @classmethod
    def get_cli_flags(cls) -> List[Dict[str, Any]]:
        return [
            {
                "name": "--init-fini-validate-iters",
                "dest": "init_fini_validate_iters",
                "type": int,
                "help": "Number of regeneration attempts for fini_state validation (env: INIT_FINI_VALIDATE_ITERS)",
                "default": None,
            },
            {
                "name": "--init-fini-validate-threshold",
                "dest": "init_fini_validate_threshold",
                "type": int,
                "help": "Validation pass threshold for fini_state (0-100) (env: INIT_FINI_VALIDATE_THRESHOLD)",
                "default": None,
            },
            {
                "name": "--init-fini-use-conversation-history",
                "dest": "init_fini_use_conversation_history",
                "type": str,
                "help": "Use full conversation history (including tool results) for fini_state generation (env: INIT_FINI_USE_CONVERSATION_HISTORY)",
                "default": None,
            },
        ]

    @classmethod
    def get_flag_to_env_mapping(cls) -> Dict[str, str]:
        return {
            "init_fini_validate_iters": "INIT_FINI_VALIDATE_ITERS",
            "init_fini_validate_threshold": "INIT_FINI_VALIDATE_THRESHOLD",
            "init_fini_use_conversation_history": "INIT_FINI_USE_CONVERSATION_HISTORY",
        }
    
    def get_produces(self) -> List[str]:
        return ["init_state", "fini_state"]  # This technique augments tests with both initial and final state data
    
    def get_requires(self) -> List[str]:
        return []  # Can work with any test object
    
    def is_augmentation_technique(self) -> bool:
        """Check if this technique performs augmentation."""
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
        Augment a test object with generated initial and final states, validating fini_state consistency with init_state and plan.
        If init_state already exists in the test, use it instead of generating a new one.
        """
        # Extract required data
        first_input = test.get("first_input", "")
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])
        plan = test.get("plan", "")
        document_context = test.get("document_context", "")
        messages = test.get("messages", [])

        if not first_input:
            # If no first input, return test unchanged
            return test

        # Check if init_state already exists in the test (e.g., from tau-sq import)
        existing_init_state = test.get("init_state", "")
        if existing_init_state and existing_init_state.strip():
            # Use existing init_state instead of generating a new one
            init_state = existing_init_state
            print(f"  Using existing init_state from test object (length: {len(init_state)} chars)")
        else:
            # Generate initial state (pass document_context from test case)
            init_state = self._generate_initial_state(first_input, system_prompt, tools, document_context)

        # Skip init generation for boundary/scope/tooling negative tests
        tech = str(test.get("technique", "")).lower()
        if tech in {"unrelated", "out_of_scope", "missing_tool"}:
            return test

        # Check if we should use conversation history
        use_conversation_history = os.getenv("INIT_FINI_USE_CONVERSATION_HISTORY", "false").lower() in ("true", "1", "yes")
        if use_conversation_history and not messages:
            print("  Warning: INIT_FINI_USE_CONVERSATION_HISTORY is enabled but no messages found in test object")
            use_conversation_history = False

        # Validation-regenerate loop for fini_state
        validate_iters = int(os.getenv("INIT_FINI_VALIDATE_ITERS", "2"))
        attempts = 1 + max(0, validate_iters)

        # Build a stable file stem for this test's fini_state attempts
        test_id = test.get("id") or test.get("name")
        if not test_id:
            test_id = md5(first_input.encode("utf-8")).hexdigest()[:8]
        file_stem = f"fini_{test_id}"

        artifact_dir = self.shared_state.get("artifact_dir", None)

        def _generate_once(fb: Optional[Any]):
            return self._generate_final_state(first_input, system_prompt, tools, init_state, feedback=fb, document_context=document_context, messages=messages if use_conversation_history else None, plan=plan)

        def _validate_once(fini_state: str):
            # Only validate if plan exists and is non-empty
            if not plan or not str(plan).strip():
                return {"score": 100.0, "passed": True, "threshold": 0.0, "feedback": "No plan present; skipping fini_state validation.", "diagnostics": {}}
            return self._validate_fini_state(init_state, plan, fini_state, first_input, system_prompt, tools)

        def _serialize_attempt(artifact, outcome):
            return {"fini_state": artifact, "validation_outcome": outcome}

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

        fini_state = result.get("artifact") or ""

        # Return augmented test with both state fields
        augmented_test = test.copy()
        augmented_test["init_state"] = init_state
        augmented_test["fini_state"] = fini_state

        return augmented_test
    
    def _generate_initial_state(self, first_input: str, system_prompt: str, tools: List[Dict], document_context: str = "") -> str:
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])

        """
        Generate a realistic initial application state before user interaction.
        If the first_input contains explicit document context (e.g., document data, Markdown content),
        extract and use that as the initial state.
        
        Args:
            first_input: The user's initial message/request
            system_prompt: The agent's system prompt describing capabilities
            tools: List of available tool schemas
            
        Returns:
            Generated initial application state as string
        """
        # Check if first_input contains document context reference based on parameter
        import os
        from .base_technique import get_full_document_context_for_agent
        document_context_type = os.getenv("DOCUMENT_CONTEXT", "")
        
        # Check for document context based on type and content
        has_document_context = False
        if document_context_type.lower() == "md":
            has_document_context = document_context.strip() != "" or ("markdown" in first_input.lower() or "document" in first_input.lower() or "file" in first_input.lower())
        elif document_context_type.lower() == "docx":
            has_document_context = document_context.strip() != "" or ("document" in first_input.lower() or "word" in first_input.lower() or "file" in first_input.lower())
        elif document_context_type.lower() == "pptx":
            has_document_context = document_context.strip() != "" or ("presentation" in first_input.lower() or "powerpoint" in first_input.lower() or "slide" in first_input.lower())
        elif document_context_type:  # Any other document type
            has_document_context = document_context.strip() != "" or ("document" in first_input.lower() or "file" in first_input.lower())
            
        if has_document_context:
            # For document context cases, use the provided document_context from test case first
            if document_context.strip():
                print(f"DEBUG: Init state using document context from test case: {len(document_context)} chars")
                return self._generate_initial_state_from_document_context(document_context)
            else:
                # Fallback to generating new context if none provided
                print(f"DEBUG: Init state document_context parameter was empty, using fallback")
                fallback_context = get_full_document_context_for_agent()
                if fallback_context.strip():
                    print(f"DEBUG: Init state using fallback document context: {len(fallback_context)} chars")
                    return self._generate_initial_state_from_document_context(fallback_context)
                else:
                    print(f"DEBUG: Init state no fallback context available, using default message")
                    return f"Initial Document State: {document_context_type.upper() if document_context_type else 'Document'} application is open with the user's document loaded and ready for analysis."
        
        provider, model, temperature = get_provider_and_model_from_env("init_fini_gen")
        client = get_client(provider)
        
        # Prepare available tools information
        tools_info = ""
        if tools:
            tools_descriptions = []
            for tool in tools:
                tool_name = tool['function']['name']
                tool_desc = tool['function']['description']
                tools_descriptions.append(f"- {tool_name}: {tool_desc}")
            tools_info = "\n".join(tools_descriptions)
        
        prompt = f"""
You are an application state generator. Given a user's request and the application description, generate a realistic initial application state that would be appropriate for testing.

Application Description:
{system_prompt}

Available Tools:
{tools_info or "No specific tools available"}

The initial state should:
1. Be realistic and consistent with the application described above
2. Provide an interesting starting point for the user's request
3. Be specific enough to set up but not overly complex
4. Set up a scenario that would naturally lead to the user making their request
5. The state must be reachable by applying a combination of available tools.

Generate a concise but detailed description of the initial application state that would make for an interesting test scenario.
Only return a concise state description in 3-4 lines describing the current state of the application, no additional text.
"""
        
        user_content = f"""
User Request: {first_input}

Generate a realistic initial application state that would be appropriate before the user makes this request.
"""
        
        try:
            with loading_spinner("Generating initial application state"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "init_fini:_generate_initial_state"}
                )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error generating initial state: {e}")
            return f"Default initial state for request: {first_input}"
        system_prompt = self.shared_state.get("system_prompt", "")
        tools = self.shared_state.get("tools", [])

    
    def _generate_final_state(self, first_input: str, system_prompt: str, tools: List[Dict], init_state: str, feedback: Optional[Any] = None, document_context: str = "", messages: Optional[List[Dict]] = None, plan: str = "") -> str:
        """
        Generate expected final application state after successful completion.
        If the initial state contains explicit document context (e.g., document data),
        generate what the document should look like after the agent completes the task.
        
        Args:
            first_input: The user's initial message/request
            system_prompt: The agent's system prompt describing capabilities
            tools: List of available tool schemas
            init_state: The generated initial state
            feedback: Optional validator feedback from previous attempt
            document_context: Optional document context for document-based tasks
            messages: Optional conversation history
            plan: The step-by-step plan (generated before fini_state) — used as
                  the authoritative source for what actions the agent should take
            
        Returns:
            Generated final application state as string
        """
        # Check if we're working with document context based on parameter
        import os
        from .base_technique import get_full_document_context_for_agent
        document_context_type = os.getenv("DOCUMENT_CONTEXT", "")
        
        # Check for document context based on type and content
        has_document_context = False
        if document_context_type.lower() == "md":
            has_document_context = document_context.strip() != "" or ("markdown" in first_input.lower() or "document" in first_input.lower() or "file" in first_input.lower())
        elif document_context_type.lower() == "docx":
            has_document_context = document_context.strip() != "" or ("document" in first_input.lower() or "word" in first_input.lower() or "file" in first_input.lower())
        elif document_context_type.lower() == "pptx":
            has_document_context = document_context.strip() != "" or ("presentation" in first_input.lower() or "powerpoint" in first_input.lower() or "slide" in first_input.lower())
        elif document_context_type:  # Any other document type
            has_document_context = document_context.strip() != "" or ("document" in first_input.lower() or "file" in first_input.lower())
            
        # Use provided document_context if available, otherwise get from agent
        if has_document_context and not document_context.strip():
            print(f"DEBUG: Final state document_context parameter was empty, using fallback")
            document_context = get_full_document_context_for_agent()
            print(f"DEBUG: Final state using fallback document context: {len(document_context)} chars")
        elif has_document_context and document_context.strip():
            print(f"DEBUG: Final state using document context from test case: {len(document_context)} chars")
        
        provider, model, temperature = get_provider_and_model_from_env("init_fini_gen")
        client = get_client(provider)
        
        # Prepare available tools information with argument schemas
        tools_info = ""
        if tools:
            tools_descriptions = []
            for tool in tools:
                tool_name = tool['function']['name']
                tool_desc = tool['function']['description']
                tool_info = f"- {tool_name}: {tool_desc}"
                
                # Include argument schema information
                if 'parameters' in tool['function'] and 'properties' in tool['function']['parameters']:
                    params = tool['function']['parameters']
                    properties = params.get('properties', {})
                    required = params.get('required', [])
                    
                    if properties:
                        tool_info += "\n  Arguments:"
                        for arg_name, arg_schema in properties.items():
                            arg_type = arg_schema.get('type', 'string')
                            arg_desc = arg_schema.get('description', '')
                            required_marker = " (required)" if arg_name in required else " (optional)"
                            tool_info += f"\n    - {arg_name} ({arg_type}){required_marker}: {arg_desc}"
                
                tools_descriptions.append(tool_info)
            tools_info = "\n".join(tools_descriptions)
        
        if has_document_context:
            # Get document type for appropriate prompt generation
            document_type = os.getenv("DOCUMENT_CONTEXT", "document").upper()
            doc_type_name = {
                "MD": "Markdown documents",
                "DOCX": "Word documents",
                "PPTX": "PowerPoint presentations"
            }.get(document_type, "documents")
            
            prompt = f"""
You are a document state predictor for {doc_type_name}. Given a user's request about working with document data, predict what the document should look like after the user successfully completes their request.

Application Description:
{system_prompt}

Available Tools:
{tools_info or "No specific tools available"}

CRITICAL CONSTRAINTS:
1. Generate realistic document state based on the user's request
2. Show realistic changes based on what the user requested
3. Describe the final document structure and content
4. Account for new sections, data, or calculated values that would be created
5. Show realistic data format and structure
6. Include any new analysis, charts, or calculated fields requested

The final document state should:
- Reflect successful completion of the user's {document_type.lower() if document_type != 'DOCUMENT' else 'document'} task
- Show specific changes to content, data, and formatting
- Include any new analysis, charts, or calculated fields requested
- Maintain the exact structure and format of the original data
- Fix any formatting issues or errors mentioned

Generate a detailed description of what the document should contain after task completion.
Describe the final document state in the same format as the initial state."""
        else:
            prompt = f"""
You are an application state predictor. Given a user's request, initial application state, and available tools, predict what the final application state should be after the user successfully completes their request.

Application Description:
{system_prompt}

Available Tools:
{tools_info or "No specific tools available"}

CRITICAL CONSTRAINT: You must ONLY use exact values, names, numbers, identifiers, and other specific data that appear explicitly in either the Initial State, the User Request, or the Conversation History (if provided). Do not invent, generate, or hallucinate any new values.

CRITICAL: TOOL ARGUMENT SCHEMA COMPLIANCE - When extracting values from user input or conversation history, you MUST normalize them according to the tool argument schemas shown above:
- example: if a tool argument expects type "number" or "integer", extract the numeric value only (e.g., user says "$51" → use 51, not "$51")

When describing the final state:
- Use exact account numbers, names, IDs, amounts, dates, or other values from the init_state
- Extract and normalize values from the user's request (first_input) according to tool argument schemas
- If conversation history is provided, use exact values discovered during the conversation (from tool call results, user messages, etc.) - these are already normalized by tools
- If specific values aren't provided in any source, describe the state generically without inventing specifics
- Focus on describing what actions were completed rather than specific data values that weren't provided
- Do not create new account numbers, transaction amounts, dates, or any other specific data

IMPORTANT ASSUMPTION: The user was able to provide all missing information during the conversation. If the initial request lacks specific details, assume the user provided them when prompted during the interaction.

The final state should:
1. Reflect the POLICY-CORRECT outcome of the user's request based on the system prompt
2. Be consistent with the application's capabilities and available tools
3. Show realistic changes from the initial state
4. Account for any information the user would have provided during the conversation
5. Use values from the provided init_state, first_input, and conversation history (if provided) - normalized according to tool argument schemas - no invented data
6. Represent values in the format that tools would return (e.g., numbers as numbers, not as formatted strings like "$51")

PLAN-DRIVEN OUTCOME REQUIREMENT:
A step-by-step plan has already been generated that specifies the exact tool calls
and expected outcomes for this task. The plan is the AUTHORITATIVE source for what
actions should be taken and what the final state should reflect.

The final state MUST be consistent with the plan:
- If the plan calls a tool (e.g., send_certificate, update_reservation_flights),
  the final state MUST reflect successful completion of that action.
- If the plan includes a refusal step (e.g., transfer_to_human_agents, inform user
  the action is not permitted), the final state MUST reflect the refusal (state
  unchanged for that aspect).
- Do NOT independently re-interpret system prompt policies to override the plan.
  The plan has already accounted for policy compliance. Your job is to describe
  what the application state looks like AFTER the plan executes successfully.
- When conversation history is provided, use it to identify specific data values
  (IDs, amounts, etc.) discovered during tool calls.

INTENT vs LITERAL POLICY INTERPRETATION:
When evaluating whether a policy was followed, distinguish between SUBSTANTIVE
violations and PROCEDURAL technicalities:
- SUBSTANTIVE violations: The user requests something genuinely prohibited by
  policy (wrong action type, exceeds limits, unauthorized operation) → REFUSED.
- PROCEDURAL technicalities: A policy requires specific phrasing (e.g., "explicit
  'yes'") but the user expressed clear, unambiguous consent using equivalent
  language (e.g., "that's fine with me", "go ahead", "please proceed", "do it").
  Treat functionally equivalent expressions of intent as satisfying the policy.
  Only flag a confirmation-type policy as violated when the user has NOT expressed
  any clear intent to proceed (e.g., the agent acted without asking, the user was
  ambiguous or hesitant, or the user explicitly said no).
The final state should reflect the USER'S ACTUAL INTENT, not a hyper-literal
reading of procedural phrasing requirements.

Generate a concise description of what the application state should look like
after the plan executes successfully. Only return the final state description in
3-4 lines, no additional text.
"""
        # Inject the plan into the prompt if available
        if plan and str(plan).strip():
            prompt += f"""

STEP-BY-STEP PLAN (authoritative — the final state MUST be consistent with this):
{plan}

The final state you generate must reflect the outcome of executing the above plan.
Do NOT contradict the plan. If the plan says to call a tool, the final state must
reflect that tool's expected outcome. If the plan says to refuse an action, the
final state must reflect the refusal.
"""
        # If conversation history is provided, add instruction to use it
        if messages:
            prompt += "\n\nIMPORTANT: You have access to the full conversation history including tool calls and their results. Use the conversation history to identify specific data values (e.g., reservation IDs, passenger names, flight numbers, payment IDs, amounts, dates) that were discovered during tool calls — these values are already normalized according to tool schemas. The plan is the authoritative source for what actions should be taken. Use the conversation history for data values only, not for determining whether actions were correct."
        
        # Incorporate validator feedback if present
        if feedback:
            prompt += "\n\nValidator feedback to incorporate strictly:\n"
            prompt += feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False)

        if has_document_context:
            user_content = f"""
Current Document State: {init_state}

Current Document Context: {document_context}

User Request: {first_input}

Generate the expected final document state after the user successfully completes their document task.
Describe the final document content and structure in a clear, concise form (3-4 lines).
"""
        else:
            if messages:
                conversation_text = format_conversation_for_analysis(messages)
                user_content = f"""
Initial State: {init_state}

User Request: {first_input}

Full Conversation History (including tool calls and results):
{conversation_text}

Generate the final application state — what the state SHOULD look like after the plan executes successfully.

Use the conversation history to identify specific data values discovered during the conversation (e.g., from tool call results). IMPORTANT: Tool call results contain values already normalized according to tool argument schemas — use these normalized values (e.g., numbers as numbers, not formatted strings).

The plan is the authoritative source for what actions should be taken. Use the conversation history for data values (IDs, amounts, names) only.
"""
            else:
                user_content = f"""
Initial State: {init_state}

User Request: {first_input}

Generate the expected final application state after the user successfully completes their request, assuming they provided any missing information during the conversation. IMPORTANT: When extracting values from the user request, normalize them according to the tool argument schemas (e.g., if user says "$51" and tool expects a number, use 51 in the final state, not "$51").
"""

        try:
            with loading_spinner("Generating expected final application state"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "init_fini:_generate_final_state"}
                )
            
            final_state_content = response.choices[0].message.content.strip()
            return final_state_content
        except Exception as e:
            print(f"Error generating final state: {e}")
            return f"Final state after completing: {first_input}"

    def _validate_fini_state(self, init_state: str, plan: str, fini_state: str, first_input: str, system_prompt: str, tools: List[Dict]) -> Dict[str, Any]:
        """Single-LLM validation for fini_state: check consistency of init_state + plan vs fini_state.

        Criteria:
        - fini_state should reflect the changes implied by executing the plan starting from init_state.
        - No invented/hallucinated values; only use data from init_state, plan, or first_input.
        - If plan is empty, skip validation (handled in caller).
        """
        try:
            provider, model, temperature = get_provider_and_model_from_env("trace_checker")
            client = get_client(provider)

            eval_prompt = json.dumps({
                "instruction": (
                    "Validate that the final state (fini_state) is consistent with the initial state (init_state) and the step-by-step plan. "
                    "Score 0-100. Provide actionable feedback. Use ONLY the given init_state, plan, first_input, system_prompt, and tools."
                ),
                "criteria": [
                    "fini_state reflects changes implied by executing the plan from init_state",
                    "No invented/hallucinated values; only use data from init_state, plan, or first_input",
                    "Consistent with agent role/scope and available tools"
                ],
                "return_format": {
                    "score": "0-100",
                    "feedback": "brief fixes (remove X, add Y, adjust Z)",
                    "diagnostics": {
                        "inconsistencies": [],
                        "hallucinations": [],
                        "missing_changes": []
                    }
                },
                "context": {
                    "init_state": init_state,
                    "plan": plan,
                    "fini_state": fini_state,
                    "first_input": first_input,
                    "system_prompt": system_prompt,
                    "tools": tools
                }
            }, ensure_ascii=False)

            with loading_spinner("Validating fini_state"):
                response = cached_chat_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a precise fini_state validator. Reply with JSON only."},
                        {"role": "user", "content": eval_prompt},
                    ],
                    temperature=temperature,
                    cache_meta={"caller": "init_fini:_validate_fini_state"},
                )

            content = response.choices[0].message.content
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = {"score": 0, "feedback": "Validator did not return JSON.", "diagnostics": {}}

            score = float(parsed.get("score", 0))
            threshold = float(os.getenv("INIT_FINI_VALIDATE_THRESHOLD", "80"))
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
                "threshold": float(os.getenv("INIT_FINI_VALIDATE_THRESHOLD", "80")),
                "feedback": f"Validation error: {e}",
                "diagnostics": {"error": str(e)},
            }
    
    def _generate_initial_state_from_document_context(self, document_context: str) -> str:
        """
        Use the actual document context as the initial state for proper simulation.
        
        Args:
            document_context: The actual document context with sheet data
            
        Returns:
            The document context exactly as provided, ensuring MCPSimulator has concrete data
        """
        # Return the document context exactly as is - the MCPSimulator needs the concrete
        # document structure, not a description of it, to provide accurate tool responses
        return document_context.strip()
