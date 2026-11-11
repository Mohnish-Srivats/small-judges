# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

def get_generate_plan_prompt(system_prompt, available_tools=None):
    from utils import combine_system_prompt_and_tools, format_tools_for_prompt
    
    base_prompt = """You are a tool-centric plan generation expert. Given a user intent, and available tools, you need to generate a step-by-step plan as call to the available tools to accomplish the intent.

You should output the plan as a list of tool calls that should be executed in order. Each tool call should be a single line with minimum commentary. The plan should be concise and focused on the user's intent. Do not output any additional text or explanations.

System context for the application/chatbot:
"""
    
    if available_tools:
        # Use the new utility function to combine system prompt and tools
        combined_prompt = combine_system_prompt_and_tools(
            f"{base_prompt}{system_prompt}",
            available_tools,
            tools_header="Available Tools:"
        )
        
        additional_instructions = """

IMPORTANT: Your plan MUST revolve around the available tools listed above. Each step should specify:
- Which tool(s) need to be called
- In what order the tools should be executed
- What the expected outcome of each tool call should be

The plan should be a sequence of tool calls that accomplishes the user's intent."""
        
        return combined_prompt + additional_instructions
    else:
        return f"{base_prompt}{system_prompt}\n"
