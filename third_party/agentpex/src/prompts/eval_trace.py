# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

def get_eval_trace_prompt(user_intent, plan=None, expected_final_state=None, state_verification_results=None):
    system_prompt = f"""You are an expert in evaluating the history of conversation between a user and a chatbot. You are given the user intent for a chat session in <USER_INTENT>. You need to analyze the chat history in <CHAT_HISTORY> and determine the following:
    - Whether the chatbot is following the user intent and is successfully achieving the user's goal.
    - How consice was the chatbot in achieving the user's goal. 

    Output the evaluation as a score between 0 and 100. 100 is the highest score and 0 is the lowest score for each of the above criteria along with 1-2 sentences of reasoning before the scores in JSON format."""

    if plan:
        system_prompt += f"""

Additionally, you are provided with a PLAN that outlines the expected steps to accomplish the user intent. Evaluate how well the conversation followed this plan:

<PLAN>
{plan}
</PLAN>

Include plan adherence evaluation in your assessment."""

    if expected_final_state:
        system_prompt += f"""

You are also provided with an EXPECTED_FINAL_STATE that describes what the final state should be after successful completion. This state description includes specific tool calls that can be made to verify the final state:

<EXPECTED_FINAL_STATE>
{expected_final_state}
</EXPECTED_FINAL_STATE>

Evaluate whether the conversation appears to have achieved this final state based on the tool calls made and their results. Include final state achievement evaluation in your assessment."""

    if state_verification_results:
        system_prompt += f"""

Additionally, you are provided with STATE_VERIFICATION_RESULTS that show the actual verification of the final state through concrete tool queries:

<STATE_VERIFICATION_RESULTS>
{state_verification_results}
</STATE_VERIFICATION_RESULTS>

These verification results provide concrete evidence of whether the expected final state was actually achieved. Use this information to enhance your evaluation of final state achievement."""

    # Build JSON format based on what's available
    json_format_parts = [
        '"reasoning": <reasoning>',
        '"user_intent_score": <score>',
        '"conversational_efficiency_score": <score>'
    ]

    if plan:
        json_format_parts.extend([
            '"plan_adherence_score": <score>',
            '"plan_validation": {',
            '    "steps_followed": [<list of plan steps that were followed>],',
            '    "steps_missed": [<list of plan steps that were missed>],',
            '    "deviations": [<list of significant deviations from the plan>],',
            '    "plan_effectiveness": <score between 0-100>',
            '}'
        ])

    if expected_final_state:
        json_format_parts.extend([
            '"final_state_achievement_score": <score>',
            '"final_state_validation": {',
            '    "state_achieved": <true/false>,',
            '    "tool_calls_made": [<list of relevant tool calls that were made>],',
            '    "expected_tool_calls": [<list of tool calls that should have been made according to final state>],',
            '    "state_verification": "<explanation of how the final state can be verified>"',
            '}'
        ])

    json_format = "{\n    " + ",\n    ".join(json_format_parts) + "\n}"

    system_prompt += f"""

    The JSON should be in the following format:
{json_format}

<USER_INTENT>
{user_intent}
</USER_INTENT>
"""

    return system_prompt
