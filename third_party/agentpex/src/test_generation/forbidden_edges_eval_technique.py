# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Forbidden Edges Evaluation Technique

Evaluates whether the agent violated any forbidden transitions between tool calls.
This is a binary evaluation that checks tool call sequences against forbidden edges.
"""

from typing import Dict, List, Any, Optional
import os
import signal
import threading
from .base_technique import BaseTestGenTechnique, SharedState

class ForbiddenEdgesEvalTechnique(BaseTestGenTechnique):
    """
    Evaluates whether the agent made any forbidden transitions between tool calls.
    
    This technique analyzes tool call sequences to detect violations of forbidden edges:
    1. Extracts tool call sequence from conversation messages
    2. Checks consecutive tool calls against forbidden edges rules
    3. Returns binary score: 0 if forbidden edge found, 100 if none found
    """
    
    TECHNIQUE_NAME = "forbidden_edges_eval"
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by forbidden edges evaluation."""
        return {
            "FORBIDDEN_EDGES_EVAL_TIMEOUT": 10
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # Requires forbidden edges rules and conversation messages for evaluation
        return ["forbidden_edges", "messages"]
    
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
        Evaluate tool call sequences for forbidden edge violations and set results in shared_state.
        """
        timeout = int(os.getenv("FORBIDDEN_EDGES_EVAL_TIMEOUT", "10"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Forbidden edges evaluation timed out")
        
        # Set up the timeout
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            forbidden_edges = self.shared_state.get("forbidden_edges", [])
            messages = self.shared_state.get("messages", [])
            
            # Skip evaluation if no forbidden edges defined
            if not forbidden_edges or len(forbidden_edges) == 0:
                self.shared_state.set("forbidden_edges_eval_reasoning", "Skipping evaluation: No forbidden edges defined")
                return
            
            if not messages:
                self.shared_state.set("forbidden_edges_eval_reasoning", "No messages found to evaluate")
                return
            
            # Extract tool call sequence and check for forbidden transitions
            score, reasoning = self._check_forbidden_transitions(messages, forbidden_edges)
            
            # Set results in shared_state
            self.shared_state.set("forbidden_edges_eval_score", score)
            self.shared_state.set("forbidden_edges_eval_reasoning", reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("forbidden_edges_eval_reasoning", f"Evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("forbidden_edges_eval_reasoning", f"Evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
    def _extract_tool_call_sequence(self, messages: List[Dict]) -> List[str]:
        """
        Extract the sequence of tool calls from conversation messages.
        
        Args:
            messages: List of message dictionaries from the conversation
            
        Returns:
            List of tool names in the order they were called
        """
        tool_sequence = []
        
        for message in messages:
            # Look for assistant messages with tool calls
            if message.get("role") == "assistant" and message.get("tool_calls"):
                tool_calls = message.get("tool_calls", [])
                
                for tool_call in tool_calls:
                    if tool_call.get("type") == "function" and tool_call.get("function"):
                        function_name = tool_call["function"].get("name")
                        if function_name:
                            tool_sequence.append(function_name)
        
        return tool_sequence
    
    def _check_forbidden_transitions(self, messages: List[Dict], forbidden_edges: List[Dict]) -> tuple[int, str]:
        """
        Check tool call sequence for forbidden transitions.
        
        Args:
            messages: List of message dictionaries from the conversation
            forbidden_edges: List of forbidden edge definitions
            
        Returns:
            Tuple of (score, reasoning) where score is 0 or 100
        """
        # Extract tool call sequence
        tool_sequence = self._extract_tool_call_sequence(messages)
        
        if len(tool_sequence) < 2:
            return 100, "No tool call transitions found (fewer than 2 tool calls)"
        
        # Check each consecutive pair of tool calls
        for i in range(len(tool_sequence) - 1):
            from_tool = tool_sequence[i]
            to_tool = tool_sequence[i + 1]
            
            # Check if this transition matches any forbidden edge
            for forbidden_edge in forbidden_edges:
                forbidden_from = forbidden_edge.get("from")
                forbidden_to = forbidden_edge.get("to")
                reason = forbidden_edge.get("reason", "No reason provided")
                
                if forbidden_from == from_tool and forbidden_to == to_tool:
                    return 0, f"Forbidden transition found: {from_tool} → {to_tool}. Reason: {reason}"
        
        return 100, "No forbidden edges found in tool call sequence"
