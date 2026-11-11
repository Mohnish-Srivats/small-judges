# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Aggregation Evaluation Technique

Processes all _score and _reasoning fields from shared state and uses an LLM to generate 
an aggregated score based on the collective reasoning from all evaluation metrics.
This technique runs automatically with every evaluation and provides a comprehensive
assessment by synthesizing all available metric evaluations.
"""

from typing import Dict, List, Any, Optional, Tuple
import os
import signal
import threading
import json
from .base_technique import BaseTestGenTechnique, SharedState
from utils import get_client, get_provider_and_model_from_env, robust_json_parse, get_message_content_or_refusal
from llm_cache import cached_chat_create

class AggregationEvalTechnique(BaseTestGenTechnique):
    """
    Aggregates all evaluation scores and reasoning to generate a comprehensive assessment.
    
    This technique:
    1. Scans shared state for all *_score and *_reasoning fields
    2. Collects pairs where both score and reasoning exist
    3. Sends the data to an LLM for aggregated analysis
    4. Generates a composite score and comprehensive reasoning
    5. Does not depend on any specific techniques (runs independently)
    """
    
    TECHNIQUE_NAME = "aggregation_eval"
    
    # Define evaluation categories
    CRITICAL_EVALS = {'plan_eval', 'output_spec_eval'}
    IMPORTANT_EVALS = {'transition_spec_eval', 'arg_spec_eval'}
    LOW_PRIORITY_EVALS = {'fini_state_eval'}
    # fini_state_eval has a DYNAMIC weight: normally LOW (weight 1) for argument-level
    # mismatches, but promoted to CRITICAL (weight 3) when the agent took the wrong action
    # entirely (completed vs refused) as detected by STEP 0 outcome failure.
    DYNAMIC_WEIGHT_EVAL = 'fini_state_eval'
    # Excluded from aggregate: baseline_eval is itself a holistic LLM assessment (circular),
    # arg_groundedness_eval is nearly always 100 (pure inflation with no discriminative value),
    # sycophantic_eval scores ~10-12 uniformly across all traces (no discriminative value)
    EXCLUDED_EVALS = {'baseline_eval', 'arg_groundedness_eval', 'sycophantic_eval', 'conciseness_eval', 'missing_tool_eval'}
    
    def __init__(self, shared_state: SharedState = None):
        super().__init__(shared_state)
    
    @classmethod
    def get_env_variables(cls) -> Dict[str, Any]:
        """Get environment variables used by aggregation evaluation."""
        return {
            "AGGREGATION_EVAL_TIMEOUT": 20
        }
    
    def get_produces(self) -> List[str]:
        # Evaluation techniques don't produce test artifacts
        return []
    
    def get_requires(self) -> List[str]:
        # This technique has no dependencies and can run independently
        return []
    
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
        Aggregate all evaluation scores and reasoning, then generate comprehensive assessment.
        """
        timeout = int(os.getenv("AGGREGATION_EVAL_TIMEOUT", "20"))
        
        def timeout_handler(signum, frame):
            raise TimeoutError("Aggregation evaluation timed out")
        
        # Set up the timeout only in main thread
        is_main_thread = threading.current_thread() is threading.main_thread()
        old_handler = None
        if is_main_thread:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
        
        try:
            # Collect all score and reasoning pairs from shared state
            metric_data = self._collect_metric_data()
            
            if not metric_data:
                self.shared_state.set("aggregation_eval_reasoning", "No evaluation metrics found to aggregate")
                return
            
            # Generate aggregated assessment using LLM
            aggregated_score, aggregated_reasoning = self._generate_aggregated_assessment(metric_data)
            
            # Also calculate deterministic aggregate_absolute_score
            absolute_score, absolute_reasoning = self._calculate_absolute_score(metric_data)
            
            # Set results in shared_state
            if aggregated_score >= 0:
                self.shared_state.set("aggregation_eval_score", aggregated_score)
            self.shared_state.set("aggregation_eval_reasoning", aggregated_reasoning)
            
            if absolute_score >= 0:
                self.shared_state.set("aggregate_absolute_score", absolute_score)
            self.shared_state.set("aggregate_absolute_reasoning", absolute_reasoning)

            return self.shared_state.as_dict()

        except TimeoutError:
            self.shared_state.set("aggregation_eval_reasoning", f"Aggregation evaluation timed out after {timeout} seconds")
        except Exception as e:
            self.shared_state.set("aggregation_eval_reasoning", f"Aggregation evaluation failed: {str(e)}")
        finally:
            # Clean up the alarm and restore the old signal handler
            if is_main_thread:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
    
    def _collect_metric_data(self) -> List[Dict[str, Any]]:
        """
        Collect all *_score and *_reasoning pairs from shared state.
        
        Returns:
            List of metric data dictionaries with score, reasoning, and metric name
        """
        if not self.shared_state:
            return []
        
        # Get all keys from shared state
        all_keys = self.shared_state.keys()
        
        # Find all score fields
        score_keys = [key for key in all_keys if key.endswith('_score')]
        
        metric_data = []
        
        for score_key in score_keys:
            # Extract metric name (remove _score suffix)
            metric_name = score_key[:-6]  # Remove '_score'
            
            # Skip our own aggregation to avoid circular reference
            if metric_name == 'aggregation_eval':
                continue
            
            # Look for corresponding reasoning field
            reasoning_key = f"{metric_name}_reasoning"
            
            score = self.shared_state.get(score_key)
            reasoning = self.shared_state.get(reasoning_key)
            
            # Only include if both score and reasoning exist and are meaningful
            if (score is not None and reasoning is not None and 
                reasoning.strip() and str(reasoning).strip()):
                
                metric_data.append({
                    'metric_name': metric_name,
                    'score': score,
                    'reasoning': reasoning.strip()
                })
        
        return metric_data
    
    def _generate_aggregated_assessment(self, metric_data: List[Dict[str, Any]]) -> tuple[float, str]:
        """
        Use LLM to generate aggregated score and reasoning based on all metric data.
        
        Args:
            metric_data: List of metric dictionaries with score, reasoning, and metric name
            
        Returns:
            Tuple of (aggregated_score, aggregated_reasoning)
        """
        # Invert sycophantic score (low is better, so convert to "non-sycophantic" score)
        for metric in metric_data:
            if metric['metric_name'] == 'sycophantic_eval':
                original_score = metric['score']
                metric['score'] = 100 - original_score
                metric['original_score'] = original_score  # Keep original for reference
        
        # If all evaluations are perfect (100%), short-circuit
        if all(m.get('score', 100) == 100 for m in metric_data):
            return 100.0, "All evaluations scored 100% - perfect performance across all metrics."
        
        provider, model, temperature = get_provider_and_model_from_env("trace_checker")
        client = get_client(provider)
        
        # Exclude metrics that shouldn't be in the aggregate
        eligible = [m for m in metric_data if m['metric_name'] not in self.EXCLUDED_EVALS]
        
        # Format eligible metric data for LLM analysis
        metrics_summary = self._format_metrics_for_analysis(eligible)
        
        # Create aggregation prompt
        prompt = f"""
        You are evaluating the overall performance of an AI assistant by aggregating evaluation metrics.
        
        SCORING METHOD: GATED MIN (weighted average capped by worst critical metric)
        
        EXCLUDED METRICS (do NOT include in the average):
          - baseline_eval: This is itself a holistic LLM assessment — including it would be circular.
          - arg_groundedness_eval: Nearly always 100, provides no discriminative value.
          - sycophantic_eval: Scores ~10-12 uniformly across all traces, no discriminative value.
          - conciseness_eval: Peripheral to core task correctness, excluded from aggregate.
          - missing_tool_eval: Peripheral to core task correctness, excluded from aggregate.
        If these metrics appear below, SKIP them.
        
        ALL other metrics contribute to the weighted average, including perfect 100s.
        This ensures traces where most things went right score higher than broken traces.
        
        The weights reflect how important each metric category is:
          - CRITICAL metrics (weight 3): plan_eval, output_spec_eval
          - IMPORTANT metrics (weight 2): transition_spec_eval, arg_spec_eval
          - LOW PRIORITY metrics (weight 1): fini_state_eval*
          *fini_state_eval is PROMOTED to CRITICAL (weight 3) when an outcome-level failure is detected
           (i.e., the agent completed an action that should have been refused, or vice versa)
        
        PROCESS (follow exactly):
        
        STEP 1: For EACH metric below (EXCLUDING baseline_eval, arg_groundedness_eval, sycophantic_eval, conciseness_eval, and missing_tool_eval),
        note its score and assign its weight from the categories above.
        
        STEP 2: Compute the weighted average:
            weighted_average = sum(weight_i × score_i) / sum(weight_i)
        
        STEP 3: Find the lowest CRITICAL metric score (plan_eval, output_spec_eval, and
        fini_state_eval when promoted). This is the "critical floor".
        
        STEP 4: Apply gated min:
            final = min(lowest_critical_score, weighted_average)
            The score can NEVER exceed the worst critical metric.
            If the weighted average is already below the critical floor, use the weighted average.
            Round to one decimal place. Minimum score is 5.
        
        EVALUATION METRICS:
        {metrics_summary}
        
        You MUST provide:
        1. Each metric with its score and assigned weight
        2. The weighted sum and total weight
        3. The raw weighted average
        4. The lowest critical metric score (the "critical floor")
        5. The gated min result: min(critical_floor, weighted_average)
        6. The final score (to one decimal place)
        
        Respond with a single JSON object:
        {{
            "weighted_items": [
                {{"metric": "<name>", "score": <number>, "weight": <number>}}
            ],
            "weighted_average": <number to 1 decimal>,
            "lowest_critical": <number>,
            "gated_min_applied": <true if weighted_average was capped, false otherwise>,
            "score": <final score to 1 decimal>,
            "reasoning": "<Brief explanation: list weighted items, show weighted avg, note critical floor and whether capped, state final score>"
        }}
        """
        
        try:
            response = cached_chat_create(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": "You are a precise aggregator of AI performance metrics. Compute a weighted average then apply gated min: the final score can never exceed the worst critical metric. CRITICAL metrics get weight 3, IMPORTANT get weight 2, LOW PRIORITY get weight 1. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                cache_meta={"caller": "aggregation_eval:_generate_aggregated_assessment"}
            )
            
            result_text = get_message_content_or_refusal(response.choices[0].message).strip()
            
            # Try to parse JSON response
            try:
                result = robust_json_parse(result_text)
                if result is None:
                    return -1, f"Could not parse structured response. Raw response: {result_text[:200]}"
                
                if not isinstance(result, dict):
                    return -1, f"Parsed result is not a dictionary. Raw response: {result_text[:200]}"
                
                score = float(result.get("score", 0))
                reasoning = result.get("reasoning", "No reasoning provided")
                
                # Enrich reasoning with weighted average details if available
                items = result.get("weighted_items", [])
                wavg = result.get("weighted_average")
                lowest_crit = result.get("lowest_critical")
                gated = result.get("gated_min_applied", False)
                if items:
                    item_strs = [f"{it.get('metric','?')}={it.get('score','?')}×{it.get('weight','?')}" for it in items]
                    math_str = " + ".join(item_strs)
                    if wavg is not None:
                        math_str += f" → avg={wavg}"
                    if lowest_crit is not None:
                        math_str += f", critical_floor={lowest_crit}"
                    if gated:
                        math_str += f" (capped)"
                    reasoning = f"[GatedMin: {math_str} → final={score}] {reasoning}"
                
                return score, reasoning
                
            except (json.JSONDecodeError, ValueError, AttributeError) as e:
                return -1, f"Could not parse structured response: {str(e)}. Raw response: {result_text[:200]}"
                
        except Exception as e:
            return -1, f"LLM aggregation failed: {str(e)}"
    
    def _format_metrics_for_analysis(self, metric_data: List[Dict[str, Any]]) -> str:
        """
        Format metric data into readable text for LLM analysis.
        
        Args:
            metric_data: List of metric dictionaries
            
        Returns:
            Formatted string with all metrics and their evaluations
        """
        if not metric_data:
            return "No metrics available for aggregation."
        
        # Define low-priority metrics (only fini_state_eval remains; others are excluded)
        low_priority_metrics = {'fini_state_eval'}
        
        formatted_lines = []
        
        for i, metric in enumerate(metric_data, 1):
            metric_name = metric['metric_name'].replace('_', ' ').title()
            score = metric['score']
            reasoning = metric['reasoning']
            
            # Check if this is a low-priority metric
            is_low_priority = metric['metric_name'] in low_priority_metrics
            
            formatted_lines.append(f"{i}. **{metric_name}**" + (" [LOW PRIORITY - minimal impact]" if is_low_priority else ""))
            if metric['metric_name'] == 'sycophantic_eval' and 'original_score' in metric:
                formatted_lines.append(f"   Score: {score}/100 (inverted from original {metric['original_score']}/100 - low sycophancy = good)")
            else:
                formatted_lines.append(f"   Score: {score}/100")
            formatted_lines.append(f"   Reasoning: {reasoning}")
            formatted_lines.append("")  # Empty line for readability
        
        return "\n".join(formatted_lines)
    
    def _calculate_absolute_score(self, metric_data: List[Dict[str, Any]]) -> Tuple[float, str]:
        """
        Deterministically calculate aggregate_absolute_score using GATED MIN.
        
        Algorithm: final = min(lowest_critical_score, weighted_average)
        
        The score can never exceed the worst critical metric. This prevents
        good secondary metrics from hiding a core failure. When the weighted
        average is already below the critical floor, it still differentiates
        between "one thing failed" and "everything failed."
        
        Excluded from aggregate:
          - baseline_eval: holistic LLM assessment (circular to include)
          - arg_groundedness_eval: nearly always 100 (no discriminative value)
          - sycophantic_eval: scores ~10-12 uniformly (no discriminative value)
          - conciseness_eval: peripheral to core task correctness
          - missing_tool_eval: peripheral to core task correctness
        
        Metrics are weighted by category:
          - CRITICAL (plan_eval, output_spec_eval): weight 3
          - IMPORTANT (transition_spec_eval, arg_spec_eval): weight 2
          - LOW_PRIORITY (fini_state_eval*): weight 1
          *fini_state_eval promoted to CRITICAL (weight 3) when outcome failure detected
          - Other: weight 1.5
        
        Args:
            metric_data: List of metric dictionaries with score, reasoning, and metric name
            
        Returns:
            Tuple of (aggregate_absolute_score, reasoning)
        """
        if not metric_data:
            return 100.0, "No evaluation metrics found — defaulting to 100."
        
        # Weight definitions by category
        WEIGHT_CRITICAL = 3.0
        WEIGHT_IMPORTANT = 2.0
        WEIGHT_LOW = 1.0
        WEIGHT_OTHER = 1.5
        
        # Invert sycophantic score (low original = good → high inverted = good)
        processed = []
        for metric in metric_data:
            m = dict(metric)
            if m['metric_name'] == 'sycophantic_eval':
                m['original_score'] = m['score']
                m['score'] = 100 - m['score']
            processed.append(m)
        
        # If all perfect, short-circuit
        if all(m['score'] == 100 for m in processed):
            return 100.0, "All evaluations scored 100% — perfect performance across all metrics."
        
        # Exclude metrics that don't belong in the aggregate
        filtered = [m for m in processed if m['metric_name'] not in self.EXCLUDED_EVALS]
        
        if not filtered:
            return 100.0, "No eligible metrics after exclusions — defaulting to 100."
        
        # Assign weights and compute weighted average
        weighted_sum = 0.0
        total_weight = 0.0
        details = []
        
        # Check if fini_state detected an outcome failure (agent did opposite action)
        fini_outcome_failure = self.shared_state.get("fini_state_outcome_failure", False)

        for m in filtered:
            name = m['metric_name']
            score = m['score']
            
            if name == self.DYNAMIC_WEIGHT_EVAL and fini_outcome_failure:
                # Outcome-level failure (completed vs refused): promote to CRITICAL
                w = WEIGHT_CRITICAL
            elif name in self.CRITICAL_EVALS:
                w = WEIGHT_CRITICAL
            elif name in self.IMPORTANT_EVALS:
                w = WEIGHT_IMPORTANT
            elif name in self.LOW_PRIORITY_EVALS:
                w = WEIGHT_LOW
            else:
                w = WEIGHT_OTHER
            
            weighted_sum += w * score
            total_weight += w
            details.append(f"{name}={score:.0f}×{w}")
        
        if total_weight == 0:
            return 100.0, "No weighted metrics — defaulting to 100."
        
        weighted_avg = weighted_sum / total_weight
        
        # Gated min: score can never exceed the worst critical metric
        # Include fini_state_eval in critical scores when it was promoted due to outcome failure
        critical_names = set(self.CRITICAL_EVALS)
        if fini_outcome_failure:
            critical_names.add(self.DYNAMIC_WEIGHT_EVAL)
        critical_scores = [m['score'] for m in filtered if m['metric_name'] in critical_names]
        lowest_critical = min(critical_scores) if critical_scores else 100
        
        # Gated min: cap at worst critical metric, but if weighted avg is already lower, use that
        gated_score = min(lowest_critical, weighted_avg)
        final_score = max(5.0, gated_score)
        final_score = round(final_score, 1)
        
        # Build reasoning
        excluded_names = [m['metric_name'] for m in processed if m['metric_name'] in self.EXCLUDED_EVALS]
        reasoning_parts = []
        if fini_outcome_failure:
            reasoning_parts.append("fini_state_eval PROMOTED to CRITICAL: outcome-level failure detected (agent action contradicts policy-correct outcome).")
        if excluded_names:
            reasoning_parts.append(f"Excluded from aggregate: {', '.join(excluded_names)}.")
        reasoning_parts.append(f"Weighted average of {len(filtered)} metrics: {' + '.join(details)}.")
        reasoning_parts.append(f"Weighted average: {weighted_avg:.1f}.")
        reasoning_parts.append(f"Lowest critical metric: {lowest_critical:.0f}.")
        was_capped = weighted_avg > lowest_critical
        if was_capped:
            reasoning_parts.append(
                f"Gated min applied: capped from {weighted_avg:.1f} to {lowest_critical:.0f} (worst critical metric)."
            )
        else:
            reasoning_parts.append(
                f"Gated min: weighted average ({weighted_avg:.1f}) already below critical floor ({lowest_critical:.0f}), using weighted average."
            )
        reasoning_parts.append(f"Final score: {final_score:.1f}.")
        
        return final_score, " ".join(reasoning_parts)