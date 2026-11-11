# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import re
import time
import threading
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import get_client, get_provider_and_model_from_env, print_header, print_success, print_warning, print_error, Colors, loading_spinner

class LLMHealthResult:
    """Represents the health check result for a single model"""
    
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        self.status = "UNKNOWN"
        self.response_time = None
        self.error_message = None
        self.services = []  # List of services that use this model
        
    @property
    def model_key(self) -> str:
        return f"{self.provider}:{self.model}"
        
    @property
    def is_healthy(self) -> bool:
        return self.status == "PASS"
        
    @property
    def is_slow(self) -> bool:
        return self.status == "SLOW"
        
    @property
    def has_failed(self) -> bool:
        return self.status in ["FAIL", "TIMEOUT", "INVALID"]

class LLMHealthChecker:
    """Comprehensive LLM health checking system"""
    
    def __init__(self, src_dir: Optional[Path] = None):
        self.src_dir = src_dir or Path(__file__).parent
        self.results: Dict[str, LLMHealthResult] = {}
        self.service_to_models: Dict[str, List[str]] = {}
        self.slow_threshold = 10.0  # seconds
        self.timeout = 30.0  # seconds
        
    def discover_llm_variables(self) -> Dict[str, List[str]]:
        """
        Discover all LLM environment variables used in the codebase
        Returns dict mapping service_name -> list of model configs
        """
        llm_vars = {}
        
        # Search for get_provider_and_model_from_env calls
        pattern = r'get_provider_and_model_from_env\(\s*["\']([^"\']+)["\']\s*\)'
        
        for py_file in self.src_dir.rglob("*.py"):
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    matches = re.findall(pattern, content)
                    for match in matches:
                        service_name = match.upper()
                        env_var = f"{service_name}_LLM"
                        
                        # Get the actual environment value
                        env_value = os.getenv(env_var)
                        if not env_value:
                            env_value = os.getenv("DEFAULT_LLM")
                        
                        if env_value:
                            if service_name not in llm_vars:
                                llm_vars[service_name] = []
                            llm_vars[service_name].append(env_value)
            except Exception as e:
                print_warning(f"Error reading {py_file}: {e}")
                
        # Also check for DEFAULT_LLM
        default_llm = os.getenv("DEFAULT_LLM")
        if default_llm:
            llm_vars["DEFAULT"] = [default_llm]
            
        return llm_vars
    
    def parse_unique_models(self, llm_configs: Dict[str, List[str]]) -> Set[Tuple[str, str]]:
        """
        Parse unique (provider, model) combinations from config values
        Ignores temperature differences - treats same provider:model as identical
        """
        unique_models = set()
        
        for service_name, configs in llm_configs.items():
            for config in configs:
                # Handle semicolon-separated multiple models
                models = config.split(';')
                for model_config in models:
                    model_config = model_config.strip()
                    if ':' in model_config:
                        parts = model_config.split(':')
                        if len(parts) >= 2:
                            provider = parts[0].strip()
                            # Model might contain colons, but exclude temperature (last numeric part)
                            model_parts = parts[1:]
                            
                            # Check if last part is a temperature (numeric)
                            if len(parts) > 2:
                                try:
                                    # Try to parse the last part as temperature
                                    float(parts[-1].strip())
                                    # If successful, exclude it from model name
                                    model_parts = parts[1:-1]
                                except ValueError:
                                    # If it fails, include all parts in model name
                                    model_parts = parts[1:]
                            
                            model = ':'.join(model_parts).strip()
                            unique_models.add((provider, model))
                            
        return unique_models
    
    def map_services_to_models(self, llm_configs: Dict[str, List[str]]) -> None:
        """Map each service to the models it uses"""
        self.service_to_models = {}
        
        for service_name, configs in llm_configs.items():
            service_models = []
            for config in configs:
                models = config.split(';')
                for model_config in models:
                    model_config = model_config.strip()
                    if ':' in model_config:
                        parts = model_config.split(':')
                        if len(parts) >= 2:
                            provider = parts[0].strip()
                            model_parts = parts[1:]
                            
                            # Handle temperature
                            if len(parts) > 2:
                                try:
                                    # Try to parse the last part as temperature
                                    float(parts[-1].strip())
                                    # If successful, exclude it from model name
                                    model_parts = parts[1:-1]
                                except ValueError:
                                    # If it fails, include all parts in model name
                                    model_parts = parts[1:]
                            
                            model = ':'.join(model_parts).strip()
                            model_key = f"{provider}:{model}"
                            service_models.append(model_key)
                            
            self.service_to_models[service_name] = service_models
    
    def test_single_model(self, provider: str, model: str) -> LLMHealthResult:
        """Test a single model's health"""
        result = LLMHealthResult(provider, model)
        
        try:
            # Test 1: Client instantiation
            start_time = time.time()
            client = get_client(provider)
            
            # Test 2: Simple completion
            test_prompt = "Respond with any text."
            
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": test_prompt}],
                temperature=1.0,
                timeout=self.timeout
            )
            
            end_time = time.time()
            result.response_time = end_time - start_time
            
            # Test 3: Validate response
            if response.choices and len(response.choices) > 0:
                response_text = response.choices[0].message.content
                if response_text and response_text.strip():
                    if result.response_time > self.slow_threshold:
                        result.status = "SLOW"
                    else:
                        result.status = "PASS"
                else:
                    result.status = "INVALID"
                    result.error_message = f"Empty response: {response_text}"
            else:
                result.status = "INVALID"
                result.error_message = "No response content received"
                
        except Exception as e:
            result.status = "FAIL"
            result.error_message = str(e)
            if "timeout" in str(e).lower():
                result.status = "TIMEOUT"
                
        return result
    
    def run_comprehensive_check(self, max_workers: int = 3) -> Dict[str, LLMHealthResult]:
        """Run comprehensive health check on all discovered models"""
        
        print_header("LLM Health Check")
        
        # Discover all LLM variables
        print("🔍 Discovering LLM configurations...")
        llm_configs = self.discover_llm_variables()
        
        if not llm_configs:
            print_warning("No LLM configurations found!")
            return {}
        
        print(f"📋 Found {len(llm_configs)} LLM services")
        
        # Parse unique models
        unique_models = self.parse_unique_models(llm_configs)
        print(f"🎯 Testing {len(unique_models)} unique models")
        
        # Map services to models
        self.map_services_to_models(llm_configs)
        
        # Test models in parallel
        with loading_spinner("Testing LLM health"):
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_model = {
                    executor.submit(self.test_single_model, provider, model): (provider, model)
                    for provider, model in unique_models
                }
                
                for future in as_completed(future_to_model):
                    provider, model = future_to_model[future]
                    try:
                        result = future.result()
                        self.results[result.model_key] = result
                    except Exception as e:
                        # Create failed result
                        result = LLMHealthResult(provider, model)
                        result.status = "FAIL"
                        result.error_message = f"Test execution failed: {e}"
                        self.results[result.model_key] = result
        
        # Map services to results
        for service_name, model_keys in self.service_to_models.items():
            for model_key in model_keys:
                if model_key in self.results:
                    self.results[model_key].services.append(service_name)
        
        return self.results
    
    def print_detailed_results(self) -> None:
        """Print detailed, verbose health check results"""
        if not self.results:
            print_error("No health check results to display")
            return
        
        # Sort results by status (PASS, SLOW, FAIL, etc.)
        status_order = {"PASS": 0, "SLOW": 1, "TIMEOUT": 2, "INVALID": 3, "FAIL": 4}
        sorted_results = sorted(
            self.results.values(),
            key=lambda r: (status_order.get(r.status, 5), r.model_key)
        )
        
        print(f"\n{Colors.HEADER}╭─ Health Check Results {'─' * 30}╮{Colors.END}")
        
        # Summary statistics
        total_models = len(self.results)
        passed = sum(1 for r in self.results.values() if r.is_healthy)
        slow = sum(1 for r in self.results.values() if r.is_slow)
        failed = sum(1 for r in self.results.values() if r.has_failed)
        
        print(f"{Colors.HEADER}│ Total: {total_models} models, {passed} healthy, {slow} slow, {failed} failed{' ' * (42 - len(str(total_models)) - len(str(passed)) - len(str(slow)) - len(str(failed)))}│{Colors.END}")
        print(f"{Colors.HEADER}├{'─' * 50}┤{Colors.END}")
        
        # Detailed results
        for result in sorted_results:
            status_icon = self._get_status_icon(result.status)
            status_color = self._get_status_color(result.status)
            
            # Format timing info
            timing_info = ""
            if result.response_time is not None:
                timing_info = f"({result.response_time:.1f}s)"
            
            # Format service usage
            service_count = len(result.services)
            service_text = f"Used by {service_count} service{'s' if service_count != 1 else ''}"
            
            print(f"{Colors.HEADER}│{Colors.END} {status_color}{status_icon} {result.model_key:<25}{Colors.END} {timing_info:<8} {Colors.GRAY}{service_text}{Colors.END}")
            
            # Show services that use this model
            if result.services:
                services_text = ", ".join(result.services[:3])
                if len(result.services) > 3:
                    services_text += f" +{len(result.services) - 3} more"
                print(f"{Colors.HEADER}│{Colors.END}   {Colors.GRAY}└─ {services_text}{Colors.END}")
            
            # Show error details for failed models
            if result.has_failed and result.error_message:
                error_short = result.error_message[:45] + "..." if len(result.error_message) > 45 else result.error_message
                print(f"{Colors.HEADER}│{Colors.END}   {Colors.RED}Error: {error_short}{Colors.END}")
        
        print(f"{Colors.HEADER}╰{'─' * 50}╯{Colors.END}")
        
        # Show impact analysis
        self._print_impact_analysis()
    
    def _get_status_icon(self, status: str) -> str:
        """Get icon for status"""
        icons = {
            "PASS": "✅",
            "SLOW": "⚠️ ",
            "TIMEOUT": "⏰",
            "INVALID": "❌",
            "FAIL": "❌"
        }
        return icons.get(status, "❓")
    
    def _get_status_color(self, status: str) -> str:
        """Get color for status"""
        colors = {
            "PASS": Colors.GREEN,
            "SLOW": Colors.YELLOW,
            "TIMEOUT": Colors.RED,
            "INVALID": Colors.RED,
            "FAIL": Colors.RED
        }
        return colors.get(status, Colors.GRAY)
    
    def _print_impact_analysis(self) -> None:
        """Print analysis of what services are affected by failures"""
        failed_models = {k: v for k, v in self.results.items() if v.has_failed}
        
        if not failed_models:
            print_success("🎉 All models are healthy!")
            return
        
        print(f"\n{Colors.YELLOW}⚠️  Impact Analysis:{Colors.END}")
        
        affected_services = set()
        for model_key, result in failed_models.items():
            affected_services.update(result.services)
        
        if affected_services:
            print(f"{Colors.YELLOW}   Affected services: {', '.join(sorted(affected_services))}{Colors.END}")
            
            # Check if DEFAULT_LLM can cover failures
            default_result = self.results.get(os.getenv("DEFAULT_LLM", "").split(";")[0].strip())
            if default_result and default_result.is_healthy:
                print(f"{Colors.GREEN}   ✓ DEFAULT_LLM is healthy and will be used as fallback{Colors.END}")
            elif default_result and default_result.has_failed:
                print(f"{Colors.RED}   ✗ DEFAULT_LLM has also failed - this will cause widespread issues{Colors.END}")
        
        # Provide recovery suggestions
        self._print_recovery_suggestions(failed_models)
    
    def _print_recovery_suggestions(self, failed_models: Dict[str, LLMHealthResult]) -> None:
        """Print suggestions for fixing failed models"""
        print(f"\n{Colors.CYAN}💡 Recovery Suggestions:{Colors.END}")
        
        provider_issues = {}
        for result in failed_models.values():
            if result.provider not in provider_issues:
                provider_issues[result.provider] = []
            provider_issues[result.provider].append(result)
        
        for provider, results in provider_issues.items():
            print(f"{Colors.CYAN}   {provider.upper()}:{Colors.END}")
            
            if provider == "ollama":
                print(f"{Colors.GRAY}     • Check if Ollama server is running: {os.getenv('OLLAMA_URL', 'http://localhost:11434')}{Colors.END}")
                print(f"{Colors.GRAY}     • Verify models are installed: ollama list{Colors.END}")
                for result in results:
                    print(f"{Colors.GRAY}     • Install missing model: ollama pull {result.model}{Colors.END}")
                    
            elif provider == "openai":
                print(f"{Colors.GRAY}     • Verify OPENAI_API_KEY is set and valid{Colors.END}")
                print(f"{Colors.GRAY}     • Check OPENAI_BASE_URL configuration{Colors.END}")
                
            elif provider == "azure":
                print(f"{Colors.GRAY}     • Verify AZURE_OPENAI_API_KEY is set{Colors.END}")
                print(f"{Colors.GRAY}     • Check AZURE_OPENAI_ENDPOINT and API version{Colors.END}")
    
    def has_critical_failures(self) -> bool:
        """Check if there are any critical failures that should stop execution"""
        # If DEFAULT_LLM fails, that's critical
        default_llm = os.getenv("DEFAULT_LLM")
        if default_llm:
            default_key = default_llm.split(";")[0].strip()
            default_result = self.results.get(default_key)
            if default_result and default_result.has_failed:
                return True
        
        # If more than half of the models fail, consider it critical
        failed_count = sum(1 for r in self.results.values() if r.has_failed)
        total_count = len(self.results)
        
        return failed_count > total_count * 0.5

def run_llm_health_check() -> bool:
    """
    Run comprehensive LLM health check
    Returns True if all critical models are healthy, False otherwise
    """
    checker = LLMHealthChecker()
    checker.run_comprehensive_check()
    checker.print_detailed_results()
    
    if checker.has_critical_failures():
        print_error("🚨 Critical LLM failures detected!")
        print_error("   Please fix the issues above before continuing.")
        return False
    
    # Show warnings for non-critical issues
    failed_count = sum(1 for r in checker.results.values() if r.has_failed)
    if failed_count > 0:
        print_warning(f"⚠️  {failed_count} models have issues but system can continue with fallbacks")
    
    print_success("✅ LLM health check completed successfully!")
    return True

if __name__ == "__main__":
    # Allow running as standalone script
    success = run_llm_health_check()
    exit(0 if success else 1)
