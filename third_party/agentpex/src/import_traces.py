#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Import Traces Script

This script imports traces from various formats and generates all necessary analysis
and test run files to make them compatible with the existing CLI evaluation system.

Usage:
    python import_traces.py <input_json_file> [--tau-sq]

Supported formats:
1. Standard format (default):
   {
       "system_prompt": "...",
       "tools": [...],
       "traces": [{"model": "...", "messages": [...]}]
   }

2. Tau-sq format (--tau-sq):
   {
       "info": {...},
       "tasks": [...],
       "simulations": [...]
   }

3. Langfuse (--langfuse):
   Fetches traces from Langfuse API. input_file can be a JSON config
   {"hours_back": 168, "limit": 50} or any path (defaults used).
   Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY (and optionally LANGFUSE_HOST).

The script will:
1. Generate analysis files (output_specification, transition_spec, forbidden_edges)
2. Create test_run files for each trace with analysis included
3. Generate augmentation data (plan, init_state, fini_state) for each trace
4. Create artifact directory: artifacts/{json_filename}-{hash}-{timestamp}/
"""

import sys
import os
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add src directory to path for imports
src_dir = Path(__file__).parent
sys.path.insert(0, str(src_dir))

from traces import StandardImporter, TauSqImporter, LangfuseImporter


def get_importer(input_file: str, tau_sq: bool = False, langfuse: bool = False):
    """
    Factory function to get the appropriate importer based on file format.

    Args:
        input_file: Path to the input file (or config file for --langfuse)
        tau_sq: Whether to use tau-sq importer
        langfuse: Whether to fetch and import traces from Langfuse API

    Returns:
        Appropriate importer instance
    """
    if langfuse:
        return LangfuseImporter(input_file)
    elif tau_sq:
        return TauSqImporter(input_file)
    else:
        return StandardImporter(input_file)


def set_default_import_env_vars():
    """
    Set default environment variables for trace imports.
    These can be overridden by setting environment variables before running the script.
    """
    defaults = {
        # Disable validation/regeneration for all techniques (faster imports)
        # Analysis techniques (release: output_specification, transition_spec, forbidden_edges)
        "TRANSITION_SPEC_VALIDATE_ITERS": "0",
        "OUTPUT_SPEC_VALIDATE_ITERS": "0",
        # Augmentation techniques
        "PLAN_VALIDATE_ITERS": "0",
        "INIT_FINI_VALIDATE_ITERS": "0",
    }
    
    for key, value in defaults.items():
        # Only set if not already set in environment
        if key not in os.environ:
            os.environ[key] = value
            print(f"Setting default: {key}={value}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Import traces from JSON file and generate analysis/test runs"
    )
    parser.add_argument(
        "input_file",
        help="Path to input JSON file"
    )
    parser.add_argument(
        "--tau-sq",
        action="store_true",
        help="Import tau-sq format traces (each simulation.messages becomes a trace with evaluation data)"
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Fetch traces from Langfuse API and convert to our format. input_file = optional JSON config (hours_back, limit)."
    )

    args = parser.parse_args()
    
    # Set default environment variables for imports
    set_default_import_env_vars()
    
    if not args.langfuse and not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' does not exist")
        sys.exit(1)
    
    try:
        # Get the appropriate importer
        importer = get_importer(
            args.input_file,
            tau_sq=args.tau_sq,
            langfuse=args.langfuse,
        )
        
        # Run the import process
        importer.run()
    except Exception as e:
        print(f"Error during import: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
