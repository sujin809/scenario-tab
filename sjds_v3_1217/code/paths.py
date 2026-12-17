"""Paths and the API key, configurable by environment variables. Run every script from this folder."""
import os
from pathlib import Path

# Original 1215 checkout (Shoppers meta/data, archived Type 1 responses).
SCENARIO_TAB = Path(os.environ.get('SJDS_SCENARIO_TAB', '../scenario-tab-1215'))
# Archived pilot outputs used by v3.run (cached tables and benchmark.csv).
PILOT = Path(os.environ.get('SJDS_PILOT', '../sjds_archive/pilot/v3'))


def openrouter_key():
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise RuntimeError('Set OPENROUTER_API_KEY in the environment')
    return key
