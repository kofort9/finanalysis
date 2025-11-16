"""
Root conftest.py to configure Python path for tests.
"""
import sys
from pathlib import Path

# Add the etf_monitor directory to Python path
sys.path.insert(0, str(Path(__file__).parent))
