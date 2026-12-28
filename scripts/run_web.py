"""
Launch the AI Ticket Management Web Dashboard + Streamable HTTP MCP Server.

Usage:
    python scripts/run_web.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.web.app import main

if __name__ == "__main__":
    main()
