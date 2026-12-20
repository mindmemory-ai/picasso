#!/usr/bin/env python3
"""Launch the PWR-SIM web dashboard."""
import sys
import os

_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJ_ROOT)

from src.dashboard.app import app

if __name__ == '__main__':
    print("=" * 60)
    print("  PWR-SIM Dashboard — 核电站仿真引擎")
    print("  http://127.0.0.1:8050")
    print("=" * 60)
    app.run(debug=True, host='127.0.0.1', port=8050)
