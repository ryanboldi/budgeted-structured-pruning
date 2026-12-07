"""Run every figure and table script. CPU only, a few seconds.

  python reproduce/make_all.py
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for p in sorted(HERE.glob("fig_*.py")) + sorted(HERE.glob("table[0-9]_*.py")):
    print(f"{p.name}: ", end="", flush=True)
    runpy.run_path(str(p), run_name="__main__")
