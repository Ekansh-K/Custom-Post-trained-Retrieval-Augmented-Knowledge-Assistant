#!/usr/bin/env python3
"""Stage 1 eval: same 300 ids, hybrid default, SFT adapter."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

script = Path(__file__).with_name("eval_s0.py")
sys.argv = [str(script), "--adapter", "artifacts/s1_sft", "--report", "artifacts/s1_report.md", *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")

