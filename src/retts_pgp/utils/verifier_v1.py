"""Small SymPy execution helper used during evaluation.

Generated model outputs are untrusted code. This helper is intentionally small:
it executes snippets in a worker process with an alarm timeout and returns only
captured stdout plus a parsed numeric answer.
"""

from __future__ import annotations

import contextlib
import io
import re
import signal
import traceback
from typing import Any

import sympy as sp
from sympy import Eq, cos, pi, sin, solve, sqrt, symbols, tan


class CodeTimeoutError(Exception):
    """Raised when generated code exceeds the per-snippet timeout."""


def timeout_handler(signum, frame):
    raise CodeTimeoutError("code execution timed out")


def extract_final_answer(output: str) -> float:
    answer_tag_pattern = r"<answer>\s*([+-]?\d*\.?\d+)\s*</answer>"
    matches = re.findall(answer_tag_pattern, output)
    if matches:
        return float(matches[-1])

    final_answer_pattern = r"Final answer:\s*([+-]?\d*\.?\d+)"
    matches = re.findall(final_answer_pattern, output)
    if matches:
        return float(matches[-1])

    for line in reversed(output.strip().splitlines()):
        value = line.strip()
        if re.match(r"^[+-]?\d*\.?\d+$", value):
            return float(value)
    raise ValueError("No numeric final answer found in stdout.")


def execute_code_in_worker(code: str, timeout_seconds: int = 30) -> tuple[bool, str, Any]:
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout_seconds)
    output_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(output_buffer):
            exec_globals = {
                "sympy": sp,
                "sp": sp,
                "symbols": symbols,
                "solve": solve,
                "pi": pi,
                "sin": sin,
                "cos": cos,
                "tan": tan,
                "sqrt": sqrt,
                "Eq": Eq,
                "__builtins__": __builtins__,
            }
            exec(code, exec_globals, exec_globals)
        signal.alarm(0)
        output = output_buffer.getvalue()
        try:
            return True, output, extract_final_answer(output)
        except ValueError:
            return True, output, None
    except CodeTimeoutError:
        return False, f"Execution timed out after {timeout_seconds}s\nstdout: {output_buffer.getvalue()}", None
    except Exception as exc:
        error = f"Execution error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        stdout = output_buffer.getvalue()
        if stdout:
            error += f"\nstdout: {stdout}"
        return False, error, None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
