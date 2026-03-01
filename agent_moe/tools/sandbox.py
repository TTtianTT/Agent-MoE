"""
Secure code execution sandbox for Agent-MoE.

Provides isolated Python code execution with resource limits and safety measures.
"""

from __future__ import annotations

import ast
import hashlib
import io
import logging
import multiprocessing
import os
import signal
import sys
import tempfile
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Result Types
# =============================================================================


@dataclass
class SandboxResult:
    """Result from sandbox code execution.

    Attributes:
        success: Whether execution succeeded
        output: Standard output from execution
        error: Error message if failed
        return_value: Return value from the code (if any)
        execution_time_ms: Execution time in milliseconds
        memory_used_mb: Approximate memory used in MB
        variables: Captured local variables after execution
    """

    success: bool
    output: str = ""
    error: Optional[str] = None
    return_value: Any = None
    execution_time_ms: float = 0.0
    memory_used_mb: float = 0.0
    variables: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "return_value": str(self.return_value) if self.return_value else None,
            "execution_time_ms": self.execution_time_ms,
            "memory_used_mb": self.memory_used_mb,
        }


# =============================================================================
# Code Validation
# =============================================================================


class CodeValidator:
    """Validates code for safety before execution."""

    # Dangerous modules that should not be imported
    BLOCKED_MODULES: set[str] = {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "ftplib",
        "smtplib",
        "pickle",
        "marshal",
        "shelve",
        "ctypes",
        "multiprocessing",
        "threading",
        "_thread",
        "signal",
        "resource",
        "pty",
        "tty",
        "termios",
        "fcntl",
        "grp",
        "pwd",
        "spwd",
        "crypt",
        "ssl",
        "tempfile",
    }

    # Dangerous built-in functions
    BLOCKED_BUILTINS: set[str] = {
        "exec",
        "eval",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "memoryview",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
    }

    @classmethod
    def validate(cls, code: str) -> tuple[bool, Optional[str]]:
        """Validate code for safety.

        Args:
            code: Python code to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {e}"

        for node in ast.walk(tree):
            # Check imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module_name = alias.name.split(".")[0]
                    if module_name in cls.BLOCKED_MODULES:
                        return False, f"Blocked import: {module_name}"

            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module_name = node.module.split(".")[0]
                    if module_name in cls.BLOCKED_MODULES:
                        return False, f"Blocked import: {module_name}"

            # Check function calls
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in cls.BLOCKED_BUILTINS:
                        return False, f"Blocked builtin: {node.func.id}"

            # Check attribute access (e.g., os.system)
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name):
                    if node.value.id in cls.BLOCKED_MODULES:
                        return False, f"Blocked module access: {node.value.id}"

        return True, None


# =============================================================================
# Execution Worker
# =============================================================================


def _execute_code_worker(
    code: str,
    timeout: float,
    result_queue: multiprocessing.Queue,
) -> None:
    """Worker function that executes code in a separate process.

    Args:
        code: Code to execute
        timeout: Timeout in seconds
        result_queue: Queue to put results
    """
    import time
    import traceback

    start_time = time.time()
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    # Restricted builtins
    safe_builtins = {
        k: v
        for k, v in __builtins__.items()
        if k not in CodeValidator.BLOCKED_BUILTINS
    } if isinstance(__builtins__, dict) else {
        k: getattr(__builtins__, k)
        for k in dir(__builtins__)
        if k not in CodeValidator.BLOCKED_BUILTINS and not k.startswith("_")
    }

    # Safe globals with restricted builtins
    safe_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "__sandbox__",
        "__doc__": None,
    }

    # Add safe standard library modules
    import math
    import random
    import json
    import re
    import collections
    import itertools
    import functools
    import operator
    import string
    import decimal
    import fractions
    import statistics

    safe_globals.update({
        "math": math,
        "random": random,
        "json": json,
        "re": re,
        "collections": collections,
        "itertools": itertools,
        "functools": functools,
        "operator": operator,
        "string": string,
        "decimal": decimal,
        "fractions": fractions,
        "statistics": statistics,
    })

    local_vars: dict[str, Any] = {}

    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            exec(code, safe_globals, local_vars)

        execution_time = (time.time() - start_time) * 1000

        # Filter out non-serializable values
        serializable_vars = {}
        for k, v in local_vars.items():
            if not k.startswith("_"):
                try:
                    # Test if serializable
                    str(v)
                    serializable_vars[k] = repr(v)
                except Exception:
                    pass

        result = SandboxResult(
            success=True,
            output=stdout_capture.getvalue(),
            error=stderr_capture.getvalue() or None,
            return_value=local_vars.get("result"),
            execution_time_ms=execution_time,
            variables=serializable_vars,
        )
        result_queue.put(result)

    except Exception as e:
        execution_time = (time.time() - start_time) * 1000
        result = SandboxResult(
            success=False,
            output=stdout_capture.getvalue(),
            error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            execution_time_ms=execution_time,
        )
        result_queue.put(result)


# =============================================================================
# Secure Sandbox
# =============================================================================


class SecureSandbox:
    """Secure sandbox for Python code execution.

    Executes code in an isolated subprocess with resource limits.
    """

    def __init__(
        self,
        timeout: float = 30.0,
        max_output_chars: int = 10000,
        validate_code: bool = True,
    ):
        """Initialize the sandbox.

        Args:
            timeout: Maximum execution time in seconds
            max_output_chars: Maximum output characters
            validate_code: Whether to validate code before execution
        """
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.validate_code = validate_code
        self._cache: dict[str, SandboxResult] = {}

    def _cache_key(self, code: str) -> str:
        """Generate cache key for code."""
        return hashlib.sha256(code.encode()).hexdigest()[:16]

    def execute(
        self,
        code: str,
        use_cache: bool = True,
    ) -> SandboxResult:
        """Execute Python code in the sandbox.

        Args:
            code: Python code to execute
            use_cache: Whether to use cached results

        Returns:
            SandboxResult with execution results
        """
        code = code.strip()

        # Check cache
        if use_cache:
            cache_key = self._cache_key(code)
            if cache_key in self._cache:
                logger.debug(f"Sandbox cache hit for key {cache_key}")
                return self._cache[cache_key]

        # Validate code
        if self.validate_code:
            is_valid, error = CodeValidator.validate(code)
            if not is_valid:
                return SandboxResult(
                    success=False,
                    error=f"Code validation failed: {error}",
                )

        # Execute in subprocess
        result_queue: multiprocessing.Queue = multiprocessing.Queue()
        process = multiprocessing.Process(
            target=_execute_code_worker,
            args=(code, self.timeout, result_queue),
        )

        try:
            process.start()
            process.join(timeout=self.timeout)

            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                result = SandboxResult(
                    success=False,
                    error=f"Execution timed out after {self.timeout} seconds",
                )
            else:
                if not result_queue.empty():
                    result = result_queue.get_nowait()
                else:
                    result = SandboxResult(
                        success=False,
                        error="No result returned from execution",
                    )

        except Exception as e:
            result = SandboxResult(
                success=False,
                error=f"Sandbox error: {e}",
            )
        finally:
            if process.is_alive():
                process.kill()

        # Truncate output if needed
        if len(result.output) > self.max_output_chars:
            result.output = (
                result.output[: self.max_output_chars]
                + f"\n... [truncated, {len(result.output)} total chars]"
            )

        # Cache successful results
        if use_cache and result.success:
            self._cache[cache_key] = result

        return result

    def execute_with_test(
        self,
        code: str,
        test_code: str,
    ) -> tuple[SandboxResult, SandboxResult]:
        """Execute code and then run tests against it.

        Args:
            code: Main code to execute
            test_code: Test code to run after main code

        Returns:
            Tuple of (code_result, test_result)
        """
        # First execute the main code
        code_result = self.execute(code, use_cache=False)

        if not code_result.success:
            return code_result, SandboxResult(
                success=False,
                error="Skipped tests due to code execution failure",
            )

        # Combine code with tests
        combined = f"{code}\n\n# Tests\n{test_code}"
        test_result = self.execute(combined, use_cache=False)

        return code_result, test_result

    def clear_cache(self) -> None:
        """Clear the execution cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Get the number of cached results."""
        return len(self._cache)


# =============================================================================
# Factory Function
# =============================================================================


def create_sandbox(
    timeout: float = 30.0,
    validate_code: bool = True,
) -> SecureSandbox:
    """Create a secure sandbox instance.

    Args:
        timeout: Maximum execution time
        validate_code: Whether to validate code

    Returns:
        Configured SecureSandbox instance
    """
    return SecureSandbox(
        timeout=timeout,
        validate_code=validate_code,
    )
