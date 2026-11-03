import ast
import asyncio
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Set

@dataclass
class SandboxExecutionResult:
    language: str
    stdout: str
    stderr: str
    exit_code: int
    execution_ms: int
    timed_out: bool = False

class SecurityViolationError(ValueError):
    """Raised when sandbox code attempts forbidden host or network operations."""
    pass

class IsolatedCodeSandboxRunner:
    FORBIDDEN_PYTHON_MODULES: Set[str] = {
        "subprocess",
        "socket",
        "shutil",
        "pty",
        "ctypes",
        "multiprocessing",
        "urllib",
        "http",
        "ftplib",
        "telnetlib",
    }
    FORBIDDEN_PYTHON_BUILTINS: Set[str] = {"eval", "exec", "compile", "__import__", "open"}

    def __init__(self, max_output_bytes: int = 32768):
        self.max_output_bytes = max_output_bytes

    def validate_python_safety(self, source_code: str) -> None:
        """Inspects Python AST to block dangerous imports, file I/O, or dunder escapes."""
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            # Allow syntax errors to be reported naturally by the Python interpreter
            return

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in self.FORBIDDEN_PYTHON_MODULES:
                        raise SecurityViolationError(
                            f"Import of restricted module '{root_mod}' is blocked in LUMO Sandbox."
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod in self.FORBIDDEN_PYTHON_MODULES:
                        raise SecurityViolationError(
                            f"Import from restricted module '{root_mod}' is blocked in LUMO Sandbox."
                        )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in self.FORBIDDEN_PYTHON_BUILTINS:
                    raise SecurityViolationError(
                        f"Call to restricted builtin '{node.func.id}()' is blocked in LUMO Sandbox."
                    )
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
                if node.attr in {"__subclasses__", "__globals__", "__builtins__", "__mro__"}:
                    raise SecurityViolationError(
                        f"Access to restricted dunder attribute '{node.attr}' is blocked."
                    )

    async def execute(
        self,
        language: str,
        source_code: str,
        stdin: Optional[str] = None,
        timeout_seconds: float = 5.0,
    ) -> SandboxExecutionResult:
        if language == "python":
            self.validate_python_safety(source_code)
            ext, cmd_prefix = ".py", ["python3", "-I", "-B"]
        elif language == "javascript":
            ext, cmd_prefix = ".js", ["node"]
        elif language == "bash":
            ext, cmd_prefix = ".sh", ["bash", "--noprofile", "--norc"]
        else:
            raise ValueError(f"Unsupported sandbox language: {language}")

        with tempfile.TemporaryDirectory(prefix="lumo_sbx_") as tmp_dir:
            script_path = Path(tmp_dir) / f"main{ext}"
            script_path.write_text(source_code, encoding="utf-8")

            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": tmp_dir,
                "TMPDIR": tmp_dir,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
            }

            start_t = time.perf_counter()
            timed_out = False

            proc = await asyncio.create_subprocess_exec(
                *cmd_prefix,
                str(script_path),
                stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmp_dir,
                env=clean_env,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(input=stdin.encode("utf-8") if stdin else None),
                    timeout=timeout_seconds,
                )
                exit_code = proc.returncode if proc.returncode is not None else 0
            except asyncio.TimeoutError:
                timed_out = True
                proc.kill()
                await proc.wait()
                stdout_bytes = b""
                stderr_bytes = f"Execution timed out after {timeout_seconds:.1f} seconds.".encode("utf-8")
                exit_code = 124

            elapsed_ms = int((time.perf_counter() - start_t) * 1000)
            stdout_str = stdout_bytes[: self.max_output_bytes].decode("utf-8", errors="replace")
            stderr_str = stderr_bytes[: self.max_output_bytes].decode("utf-8", errors="replace")

            return SandboxExecutionResult(
                language=language,
                stdout=stdout_str,
                stderr=stderr_str,
                exit_code=exit_code,
                execution_ms=elapsed_ms,
                timed_out=timed_out,
            )

sandbox_runner = IsolatedCodeSandboxRunner()
