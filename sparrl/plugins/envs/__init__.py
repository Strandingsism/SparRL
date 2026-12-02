"""Built-in environment plugins (auto-registered on import)."""

from sparrl.plugins.envs.python_sandbox import (
    PythonSandboxAdapter,
    PythonSandboxGrader,
    PythonSandboxRunner,
    SandboxConfig,
    SandboxExecResult,
    extract_python_code,
    make_python_sandbox_env,
)
from sparrl.plugins.envs.simple_verify import SimpleVerifyGrader, make_simple_verify_env

__all__ = [
    "PythonSandboxAdapter",
    "PythonSandboxGrader",
    "PythonSandboxRunner",
    "SandboxConfig",
    "SandboxExecResult",
    "SimpleVerifyGrader",
    "extract_python_code",
    "make_python_sandbox_env",
    "make_simple_verify_env",
]
