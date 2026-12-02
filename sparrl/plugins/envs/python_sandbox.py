"""OS-isolated multi-turn Python code execution sandbox environment plugin."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any

from sparrl.core.types import ProblemSpec
from sparrl.plugins.base import (
    ENV_REGISTRY,
    EnvAdapter,
    EnvPlugin,
    PerRolloutGrader,
    StepResult,
)

_CODE_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

_SANDBOX_WRAPPER_SRC = """
import resource
import runpy
import sys

cpu_sec = int(sys.argv[1])
mem_bytes = int(sys.argv[2])
target_script = sys.argv[3]

if cpu_sec > 0:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
if mem_bytes > 0:
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))

runpy.run_path(target_script, run_name="__main__")
""".lstrip()


def extract_python_code(text: str) -> str:
    """Extract the final fenced Python code block, or fall back to raw text."""
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


@dataclass(frozen=True)
class SandboxConfig:
    """Isolation and resource limits for PythonSandboxRunner."""

    timeout_sec: float = 5.0
    memory_limit_mb: int = 1024
    cpu_limit_sec: int = 5
    max_output_chars: int = 2000
    use_bwrap: bool = True
    python_executable: str | None = None
    bwrap_path: str | None = None
    include_venv_site_packages: bool = True

    def validate(self) -> None:
        if self.timeout_sec <= 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {self.timeout_sec}")
        if self.memory_limit_mb < 0:
            raise ValueError(f"memory_limit_mb must be >= 0, got {self.memory_limit_mb}")
        if self.cpu_limit_sec < 0:
            raise ValueError(f"cpu_limit_sec must be >= 0, got {self.cpu_limit_sec}")
        if self.max_output_chars < 64:
            raise ValueError(f"max_output_chars must be >= 64, got {self.max_output_chars}")


@dataclass(frozen=True)
class SandboxExecResult:
    """Outcome of a single sandboxed Python execution."""

    passed: bool
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "\n...[truncated]"
    keep = max(max_chars - len(suffix), 0)
    return text[:keep] + suffix


def _discover_venv_site_packages(py_exe: Path) -> Path | None:
    """Locate site-packages belonging to py_exe's virtualenv if present."""
    # Check standard venv layout: <venv>/bin/python -> <venv>/lib/pythonX.Y/site-packages
    venv_root = py_exe.parent.parent
    lib_dir = venv_root / "lib"
    if not lib_dir.is_dir():
        return None
    for candidate in sorted(lib_dir.glob("python*/site-packages")):
        if candidate.is_dir():
            return candidate.resolve()
    return None


class PythonSandboxRunner:
    """Executes untrusted Python snippets with process-group kill and optional bwrap OS isolation."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        self.config.validate()

    def _build_command(
        self, workdir: Path, wrapper_path: Path, solution_path: Path
    ) -> tuple[list[str], dict[str, str]]:
        cfg = self.config
        py_exe = Path(cfg.python_executable or sys.executable)
        real_py_exe = py_exe.resolve()
        mem_bytes = cfg.memory_limit_mb * 1024 * 1024

        base_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/work" if cfg.use_bwrap else str(workdir),
            "TMPDIR": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

        if not cfg.use_bwrap:
            cmd = [
                str(py_exe),
                "-I",
                str(wrapper_path),
                str(cfg.cpu_limit_sec),
                str(mem_bytes),
                str(solution_path),
            ]
            return cmd, base_env

        bwrap = cfg.bwrap_path or shutil.which("bwrap")
        if not bwrap or not Path(bwrap).is_file():
            raise RuntimeError(
                "PythonSandboxRunner requires bubblewrap ('bwrap') when use_bwrap=True, "
                "but 'bwrap' was not found on PATH. Install bubblewrap or explicitly pass "
                "use_bwrap=False for trusted test environments."
            )

        cmd: list[str] = [
            bwrap,
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
        ]

        bound_ro: set[str] = set()
        for sys_dir in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
            if os.path.exists(sys_dir):
                cmd.extend(["--ro-bind", sys_dir, sys_dir])
                bound_ro.add(sys_dir)

        # If the resolved Python interpreter lives outside /usr (e.g., uv or conda),
        # mount only its installation prefix read-only without exposing user home directories.
        py_prefix = real_py_exe.parent.parent
        py_prefix_str = str(py_prefix)
        if not any(
            py_prefix_str == d or py_prefix_str.startswith(d + "/") for d in bound_ro
        ):
            cmd.extend(["--ro-bind", py_prefix_str, py_prefix_str])
            bound_ro.add(py_prefix_str)

        venv_site = (
            _discover_venv_site_packages(py_exe)
            if cfg.include_venv_site_packages
            else None
        )
        if venv_site is not None:
            cmd.extend(["--ro-bind", str(venv_site), "/venv_site"])
            base_env["PYTHONPATH"] = "/venv_site"

        cmd.extend(
            [
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--bind",
                str(workdir),
                "/work",
                "--chdir",
                "/work",
                "--clearenv",
            ]
        )
        for k, v in base_env.items():
            cmd.extend(["--setenv", k, v])

        cmd.extend(
            [
                str(real_py_exe),
                "/work/_run_sandbox.py",
                str(cfg.cpu_limit_sec),
                str(mem_bytes),
                "/work/solution.py",
            ]
        )
        return cmd, {}

    def run_code(self, code: str, test_code: str = "") -> SandboxExecResult:
        """Execute candidate code plus optional test harness in an isolated temp directory."""
        cfg = self.config
        with tempfile.TemporaryDirectory(prefix="sparrl_sbx_") as tmp_str:
            workdir = Path(tmp_str)
            wrapper_path = workdir / "_run_sandbox.py"
            solution_path = workdir / "solution.py"
            wrapper_path.write_text(_SANDBOX_WRAPPER_SRC, encoding="utf-8")
            combined = code if not test_code else f"{code}\n\n{test_code}\n"
            solution_path.write_text(combined, encoding="utf-8")

            cmd, env = self._build_command(workdir, wrapper_path, solution_path)
            proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env if not cfg.use_bwrap else None,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=cfg.timeout_sec)
                rc = int(proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                rc = -int(signal.SIGKILL)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass

            # Detect bubblewrap itself failing to set up user/network namespaces so we never
            # misclassify an environment isolation failure as a normal code traceback.
            if cfg.use_bwrap and not timed_out and rc != 0 and stderr.lstrip().startswith("bwrap:"):
                raise RuntimeError(
                    f"bubblewrap isolation failed to start: {stderr.strip()}"
                )

            out_trunc = _truncate(stdout or "", cfg.max_output_chars)
            err_trunc = _truncate(stderr or "", cfg.max_output_chars)
            if timed_out and not err_trunc:
                err_trunc = f"TimeoutError: execution exceeded {cfg.timeout_sec:.2f}s"

            return SandboxExecResult(
                passed=(not timed_out and rc == 0),
                returncode=rc,
                timed_out=timed_out,
                stdout=out_trunc,
                stderr=err_trunc,
            )


class PythonSandboxAdapter(EnvAdapter):
    """Multi-turn debugging adapter running public tests and returning truncated tracebacks."""

    def __init__(
        self,
        runner: PythonSandboxRunner | None = None,
        observation_template: str = "{feedback}",
    ) -> None:
        self.runner = runner or PythonSandboxRunner()
        self.observation_template = observation_template

    async def reset(self, problem: ProblemSpec) -> dict[str, Any]:
        return {"problem": problem, "turn": 0}

    async def step(self, state: Any, action_text: str) -> StepResult:
        state["turn"] += 1
        problem: ProblemSpec = state["problem"]
        code = extract_python_code(action_text)
        public_tests = str(problem.metadata.get("public_tests", ""))
        res = await asyncio.to_thread(self.runner.run_code, code, public_tests)
        if res.passed:
            return StepResult(
                observation=self.observation_template.format(
                    feedback="Public tests passed."
                ),
                done=True,
                reward_info={"public_passed": True, "returncode": res.returncode},
            )

        parts: list[str] = []
        if res.timed_out:
            parts.append(f"Execution timed out after {self.runner.config.timeout_sec:.2f}s.")
        if res.stderr.strip():
            parts.append(res.stderr.strip())
        if res.stdout.strip():
            parts.append(f"stdout:\n{res.stdout.strip()}")
        feedback = "\n".join(parts) if parts else f"Process exited with code {res.returncode}."
        return StepResult(
            observation=self.observation_template.format(feedback=feedback),
            done=False,
            reward_info={
                "public_passed": False,
                "timed_out": res.timed_out,
                "returncode": res.returncode,
            },
        )

    async def close(self, state: Any) -> None:
        return None


class PythonSandboxGrader(PerRolloutGrader):
    """Deterministic terminal grader executing hidden tests (falling back to public tests)."""

    def __init__(self, runner: PythonSandboxRunner | None = None) -> None:
        self.runner = runner or PythonSandboxRunner()

    def grade(
        self,
        problem: ProblemSpec,
        response_text: str,
        response_token_ids: list[int],
    ) -> float:
        code = extract_python_code(response_text)
        tests = str(
            problem.metadata.get(
                "hidden_tests", problem.metadata.get("public_tests", "")
            )
        )
        res = self.runner.run_code(code, tests)
        return 1.0 if res.passed else 0.0


def make_python_sandbox_env(
    name: str = "python_sandbox",
    config: SandboxConfig | None = None,
    observation_template: str = "{feedback}",
) -> EnvPlugin:
    runner = PythonSandboxRunner(config=config)
    return EnvPlugin(
        name=name,
        env_adapter=PythonSandboxAdapter(
            runner=runner, observation_template=observation_template
        ),
        per_rollout_grader=PythonSandboxGrader(runner=runner),
    )


ENV_REGISTRY.register("python_sandbox", make_python_sandbox_env())
