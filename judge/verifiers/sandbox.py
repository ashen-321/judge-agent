"""Sandboxed code-execution verifier.

Production stack (target, per design §4.7):
    * Isolation: gVisor (user-space kernel) OR Firecracker microVMs.
    * Syscall policy: seccomp-bpf deny-list covering `ptrace`, `mount`,
      `unshare`, and every network syscall (socket, connect, accept, bind,
      listen, sendto/recvfrom/sendmsg/recvmsg, setsockopt, getsockopt).
    * Resource isolation: cgroups v2 — memory.max, cpu.max, pids.max, io.max
      with OOM-kill on breach.
    * Network namespace: none. Filesystem: ephemeral tmpfs, read-only root
      for runtime, writable /work for user output.
    * Images pinned by SHA-256 digest (never by tag).
    * Managed alternatives (E2B, Modal, Daytona, Cloudflare Sandbox) acceptable
      for Stages 1–3; evaluate self-hosted Firecracker at Stage 5+ when volume
      economics demand it.

This module exposes a `SandboxRunner` abstract interface plus a best-effort
`LocalSubprocessSandbox` fallback for local dev and CI. The local sandbox:
    * shells out via `subprocess.run` with `timeout=` and `preexec_fn=os.setsid`
      so the process tree can be killed cleanly on timeout;
    * executes inside a unique `tempfile.mkdtemp(prefix="judge-sbx-")`
      directory that is removed after every run;
    * REFUSES to run at all when `JUDGE_ALLOW_NETWORK` is unset and the
      caller passes `allow_network=True`, and will always skip code that
      appears to attempt a network syscall (heuristic pattern scan) unless
      `JUDGE_ALLOW_NETWORK=1`.
    * clears inherited environment variables down to an allowlist
      (PATH, LANG, LC_ALL, HOME, PWD) to reduce leakage;

The local path is a FALLBACK: it does NOT provide true kernel-level isolation.
Production deployments MUST swap in `GVisorSandbox` / `FirecrackerSandbox` —
those are stubbed here with `NotImplementedError` and a pointer to §4.7.
"""
from __future__ import annotations

import abc
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from schemas.evidence import VerifierResult, VerifierStatus

from judge.verifiers.base import (
    Context,
    Blackboard,
    Verifier,
    VerifierConfig,
    degraded_result,
)

if TYPE_CHECKING:
    from schemas.claim import Claim

log = logging.getLogger(__name__)


NETWORK_SYSCALL_PATTERN = re.compile(
    r"\b(socket|urlopen|requests\.|httpx\.|urllib|http\.client|"
    r"socketserver|ftplib|smtplib|nntplib|poplib|imaplib|telnetlib|"
    r"curl|wget|aiohttp|boto3|grpc|asyncio\.open_connection)\b"
)


class SandboxRefused(RuntimeError):
    """Raised when the sandbox refuses to execute a payload."""


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    exit_code: int | None
    elapsed_ms: int
    timeout: bool = False
    refused_reason: str | None = None


class SandboxRunner(abc.ABC):
    """Abstract sandboxed-execution interface."""

    @abc.abstractmethod
    def run_python(
        self,
        code: str,
        *,
        timeout_s: float,
        memory_mb: int,
        allow_network: bool = False,
    ) -> SandboxResult:
        ...


class GVisorSandbox(SandboxRunner):  # pragma: no cover — production stub
    """gVisor-backed sandbox runner. See design §4.7 for the full stack spec."""

    def run_python(
        self,
        code: str,
        *,
        timeout_s: float,
        memory_mb: int,
        allow_network: bool = False,
    ) -> SandboxResult:
        raise NotImplementedError(
            "GVisorSandbox is a stub. Wire to `runsc` with seccomp-bpf + cgroups v2 per §4.7."
        )


class FirecrackerSandbox(SandboxRunner):  # pragma: no cover — production stub
    """Firecracker-microVM sandbox runner. See design §4.7."""

    def run_python(
        self,
        code: str,
        *,
        timeout_s: float,
        memory_mb: int,
        allow_network: bool = False,
    ) -> SandboxResult:
        raise NotImplementedError(
            "FirecrackerSandbox is a stub. Wire to `firecracker-spawn` with kernel+rootfs pinned digests per §4.7."
        )


class LocalSubprocessSandbox(SandboxRunner):
    """Best-effort local-dev sandbox. NOT suitable for production isolation.

    Uses subprocess.run with a hard timeout and `os.setsid` so a group-kill can
    terminate runaway children. Filesystem isolation is via a tempdir that is
    deleted after the run. Environment is narrowed to a small allowlist.
    """

    _ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "HOME", "PWD")

    def run_python(
        self,
        code: str,
        *,
        timeout_s: float,
        memory_mb: int,
        allow_network: bool = False,
    ) -> SandboxResult:
        self._refuse_if_network_forbidden(code, allow_network=allow_network)

        workdir = tempfile.mkdtemp(prefix="judge-sbx-")
        script_path = os.path.join(workdir, "entry.py")
        try:
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            env = {k: os.environ[k] for k in self._ENV_ALLOWLIST if k in os.environ}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONHASHSEED"] = "0"

            preexec = os.setsid if hasattr(os, "setsid") else None

            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    cwd=workdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                    preexec_fn=preexec,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                return SandboxResult(
                    ok=proc.returncode == 0,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    exit_code=proc.returncode,
                    elapsed_ms=elapsed_ms,
                )
            except subprocess.TimeoutExpired as e:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                return SandboxResult(
                    ok=False,
                    stdout=e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""),
                    stderr=e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""),
                    exit_code=None,
                    elapsed_ms=elapsed_ms,
                    timeout=True,
                )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _refuse_if_network_forbidden(self, code: str, *, allow_network: bool) -> None:
        if os.environ.get("JUDGE_ALLOW_NETWORK") == "1":
            return  # operator has explicitly opted in
        if allow_network:
            raise SandboxRefused(
                "sandbox_network_blocked: JUDGE_ALLOW_NETWORK is not set; caller asked for allow_network=True."
            )
        if NETWORK_SYSCALL_PATTERN.search(code):
            raise SandboxRefused(
                "sandbox_network_blocked: code contains a network-call pattern and JUDGE_ALLOW_NETWORK is unset."
            )


class SandboxVerifier(Verifier):
    """Verifier that runs CODE / MATHEMATICAL claims as Python snippets.

    The claim text is expected to be a Python snippet whose final expression,
    after evaluation, prints either the literal token `SUPPORTED` or `REFUTED`
    on the last line of stdout. Any other output is treated as unverifiable.

    Concrete verifiers that need richer semantics (property-test harness,
    golden-output diffs, doctest harness) should subclass this and override
    `_interpret(sandbox_result)`.
    """

    def __init__(
        self,
        runner: SandboxRunner | None = None,
        config: VerifierConfig | None = None,
    ) -> None:
        super().__init__(
            config
            or VerifierConfig(
                verifier_id="sandbox",
                verifier_version="local-subprocess-v1",
                reliability_prior_seed=0.90,
                timeout_s=15.0,
            )
        )
        self._runner = runner or LocalSubprocessSandbox()

    def _run_impl(
        self,
        claim: "Claim",
        blackboard: Blackboard,
        ctx: Context,
    ) -> VerifierResult:
        t0 = time.monotonic()
        try:
            sandbox_result = self._runner.run_python(
                claim.text,
                timeout_s=self.config.timeout_s,
                memory_mb=256,
                allow_network=False,
            )
        except SandboxRefused as e:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim.claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error=str(e),
            )

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return self._interpret(claim.claim_id, sandbox_result, elapsed_ms)

    def _interpret(self, claim_id: str, r: SandboxResult, elapsed_ms: int) -> VerifierResult:
        if r.timeout:
            return degraded_result(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim_id,
                reliability_prior=self.config.reliability_prior_seed,
                elapsed_ms=elapsed_ms,
                error="sandbox_timeout",
            )
        if r.exit_code is not None and r.exit_code != 0:
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim_id,
                status=VerifierStatus.REFUTED,
                log_likelihood_ratio=-math.log(20.0),
                evidence_refs=[],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
                error=f"exit:{r.exit_code}",
            )
        last_line = (r.stdout or "").strip().splitlines()[-1:] or [""]
        token = last_line[0].strip().upper()
        if token == "SUPPORTED":
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim_id,
                status=VerifierStatus.SUPPORTED,
                log_likelihood_ratio=math.log(20.0),
                evidence_refs=[],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
            )
        if token == "REFUTED":
            return VerifierResult(
                verifier_id=self.verifier_id,
                verifier_version=self.verifier_version,
                claim_id=claim_id,
                status=VerifierStatus.REFUTED,
                log_likelihood_ratio=-math.log(20.0),
                evidence_refs=[],
                elapsed_ms=elapsed_ms,
                reliability_prior=self.config.reliability_prior_seed,
                degraded=False,
            )
        return degraded_result(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            claim_id=claim_id,
            reliability_prior=self.config.reliability_prior_seed,
            elapsed_ms=elapsed_ms,
            error="sandbox_unrecognized_output",
        )
