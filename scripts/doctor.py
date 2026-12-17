"""Judge Agent doctor — configuration, operational health, and downstream deps.

One-stop diagnostic. Three report sections:

  1. Configuration — env vars, profile/provider/disclosure YAMLs, calibration
     artifact presence, signing backend consistency.
  2. Operational — Python + core/optional deps, signer sign/verify round-trip,
     audit log hash-chain verification, response cache readability, MCP thin
     wiring dry-run, canary fixture count, Prometheus port bindable.
  3. Downstream — credentials/URLs for Bedrock Mantle + Runtime, Gemini,
     OpenAI-compat families, KMS (when backend=aws_kms), OTLP endpoint, S3
     (when any backend=s3). `--probe-network` escalates from presence checks
     to live TCP/AWS reachability probes.

Output: human-readable text (default) or `--json` for automation.

Exit codes:
    0  all checks PASS (or PASS/SKIP)
    1  at least one FAIL
    2  at least one WARN but no FAIL

Usage:
    python -m scripts.doctor
    python -m scripts.doctor --category config
    python -m scripts.doctor --probe-network --json
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

# Silence structlog + stdlib logging *before* any judge module import —
# structlog's default PrintLogger writes to sys.stdout, which would otherwise
# interleave judge's info/debug lines with the doctor's report. The doctor's
# own output is the report; library log output would only be noise.
def _prepare_quiet_logging() -> None:
    import logging

    logging.basicConfig(level=logging.CRITICAL + 1)
    logging.disable(logging.CRITICAL)
    try:
        import structlog

        _devnull = open(os.devnull, "w")
        structlog.configure(
            processors=[],
            logger_factory=structlog.PrintLoggerFactory(file=_devnull),
            wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL),
            cache_logger_on_first_use=False,
        )
    except Exception:  # noqa: BLE001
        pass


_prepare_quiet_logging()

# ---------------------------------------------------------------------------
# Check record
# ---------------------------------------------------------------------------
PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"

CATEGORIES = ("config", "ops", "deps")


@dataclasses.dataclass
class Check:
    name: str
    category: str
    status: str
    detail: str = ""
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _check(
    name: str,
    category: str,
    fn: Callable[[], tuple[str, str, str]],
) -> Check:
    """Run `fn` and wrap unexpected exceptions as FAIL."""
    try:
        status, detail, remediation = fn()
    except Exception as exc:  # noqa: BLE001 — doctor must never crash
        return Check(
            name=name,
            category=category,
            status=FAIL,
            detail=f"unexpected error: {type(exc).__name__}: {exc}",
            remediation="review traceback; doctor should never raise — file a bug",
        )
    return Check(name=name, category=category, status=status, detail=detail, remediation=remediation)


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------
def _env(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None


def _repo_root() -> Path:
    # scripts/doctor.py → repo root is parent of parent.
    return Path(__file__).resolve().parent.parent


def _load_yaml(path: Path) -> Any:
    import yaml  # local import: keep startup cheap for --help

    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# CONFIGURATION checks
# ---------------------------------------------------------------------------
def _c_python_version() -> tuple[str, str, str]:
    v = sys.version_info
    s = f"Python {v.major}.{v.minor}.{v.micro}"
    if v < (3, 11):
        return FAIL, s, "project requires Python >=3.11"
    return PASS, s, ""


def _c_package_version() -> tuple[str, str, str]:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            v = version("judge-agent")
            return PASS, f"judge-agent {v}", ""
        except PackageNotFoundError:
            return WARN, "not installed (running from source tree)", "pip install -e ."
    except Exception as e:  # noqa: BLE001
        return WARN, f"version lookup failed: {e}", ""


def _c_env_core() -> tuple[str, str, str]:
    required = ("JUDGE_PROFILE", "JUDGE_CODE_VERSION")
    missing = [k for k in required if not _env(k)]
    if missing:
        return WARN, f"unset: {', '.join(missing)}", "cp env.sample .env && edit"
    profile = _env("JUDGE_PROFILE") or "<unset>"
    cal = _env("JUDGE_CALIBRATION_ID") or "<unset — will abstain>"
    return PASS, f"JUDGE_PROFILE={profile} JUDGE_CALIBRATION_ID={cal}", ""


def _c_default_yaml() -> tuple[str, str, str]:
    root = _repo_root() / "config" / "default.yaml"
    if not root.exists():
        return FAIL, f"missing: {root}", "restore from git"
    data = _load_yaml(root) or {}
    enabled = data.get("enabled_profiles") or []
    return PASS, f"enabled_profiles={enabled}", ""


def _c_profile_yamls() -> tuple[str, str, str]:
    profiles_dir = _repo_root() / "config" / "profiles"
    if not profiles_dir.is_dir():
        return FAIL, f"missing: {profiles_dir}", "restore from git"
    ymls = sorted(profiles_dir.glob("*.yaml"))
    bad: list[str] = []
    for p in ymls:
        try:
            _load_yaml(p)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.name}: {e}")
    if bad:
        return FAIL, f"{len(bad)} unparseable: {'; '.join(bad[:3])}", "fix YAML syntax"
    return PASS, f"{len(ymls)} profile(s) loadable: {[p.stem for p in ymls]}", ""


def _c_providers_yaml() -> tuple[str, str, str]:
    path = _repo_root() / "config" / "providers.yaml"
    if not path.exists():
        return FAIL, f"missing: {path}", "restore from git"
    data = _load_yaml(path) or {}
    registry = data.get("registry") or []
    families = sorted({r.get("family", "?") for r in registry})
    return PASS, f"{len(registry)} provider(s), families={families}", ""


def _c_disclosure_yaml() -> tuple[str, str, str]:
    path = _repo_root() / "config" / "disclosure.yaml"
    if not path.exists():
        return FAIL, f"missing: {path}", "restore from git"
    data = _load_yaml(path) or {}
    tiers = list((data.get("tiers") or {}).keys())
    return PASS, f"tiers={tiers}", ""


def _c_alerts_in_sync() -> tuple[str, str, str]:
    # Re-run gen_alerts in --check mode; if it would rewrite anything, WARN.
    try:
        from judge.observability.slo import SLOEngine

        profiles = _repo_root() / "config" / "profiles"
        out = _repo_root() / "config" / "alerts"
        engine = SLOEngine.from_profile_dir(profiles)
        rule_files = engine.rule_files()
        drifts: list[str] = []
        for name, doc in rule_files.items():
            disk_path = out / f"{name}.yaml"
            if not disk_path.exists():
                drifts.append(f"missing {disk_path.name}")
                continue
            on_disk = _load_yaml(disk_path)
            if on_disk != doc:
                drifts.append(f"drift {disk_path.name}")
        if drifts:
            return WARN, f"{len(drifts)} drift(s): {drifts[:3]}", "python -m scripts.gen_alerts"
        return PASS, f"{len(rule_files)} rule files in sync", ""
    except Exception as e:  # noqa: BLE001
        return WARN, f"could not verify: {e}", ""


def _c_calibration_bundle() -> tuple[str, str, str]:
    # Same root as the runtime loader (judge.wiring_anthropic):
    # $JUDGE_CALIBRATION_ROOT/<id>/artifact.json, default ./calibration.
    from judge.calibration.loader import CalibrationBundleError, load_bundle

    root = Path(_env("JUDGE_CALIBRATION_ROOT") or "./calibration")
    active = _env("JUDGE_CALIBRATION_ID")
    raw = root / "raw"
    raw_count = sum(1 for _ in raw.glob("*.jsonl")) if raw.is_dir() else 0
    if not active:
        return WARN, (
            f"no JUDGE_CALIBRATION_ID set; raw inputs: {raw_count} jsonl file(s). "
            "Server emits abstention.reason=calibration_missing."
        ), f"python -m scripts.calibrate --raw {raw} --out {root}"
    try:
        bundle = load_bundle(active, root=root)
    except CalibrationBundleError as e:
        return FAIL, f"bundle {active} invalid: {e}", "re-run scripts.calibrate"
    if bundle is None:
        return FAIL, f"JUDGE_CALIBRATION_ID={active} but {root / active / 'artifact.json'} missing", (
            "run scripts.calibrate and scripts.rollout_calibration"
        )
    if not bundle.signed:
        return WARN, f"bundle {active} loaded from {root} but unsigned (dev only)", (
            "use a signed artifact from scripts.calibrate for production"
        )
    return PASS, f"bundle {active} ok (signed) under {root}", ""


def _c_signing_config() -> tuple[str, str, str]:
    backend = (_env("JUDGE_SIGNING_BACKEND") or "file").lower()
    if backend == "file":
        key_path = _env("JUDGE_SIGNING_KEY_PATH") or "./.keys/signing_p256.pem"
        p = Path(key_path)
        if not p.exists():
            return WARN, f"backend=file; key {key_path} does not exist (will auto-bootstrap on first use)", (
                "mint explicitly: python -c \"from cryptography.hazmat.primitives.asymmetric import ec; "
                "from cryptography.hazmat.primitives.serialization import Encoding,PrivateFormat,NoEncryption; "
                "k=ec.generate_private_key(ec.SECP256R1()); "
                "open('%s','wb').write(k.private_bytes(Encoding.PEM,PrivateFormat.PKCS8,NoEncryption()))\"" % key_path
            )
        return PASS, f"backend=file; key={key_path}", ""
    if backend == "aws_kms":
        key_id = _env("AWS_KMS_KEY_ID")
        if not key_id:
            return FAIL, "backend=aws_kms but AWS_KMS_KEY_ID is unset", (
                "export AWS_KMS_KEY_ID=alias/judge-signing"
            )
        return PASS, f"backend=aws_kms; key_id={key_id}", ""
    return FAIL, f"unknown JUDGE_SIGNING_BACKEND={backend!r}", "use 'file' or 'aws_kms'"


# ---------------------------------------------------------------------------
# OPERATIONAL checks
# ---------------------------------------------------------------------------
_CORE_DEPS = (
    "mcp",
    "uvicorn",
    "pydantic",
    "yaml",
    "numpy",
    "scipy",
    "sklearn",
    "sympy",
    "z3",
    "jinja2",
    "httpx",
    "structlog",
    "prometheus_client",
    "opentelemetry",
    "cryptography",
    "ulid",
    "orjson",
    "boto3",
    "tenacity",
)
_OPTIONAL_DEPS = ("openai", "google.genai", "hypothesis")


def _try_import(names: tuple[str, ...]) -> tuple[list[str], list[str]]:
    ok, miss = [], []
    for n in names:
        try:
            importlib.import_module(n)
            ok.append(n)
        except Exception:  # noqa: BLE001
            miss.append(n)
    return ok, miss


def _o_core_deps() -> tuple[str, str, str]:
    ok, miss = _try_import(_CORE_DEPS)
    if not miss:
        return PASS, f"all {len(_CORE_DEPS)} core packages importable", ""
    # Hard-required at import time: without these the package will not start.
    hard = {"pydantic", "yaml", "numpy", "scipy", "cryptography", "mcp", "uvicorn"}
    blocking = [m for m in miss if m in hard]
    status = FAIL if blocking else WARN
    return status, f"{len(ok)}/{len(_CORE_DEPS)} ok; missing: {miss}", "pip install -e .[dev]"


def _o_optional_deps() -> tuple[str, str, str]:
    ok, miss = _try_import(_OPTIONAL_DEPS)
    if miss:
        return SKIP, f"absent (optional): {miss}", (
            "only needed for provider families openai/gemini; install via "
            "pip install -e .[providers-openai,providers-gemini]"
        )
    return PASS, f"all {len(_OPTIONAL_DEPS)} optional packages importable", ""


def _o_signer_roundtrip() -> tuple[str, str, str]:
    backend = (_env("JUDGE_SIGNING_BACKEND") or "file").lower()
    if backend != "file":
        return SKIP, f"backend={backend}; round-trip skipped to avoid live KMS call", (
            "re-run with JUDGE_SIGNING_BACKEND=file to smoke-test locally"
        )
    from judge.security.kms import FileKMSBackend
    from judge.security.signing import VerdictSigner

    with tempfile.TemporaryDirectory(prefix="judge-doctor-") as tmp:
        backend_obj = FileKMSBackend(tmp)
        signer = VerdictSigner(kms_backend=backend_obj)
        payload = b"judge-doctor-canonical-bytes"
        sig = signer.sign(payload)
        ok = signer.verify(payload, sig)
        if not ok:
            return FAIL, "sign→verify mismatch on synthetic payload", "investigate cryptography stack"
        return PASS, f"ECDSA-P256 sign+verify ok (key_id={sig.key_id})", ""


def _o_audit_log() -> tuple[str, str, str]:
    backend = (_env("AUDIT_LOG_BACKEND") or "jsonl").lower()
    if backend != "jsonl":
        return SKIP, f"backend={backend}; chain verify via offline JSONL not applicable", ""
    path = Path(_env("AUDIT_LOG_PATH") or "./.state/audit.jsonl")
    if not path.exists():
        return SKIP, f"{path} does not exist yet (no verdicts emitted)", ""
    from judge.observability.audit_log import AuditLog, JSONLAuditLog

    log = AuditLog(JSONLAuditLog(path))
    ok, count, err = log.verify_chain()
    if not ok:
        return FAIL, f"chain broken after {count} record(s): {err}", (
            "investigate audit tampering or restore from signed backup"
        )
    return PASS, f"{count} record(s), chain intact", ""


def _o_response_cache() -> tuple[str, str, str]:
    backend = (_env("RESPONSE_CACHE_BACKEND") or "jsonl").lower()
    path = Path(_env("RESPONSE_CACHE_PATH") or "./.state/response_cache.jsonl")
    if backend != "jsonl":
        return SKIP, f"backend={backend}", ""
    if not path.exists():
        return SKIP, f"{path} absent (no provider calls cached yet)", ""
    try:
        lines = sum(1 for _ in path.open("rb"))
        return PASS, f"{lines} cached response(s) at {path}", ""
    except Exception as e:  # noqa: BLE001
        return FAIL, f"unreadable: {e}", ""


def _o_mcp_wiring_dryrun() -> tuple[str, str, str]:
    """Import the thin wiring and confirm it produces a signed abstention verdict."""
    wire = _env("JUDGE_MCP_WIRE_PY") or "judge.wiring:make_judge_runner"
    module_path, _, factory_name = wire.partition(":")
    if not module_path or not factory_name:
        return FAIL, f"invalid wire spec {wire!r}", "module:factory"
    try:
        factory = getattr(importlib.import_module(module_path), factory_name)
    except Exception as e:  # noqa: BLE001
        return FAIL, f"cannot load wiring {wire!r}: {e}", "check PYTHONPATH / spelling"
    runner = factory()
    if not callable(runner):
        return FAIL, f"{wire} did not return a callable", ""
    t0 = time.monotonic()
    verdict = runner({"artifact": "doctor smoke.", "profile": "quick_screen"})
    dt = (time.monotonic() - t0) * 1000
    vh = (verdict.get("provenance") or {}).get("verdict_hash")
    abstain = (verdict.get("abstention") or {}).get("reason")
    if not vh:
        return FAIL, "runner returned verdict without provenance.verdict_hash", ""
    detail = f"wire={wire} dt={dt:.0f}ms verdict_hash={vh[:16]}… abstention={abstain}"
    if abstain == "calibration_missing":
        return PASS, detail + " (thin wiring, expected pre-calibration)", ""
    return PASS, detail, ""


def _o_canary_fixtures() -> tuple[str, str, str]:
    d = _repo_root() / "tests" / "canary" / "fixtures"
    if not d.is_dir():
        return WARN, f"missing: {d}", ""
    fixtures = sorted(d.glob("*.json"))
    return PASS, f"{len(fixtures)} fixture(s): {[p.stem for p in fixtures]}", ""


def _o_prometheus_port() -> tuple[str, str, str]:
    port = int(_env("PROMETHEUS_PORT") or 9464)
    # Probe whether we CAN bind (port free) or someone is already listening.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        sock.close()
        return PASS, f"port {port} bindable (no listener present)", ""
    except OSError:
        # Port in use — likely a running judge instance. Check it answers HTTP.
        sock.close()
        s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s2.settimeout(0.3)
        try:
            s2.connect(("127.0.0.1", port))
            s2.close()
            return PASS, f"port {port} already serving (listener responded)", ""
        except OSError as e:
            return WARN, f"port {port} neither bindable nor connectable: {e}", ""


# ---------------------------------------------------------------------------
# DOWNSTREAM dependency checks
# ---------------------------------------------------------------------------
_PLACEHOLDERS = (
    "",
    "your-token-here",
    "your-google-api-key-here",
    "ABSKyour-token-here",
    "sk-...",
)


def _is_placeholder(val: str | None) -> bool:
    return val is None or val.strip() in _PLACEHOLDERS or val.endswith("...")


def _tcp_probe(host: str, port: int, timeout_s: float = 2.0) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, f"connected to {host}:{port}"
    except OSError as e:
        return False, f"{host}:{port}: {e}"


def _d_bedrock_mantle(probe: bool) -> tuple[str, str, str]:
    url = _env("BEDROCK_MANTLE_URL")
    tok = _env("AWS_BEARER_TOKEN_BEDROCK")
    if _is_placeholder(url) or _is_placeholder(tok):
        return WARN, "BEDROCK_MANTLE_URL or AWS_BEARER_TOKEN_BEDROCK unset/placeholder", (
            "needed for primary jury (qwen/mistral/zhipu/deepseek/moonshot); see env.sample"
        )
    if not probe:
        return PASS, f"url={url} token=<set>", "add --probe-network to TCP-probe the endpoint"
    try:
        from urllib.parse import urlparse

        u = urlparse(url)
        port = u.port or (443 if u.scheme == "https" else 80)
        ok, detail = _tcp_probe(u.hostname or "", port)
        return (PASS if ok else FAIL), detail, ("check network egress / DNS" if not ok else "")
    except Exception as e:  # noqa: BLE001
        return FAIL, f"probe failed: {e}", ""


def _d_bedrock_runtime(probe: bool) -> tuple[str, str, str]:
    region = _env("AWS_REGION")
    _, miss = _try_import(("boto3",))
    if miss:
        return FAIL, "boto3 not importable", "pip install -e . (boto3 is a core dep)"
    if not region:
        return WARN, "AWS_REGION unset; boto3 will use default credential chain region", "export AWS_REGION=us-east-1"
    if not probe:
        return PASS, f"boto3 ok region={region}", "add --probe-network to call sts.get_caller_identity"
    try:
        import boto3  # type: ignore

        sts = boto3.client("sts", region_name=region)
        ident = sts.get_caller_identity()
        return PASS, f"caller={ident.get('Arn')}", ""
    except Exception as e:  # noqa: BLE001
        return FAIL, f"sts.get_caller_identity failed: {e}", "configure AWS credentials"


def _d_gemini(_probe: bool) -> tuple[str, str, str]:
    key = _env("GOOGLE_API_KEY")
    if _is_placeholder(key):
        return SKIP, "GOOGLE_API_KEY unset (gemini not configured)", ""
    ok, miss = _try_import(("google.genai",))
    if miss:
        return WARN, "GOOGLE_API_KEY set but google-genai not installed", (
            "pip install -e .[providers-gemini]"
        )
    return PASS, "GOOGLE_API_KEY set, google.genai importable", ""


def _d_openai_compat(_probe: bool) -> tuple[str, str, str]:
    # Any env var starting with OPENAI_COMPAT_ and ending with _API_KEY implies a family.
    families: dict[str, dict[str, str]] = {}
    for k, v in os.environ.items():
        if not k.startswith("OPENAI_COMPAT_"):
            continue
        stem = k[len("OPENAI_COMPAT_") :]
        for suffix in ("_BASE_URL", "_API_KEY", "_MODELS"):
            if stem.endswith(suffix):
                family = stem[: -len(suffix)].lower()
                families.setdefault(family, {})[suffix.lstrip("_").lower()] = v
                break
    if not families:
        return SKIP, "no OPENAI_COMPAT_* env vars set", (
            "optional — set OPENAI_COMPAT_<FAMILY>_{BASE_URL,API_KEY,MODELS}"
        )
    bad: list[str] = []
    ok_count = 0
    for fam, slots in families.items():
        if not slots.get("base_url") or not slots.get("api_key"):
            bad.append(fam)
        else:
            ok_count += 1
    if bad:
        return WARN, f"{ok_count} complete, {len(bad)} incomplete: {bad}", (
            "each family needs BASE_URL + API_KEY (MODELS optional)"
        )
    ok_import, miss = _try_import(("openai",))
    if miss:
        return WARN, f"{len(families)} family/ies configured but openai SDK missing", (
            "pip install -e .[providers-openai]"
        )
    return PASS, f"{len(families)} family/ies: {sorted(families)}", ""


def _d_kms(probe: bool) -> tuple[str, str, str]:
    backend = (_env("JUDGE_SIGNING_BACKEND") or "file").lower()
    if backend != "aws_kms":
        return SKIP, f"signing backend={backend}", ""
    key_id = _env("AWS_KMS_KEY_ID")
    if not key_id:
        return FAIL, "backend=aws_kms but AWS_KMS_KEY_ID unset", "export AWS_KMS_KEY_ID=..."
    if not probe:
        return PASS, f"key_id={key_id}", "add --probe-network to call kms.describe_key"
    try:
        import boto3  # type: ignore

        kms = boto3.client("kms", region_name=_env("AWS_REGION"))
        meta = kms.describe_key(KeyId=key_id)
        return PASS, f"arn={meta['KeyMetadata']['Arn']} state={meta['KeyMetadata']['KeyState']}", ""
    except Exception as e:  # noqa: BLE001
        return FAIL, f"kms.describe_key failed: {e}", "check IAM + key policy"


def _d_otlp(probe: bool) -> tuple[str, str, str]:
    endpoint = _env("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return SKIP, "OTEL_EXPORTER_OTLP_ENDPOINT unset", ""
    if not probe:
        return PASS, f"endpoint={endpoint}", "add --probe-network to TCP-probe"
    try:
        from urllib.parse import urlparse

        u = urlparse(endpoint if "://" in endpoint else f"http://{endpoint}")
        port = u.port or (4317 if u.scheme in ("http", "otlp", "grpc") else 443)
        ok, detail = _tcp_probe(u.hostname or "127.0.0.1", port)
        return (PASS if ok else WARN), detail, ""
    except Exception as e:  # noqa: BLE001
        return WARN, f"probe failed: {e}", ""


def _d_s3(probe: bool) -> tuple[str, str, str]:
    # Only worth checking when a backend is configured to s3.
    backends = {
        "AUDIT_LOG_BACKEND": _env("AUDIT_LOG_BACKEND") or "jsonl",
        "RESPONSE_CACHE_BACKEND": _env("RESPONSE_CACHE_BACKEND") or "jsonl",
    }
    using_s3 = [k for k, v in backends.items() if v.lower() == "s3"]
    if not using_s3:
        return SKIP, f"no s3 backends configured ({backends})", ""
    if not probe:
        return PASS, f"s3 backends: {using_s3} (not probed)", "add --probe-network to list buckets"
    try:
        import boto3  # type: ignore

        s3 = boto3.client("s3", region_name=_env("AWS_REGION"))
        s3.list_buckets()
        return PASS, f"s3 reachable; backends={using_s3}", ""
    except Exception as e:  # noqa: BLE001
        return FAIL, f"s3 unreachable: {e}", "configure AWS credentials / network egress"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_all(categories: tuple[str, ...], *, probe_network: bool) -> list[Check]:
    results: list[Check] = []

    if "config" in categories:
        results.extend([
            _check("python.version", "config", _c_python_version),
            _check("package.version", "config", _c_package_version),
            _check("env.core", "config", _c_env_core),
            _check("config.default_yaml", "config", _c_default_yaml),
            _check("config.profiles", "config", _c_profile_yamls),
            _check("config.providers", "config", _c_providers_yaml),
            _check("config.disclosure", "config", _c_disclosure_yaml),
            _check("config.alerts_in_sync", "config", _c_alerts_in_sync),
            _check("calibration.bundle", "config", _c_calibration_bundle),
            _check("signing.config", "config", _c_signing_config),
        ])

    if "ops" in categories:
        results.extend([
            _check("deps.core", "ops", _o_core_deps),
            _check("deps.optional", "ops", _o_optional_deps),
            _check("signing.roundtrip", "ops", _o_signer_roundtrip),
            _check("audit_log.chain", "ops", _o_audit_log),
            _check("response_cache.read", "ops", _o_response_cache),
            _check("mcp.wiring_dryrun", "ops", _o_mcp_wiring_dryrun),
            _check("canary.fixtures", "ops", _o_canary_fixtures),
            _check("observability.prometheus_port", "ops", _o_prometheus_port),
        ])

    if "deps" in categories:
        results.extend([
            _check("downstream.bedrock_mantle", "deps", lambda: _d_bedrock_mantle(probe_network)),
            _check("downstream.bedrock_runtime", "deps", lambda: _d_bedrock_runtime(probe_network)),
            _check("downstream.gemini", "deps", lambda: _d_gemini(probe_network)),
            _check("downstream.openai_compat", "deps", lambda: _d_openai_compat(probe_network)),
            _check("downstream.kms", "deps", lambda: _d_kms(probe_network)),
            _check("downstream.otlp", "deps", lambda: _d_otlp(probe_network)),
            _check("downstream.s3", "deps", lambda: _d_s3(probe_network)),
        ])
    return results


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
_COLORS = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m", SKIP: "\033[90m"}
_RESET = "\033[0m"


def render_text(results: list[Check], *, color: bool) -> str:
    lines: list[str] = []
    by_cat: dict[str, list[Check]] = {c: [] for c in CATEGORIES}
    for r in results:
        by_cat.setdefault(r.category, []).append(r)

    name_w = max((len(r.name) for r in results), default=20)
    for cat in CATEGORIES:
        items = by_cat.get(cat) or []
        if not items:
            continue
        heading = {"config": "Configuration", "ops": "Operational", "deps": "Downstream"}[cat]
        lines.append(f"\n[{heading}]")
        for r in items:
            tag = r.status
            if color:
                tag = f"{_COLORS.get(r.status, '')}{r.status:<4}{_RESET}"
            else:
                tag = f"{r.status:<4}"
            lines.append(f"  {tag}  {r.name:<{name_w}}  {r.detail}")
            if r.remediation and r.status in (WARN, FAIL):
                lines.append(f"        {' ' * name_w}  → {r.remediation}")

    counts = {s: sum(1 for r in results if r.status == s) for s in (PASS, WARN, FAIL, SKIP)}
    lines.append("")
    lines.append(
        f"Summary: {counts[PASS]} pass, {counts[WARN]} warn, "
        f"{counts[FAIL]} fail, {counts[SKIP]} skip"
    )
    return "\n".join(lines)


def exit_code(results: list[Check]) -> int:
    if any(r.status == FAIL for r in results):
        return 1
    if any(r.status == WARN for r in results):
        return 2
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="judge-doctor",
        description="Judge Agent configuration / operational / downstream health check.",
    )
    parser.add_argument(
        "--category",
        choices=("all", *CATEGORIES),
        default="all",
        help="Limit to a single category (default: all).",
    )
    parser.add_argument(
        "--probe-network",
        action="store_true",
        help="Escalate presence checks to live TCP / AWS probes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON to stdout instead of colored text.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color in text output.",
    )
    args = parser.parse_args(argv)

    cats: tuple[str, ...] = CATEGORIES if args.category == "all" else (args.category,)
    results = run_all(cats, probe_network=args.probe_network)

    if args.json:
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "probe_network": args.probe_network,
            "summary": {
                s: sum(1 for r in results if r.status == s) for s in (PASS, WARN, FAIL, SKIP)
            },
            "checks": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2))
    else:
        use_color = sys.stdout.isatty() and not args.no_color
        print(f"=== Judge Agent Doctor — {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())} ===")
        print(f"probe_network={args.probe_network} category={args.category}")
        print(render_text(results, color=use_color))

    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
