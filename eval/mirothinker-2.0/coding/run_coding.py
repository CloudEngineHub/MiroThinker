#!/usr/bin/env python3
"""Run and grade Coding benchmarks (Terminal-Bench 2.1, SWE-bench Pro v2.0.0, SWE-bench Verified)."""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coding.egress_proxy import controller as egress_ctl, leakrules as egress_leakrules  # noqa: E402
from coding.graders.swe_pro_v2 import DockerBox, SYSCTLS, aggregate_swe_pro_v2, grade_swe_pro_v2_task  # noqa: E402
from coding.graders.swe_verified_grade import PACKAGES, scrub_script  # noqa: E402
from coding.graders.terminal_bench import (  # noqa: E402
    aggregate_terminal_bench,
    grade_terminal_bench_task,
    verdict as tb21_verdict,
)
from common.runner import EvalTask, run_batch, write_json  # noqa: E402
from common.stats import bootstrap_ci  # noqa: E402
from common.unix_forwarder import UnixModelForwarder, resolve_shared_tmp_root  # noqa: E402

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
HOOKS = HERE / "runtime_hooks"
DEFAULT_POLICY = HERE / "egress_proxy" / "policy.json"
_IDENTITY_LOCK = threading.Lock()
CLEANUP_IMAGES_ENV = "MT2_CLEANUP_TASK_IMAGES"


class TaskImageLeaseManager:
    """Reference-counted task Docker image lifecycle manager bounding host disk footprint to O(concurrency)."""

    def __init__(
        self,
        tasks: list[EvalTask],
        *,
        enabled: bool,
        protected_images: set[str] | None = None,
        rmi_fn=None,
    ):
        self.enabled = enabled
        self.protected = {x for x in (protected_images or set()) if x}
        self._lock = threading.Lock()
        self._unfinished: set[str] = {t.task_id for t in tasks}
        self._task_images: dict[str, set[str]] = {}
        for t in tasks:
            img = str(t.meta.get("docker_image") or "").strip()
            self._task_images[t.task_id] = {img} if img else set()
        self._rmi_fn = rmi_fn or self._default_rmi

    @staticmethod
    def should_enable(*, execution_mode: str, benchmark: str, only_generate: bool) -> bool:
        if execution_mode != "docker":
            return False
        raw = os.environ.get(CLEANUP_IMAGES_ENV, "auto").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "always"):
            return True
        return (not only_generate) or benchmark == "terminal_bench_2_1"

    @staticmethod
    def _default_rmi(image: str) -> bool:
        with _host_image_lock(image):
            ps = subprocess.run(
                ["docker", "ps", "-a", "-q", "--filter", f"ancestor={image}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if ps.returncode != 0 or ps.stdout.strip():
                return False
            rm = subprocess.run(["docker", "image", "rm", image], capture_output=True, text=True, timeout=120)
            return rm.returncode == 0

    def bind(self, task_id: str, image: str) -> None:
        img = (image or "").strip()
        if not img:
            return
        with self._lock:
            self._task_images.setdefault(task_id, set()).add(img)

    def release_task(self, task: EvalTask) -> list[str]:
        if not self.enabled:
            return []
        candidates: list[str] = []
        with self._lock:
            self._unfinished.discard(task.task_id)
            imgs = set(self._task_images.get(task.task_id, ()))
            for img in sorted(imgs):
                if img in self.protected:
                    continue
                if any(img in self._task_images.get(other, ()) for other in self._unfinished):
                    continue
                candidates.append(img)
        removed: list[str] = []
        for img in candidates:
            try:
                if self._rmi_fn(img):
                    removed.append(img)
            except Exception:  # noqa: BLE001 - best-effort disk reclamation must never fail a completed task
                pass
        return removed


def ensure_tb21_identity(run_dir: Path, tasks_dir: Path) -> str:
    out = run_dir / "egress" / "tb21_identity.json"
    with _IDENTITY_LOCK:
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            ident = egress_leakrules.build_identity(tasks_dir, policy_path=DEFAULT_POLICY)
            out.write_text(json.dumps(ident, indent=1) + "\n", encoding="utf-8")
    return str(out)


def preflight_coding(
    *,
    benchmark: str,
    execution_mode: str,
    raven_root: Path,
    dataset_path: Path,
    run_dir: Path,
    tasks: list[EvalTask],
) -> None:
    cfg = raven_root / "harnesses" / "mirothinker2" / "raven-code" / "config.eval.json"
    if not cfg.is_file():
        raise RuntimeError(
            f"Raven-Code harness config not found at {cfg}. "
            "Ensure RAVEN_ROOT points to EverMind-AI/Raven on branch feat/mirothinker2_harness."
        )
    if execution_mode != "docker":
        return
    resolve_shared_tmp_root(prefix="mt2c", sock_filename="m.sock")
    chk = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=30)
    if chk.returncode != 0:
        raise RuntimeError(f"Docker daemon is not reachable: {chk.stderr.strip()[-300:]}")
    if benchmark == "terminal_bench_2_1" and any(t.meta.get("allow_internet", True) for t in tasks):
        egress_mode = os.environ.get("TB21_EGRESS_MODE", "enforce")
        if egress_mode != "off":
            egress_upstream = os.environ.get("HTTPS_PROXY", "")
            egress_identity = os.environ.get("TB21_IDENTITY_JSON", "")
            egress_tls = bool(egress_identity) or os.environ.get("TB21_EGRESS_TLS") == "1"
            if egress_tls and not egress_identity:
                egress_identity = ensure_tb21_identity(run_dir, dataset_path)
            egress_ctl.preflight(
                {
                    "mode": egress_mode,
                    "tls": egress_tls,
                    "upstream": egress_upstream,
                    "policy": str(DEFAULT_POLICY),
                    "identity": str(Path(egress_identity)) if egress_tls and egress_identity else None,
                    "routes": {},
                    "direct": [],
                }
            )

RAVEN_CODE_SWITCHES = {
    "RAVEN_SUBAGENT": "1",
    "RAVEN_KEEP_BACKGROUND": "1",
    "RAVEN_TRIM_ABSENT_TOOL_REFS": "1",
    "RAVEN_IMAGE_IN_TOOL_RESULT": "1",
    "RAVEN_READ_FILE_IMAGE_DOC": "1",
    "RAVEN_UNLIMITED_COMPACTION": "1",
    "RAVEN_EMPTY_RETRY_AS_IS": "1",
    "RAVEN_WITHHOLD_TOOL_CALL": "1",
    "RAVEN_TRACING": "0",
    "CODE_API_KEY": "EMPTY",
    "PYTHONDONTWRITEBYTECODE": "1",
}

SNAPSHOT_SH = r"""cd {repo}
git config --global --add safe.directory {repo} 2>/dev/null
idx=$(mktemp -u); cp "$(git rev-parse --git-dir)/index" "$idx" 2>/dev/null
GIT_INDEX_FILE="$idx" git add -A >/dev/null 2>&1 && echo "TREE=$(GIT_INDEX_FILE="$idx" git write-tree)"
echo "HEAD=$(git rev-parse HEAD 2>/dev/null)"
rm -f "$idx"
"""

COLLECT_PATCH_SH = r"""cd {repo}
git config --global --add safe.directory {repo} 2>/dev/null
against={against}; git cat-file -e {against} 2>/dev/null || against={head}
idx=$(mktemp -u); cp "$(git rev-parse --git-dir)/index" "$idx" 2>/dev/null
GIT_INDEX_FILE="$idx" git add -A >/dev/null 2>&1
GIT_INDEX_FILE="$idx" git diff --binary --cached $against > {out}; echo "PATCH_RC=$?"
rm -f "$idx"
"""

ACTIVATE_TESTBED = (
    "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ] && [ -d /opt/miniconda3/envs/testbed ]; then "
    ". /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && echo ENV_TESTBED=1; fi\n"
)


def raven_pythonpath(raven_root: Path, existing: str = "") -> str:
    parts = [
        str(raven_root),
        *(str(p) for p in sorted((raven_root / "plugins-dist").glob("*")) if p.is_dir()),
        *(x for x in existing.split(":") if x),
    ]
    return ":".join(dict.fromkeys(parts))


def render_swe_verified_prompt(problem_statement: str) -> str:
    tmpl = (PROMPTS / "swe_verified_task_template.md").read_text(encoding="utf-8")
    return tmpl.replace("{task}", problem_statement.replace("\r\n", "\n"))


def build_raven_code_config(
    raven_root: Path,
    *,
    model: str,
    api_base: str,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    max_tokens: int = 65536,
    context_window: int = 196608,
) -> dict[str, Any]:
    base_path = raven_root / "harnesses" / "mirothinker2" / "raven-code" / "config.eval.json"
    cfg = json.loads(base_path.read_text(encoding="utf-8"))
    cfg["providers"]["custom"].update(apiBase=api_base, models=[model], protocol="chat")
    defaults = cfg["agents"]["defaults"]
    defaults["model"] = model
    defaults["temperature"] = temperature
    defaults["maxTokens"] = max_tokens
    defaults["contextWindowTokens"] = context_window
    defaults["modelOverrides"] = {
        model: {
            "max_tokens": max_tokens,
            "top_p": top_p,
            "presence_penalty": 0,
            "extra_body": {
                "top_k": top_k,
                "min_p": 0,
                "repetition_penalty": 1.0,
                "chat_template_kwargs": {"preserve_thinking": True},
            },
        }
    }
    return cfg


def parse_kv(text: str) -> dict[str, str]:
    return dict(x.split("=", 1) for x in (text or "").splitlines() if "=" in x and x.split("=", 1)[0].isupper())


def _parse_memory_mb(env: dict[str, Any], default_mb: int = 2048) -> int:
    if "memory_mb" in env and env["memory_mb"] is not None:
        return int(env["memory_mb"])
    raw = str(env.get("memory") or "").strip().upper()
    if raw.endswith("G") or raw.endswith("GB"):
        num = raw.rstrip("B").rstrip("G").strip()
        return int(float(num) * 1024)
    if raw.endswith("M") or raw.endswith("MB"):
        num = raw.rstrip("B").rstrip("M").strip()
        return int(float(num))
    if raw.isdigit():
        return int(raw)
    return default_mb


def parse_task_ids_spec(spec: str | None) -> list[str] | None:
    """Parse comma-separated task IDs or `@/path/to/tasks.txt` while preserving caller order."""
    raw = (spec or "").strip()
    if not raw:
        return None
    if raw.startswith("@"):
        text = Path(raw[1:]).expanduser().read_text(encoding="utf-8")
        tokens: list[str] = []
        for line in text.splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                tokens.extend(tok for tok in re.split(r"[\s,]+", clean) if tok)
    else:
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    ordered = list(dict.fromkeys(tokens))
    return ordered or None


def _order_coding_tasks(
    tasks: list[EvalTask],
    task_ids: set[str] | list[str] | tuple[str, ...] | None,
) -> list[EvalTask]:
    if isinstance(task_ids, (list, tuple)):
        rank = {tid: idx for idx, tid in enumerate(task_ids)}
        return sorted(tasks, key=lambda t: (rank.get(t.task_id, len(rank)), t.task_id))
    mode = os.environ.get("MT2_TASK_ORDER", "lpt").strip().lower()
    if mode in ("alpha", "alphabetical", "id"):
        return sorted(tasks, key=lambda t: t.task_id)
    return sorted(
        tasks,
        key=lambda t: (
            -float(t.meta.get("agent_timeout_s", 0.0)),
            -float(t.meta.get("verifier_timeout_s", 0.0)),
            -int(t.meta.get("memory_mb", 0)),
            t.task_id,
        ),
    )


def load_terminal_bench_tasks(
    tasks_dir: Path,
    limit: int | None = None,
    task_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[EvalTask]:
    dirs = sorted(p for p in tasks_dir.iterdir() if p.is_dir() and (p / "task.toml").is_file())
    if task_ids:
        id_set = set(task_ids)
        dirs = [p for p in dirs if p.name in id_set]
        if isinstance(task_ids, (list, tuple)):
            rank = {tid: idx for idx, tid in enumerate(task_ids)}
            dirs = sorted(dirs, key=lambda p: (rank.get(p.name, len(rank)), p.name))
    if limit:
        dirs = dirs[:limit]
    tasks: list[EvalTask] = []
    for tdir in dirs:
        cfg = tomllib.loads((tdir / "task.toml").read_text(encoding="utf-8"))
        env = cfg.get("environment") or {}
        agent_cfg = cfg.get("agent") or {}
        verifier = cfg.get("verifier") or {}
        v_mult = float(os.environ.get("TB21_VERIFIER_TIMEOUT_MULTIPLIER", "2.0"))
        storage_mb = _parse_memory_mb({"memory_mb": env.get("storage_mb", 10240)}, 10240)
        tasks.append(
            EvalTask(
                task_id=tdir.name,
                prompt=(tdir / "instruction.md").read_text(encoding="utf-8"),
                meta={
                    "task_dir": str(tdir.resolve()),
                    "docker_image": env.get("docker_image", ""),
                    "cpus": float(env.get("cpus", 1)),
                    "memory_mb": _parse_memory_mb(env, 2048),
                    "storage_mb": storage_mb,
                    "allow_internet": bool(env.get("allow_internet", True)),
                    "agent_timeout_s": float(agent_cfg.get("timeout_sec", 900)),
                    "verifier_timeout_s": float(verifier.get("timeout_sec", 900)) * v_mult,
                },
            )
        )
    return _order_coding_tasks(tasks, task_ids)


def load_swe_pro_v2_tasks(
    release_dir: Path,
    limit: int | None = None,
    task_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[EvalTask]:
    troot = release_dir / "tasks" if (release_dir / "tasks").is_dir() else release_dir
    dirs = sorted(p for p in troot.iterdir() if p.is_dir() and (p / "task.toml").is_file())
    if task_ids:
        id_set = set(task_ids)
        dirs = [p for p in dirs if p.name in id_set]
        if isinstance(task_ids, (list, tuple)):
            rank = {tid: idx for idx, tid in enumerate(task_ids)}
            dirs = sorted(dirs, key=lambda p: (rank.get(p.name, len(rank)), p.name))
    if limit:
        dirs = dirs[:limit]
    tasks: list[EvalTask] = []
    for tdir in dirs:
        cfg = tomllib.loads((tdir / "task.toml").read_text(encoding="utf-8"))
        env = cfg.get("environment") or {}
        agent_cfg = cfg.get("agent") or {}
        verifier = cfg.get("verifier") or {}
        tasks.append(
            EvalTask(
                task_id=tdir.name,
                prompt=(tdir / "instruction.md").read_text(encoding="utf-8"),
                meta={
                    "task_dir": str(tdir.resolve()),
                    "docker_image": str(env["docker_image"]),
                    "workdir": str(env.get("workdir") or "/app"),
                    "cpus": float(env.get("cpus", 1)),
                    "memory_mb": _parse_memory_mb(env, 4096),
                    "agent_timeout_s": float(agent_cfg.get("timeout_sec", 3000)),
                    "verifier_timeout_s": float(verifier.get("timeout_sec", 1800)),
                },
            )
        )
    return _order_coding_tasks(tasks, task_ids)


def load_swe_verified_tasks(
    dataset_path: Path,
    limit: int | None = None,
    task_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[list[EvalTask], dict[str, dict[str, Any]]]:
    if dataset_path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(dataset_path).to_pylist()
    elif dataset_path.suffix == ".jsonl":
        rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: r["instance_id"])
    if task_ids:
        id_set = set(task_ids)
        rows = [r for r in rows if r["instance_id"] in id_set]
        if isinstance(task_ids, (list, tuple)):
            rank = {tid: idx for idx, tid in enumerate(task_ids)}
            rows = sorted(rows, key=lambda r: (rank.get(r["instance_id"], len(rank)), r["instance_id"]))
    if limit:
        rows = rows[:limit]
    tasks: list[EvalTask] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        iid = row["instance_id"]
        by_id[iid] = row
        arch = "x86_64"
        default_img = row.get("image") or f"swebench/sweb.eval.{arch}.{iid.lower().replace('__', '_1776_')}:latest"
        tasks.append(
            EvalTask(
                task_id=iid,
                prompt=render_swe_verified_prompt(row["problem_statement"]),
                meta={
                    "repo": row["repo"],
                    "docker_image": default_img,
                    "workdir": "/testbed",
                    "cpus": 1.0,
                    "memory_mb": 4096,
                },
            )
        )
    return _order_coding_tasks(tasks, task_ids), by_id


_IMAGE_LOAD_LOCKS: dict[str, threading.Lock] = {}
_IMAGE_LOAD_GUARD = threading.Lock()
_IMAGE_LOAD_SEM = threading.BoundedSemaphore(max(1, int(os.environ.get("MT2_IMAGE_LOAD_CONCURRENCY", "4"))))
_IMAGE_PULL_SEM = threading.BoundedSemaphore(max(1, int(os.environ.get("MT2_IMAGE_PULL_CONCURRENCY", "2"))))
_OCI_PINS_CACHE: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
_OCI_PINS_GUARD = threading.Lock()
_OCI_INDEX_TYPES = (
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.index.v1+json",
)


@contextlib.contextmanager
def _host_image_lock(key: str):
    """Serialize per-image Docker daemon load/pull/rmi calls across threads and OS processes on a host."""
    with _IMAGE_LOAD_GUARD:
        tlock = _IMAGE_LOAD_LOCKS.setdefault(key, threading.Lock())
    with tlock:
        digest = hashlib.sha1(key.encode("utf-8", errors="replace")).hexdigest()[:16]
        lock_path = Path(tempfile.gettempdir()) / f".mt2-imglock-{digest}.lock"
        fh = None
        try:
            fh = lock_path.open("a+", encoding="utf-8")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            pass
        try:
            yield
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                fh.close()


def _strip_scheme(host_or_url: str) -> str:
    s = host_or_url.strip()
    for prefix in ("https://", "http://"):
        if s.lower().startswith(prefix):
            s = s[len(prefix) :]
            break
    return s.rstrip("/")


def _dockerfile_has_custom_steps(dockerfile: Path, docker_image: str) -> bool:
    """Return True iff `dockerfile` defines build instructions beyond a pass-through `FROM <docker_image>`."""
    if not dockerfile.is_file():
        return False
    lines: list[str] = []
    buf = ""
    for raw in dockerfile.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.endswith("\\"):
            buf += s[:-1].strip() + " "
            continue
        lines.append((buf + s).strip())
        buf = ""
    if buf.strip():
        lines.append(buf.strip())
    if not lines:
        return False
    if not docker_image:
        return True
    if len(lines) == 1 and lines[0].upper().startswith("FROM "):
        tokens = lines[0].split()[1:]
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if tokens and tokens[0] == docker_image:
            return False
    return True


def _mirror_image_candidates(img: str, mirror_spec: str) -> list[str]:
    """Build mirrored OCI references from `DOCKER_REGISTRY_MIRROR`.

    Supports both per-registry mappings (`ghcr.io=ghcr-mirror.example.com,docker.io=hub-mirror.example.com`),
    registry-specific subdomain mirrors (`ghcr.m.daocloud.io`), and universal prefix mirrors (`m.daocloud.io`).
    """
    spec = mirror_spec.strip()
    if not spec or not img:
        return []
    first, sep, rest = img.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        registry, remainder = first, rest
    else:
        registry, remainder = "docker.io", img if sep else f"library/{img}"

    if "=" in spec:
        mapping: dict[str, str] = {}
        for item in re.split(r"[,;]+", spec):
            if "=" in item:
                k, v = item.split("=", 1)
                k, v = k.strip().lower(), _strip_scheme(v)
                if k and v:
                    mapping[k] = v
        mapped = mapping.get(registry.lower()) or mapping.get("*")
        if not mapped:
            return []
        if registry == "docker.io" and sep:
            return [f"{mapped}/{img}"]
        return [f"{mapped}/{remainder}"]

    m = _strip_scheme(spec)
    if not m:
        return []
    if registry == "docker.io":
        return [f"{m}/{img if sep else remainder}"]
    reg_prefix = registry.split(".", 1)[0].lower() + "."
    if m.lower().startswith(reg_prefix):
        return [f"{m}/{remainder}"]
    return [f"{m}/{img}"]


def _docker_pull_with_retries(ref: str, *, attempts: int = 4, timeout: float = 1200.0) -> None:
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            proc = subprocess.run(["docker", "pull", ref], capture_output=True, text=True, timeout=timeout)
            if proc.returncode == 0:
                return
            last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-500:]
        except subprocess.TimeoutExpired:
            last_err = f"timed out after {int(timeout)}s"
        if attempt < attempts:
            time.sleep(5 * attempt)
    raise RuntimeError(f"docker pull {ref} failed after {attempts} attempts: {last_err}")


def _docker_build_with_retries(tag: str, context_dir: Path, *, attempts: int = 3, timeout: float = 1800.0) -> None:
    env = {**os.environ, "DOCKER_BUILDKIT": os.environ.get("DOCKER_BUILDKIT", "0")}
    build_args: list[str] = []
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        if os.environ.get(k):
            build_args += ["--build-arg", f"{k}={os.environ[k]}"]
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            proc = subprocess.run(
                ["docker", "build", "-t", tag, *build_args, str(context_dir)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            if proc.returncode == 0:
                return
            last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-500:]
        except subprocess.TimeoutExpired:
            last_err = f"timed out after {int(timeout)}s"
        if attempt < attempts:
            time.sleep(5 * attempt)
    raise RuntimeError(f"docker build {tag} failed after {attempts} attempts: {last_err}")


def archive_candidates_for_image(image_ref: str, task_id: str) -> list[str]:
    """Return ordered archive basenames (without extension) for any OCI image reference and task ID."""
    stems: list[str] = []
    if image_ref:
        tail = image_ref.rsplit("/", 1)[-1]
        name_no_tag, _, tag = tail.partition(":")
        stems.append(tail.replace(":", "_"))
        if name_no_tag:
            stems.append(name_no_tag)
        if tag and tag not in ("latest", "local"):
            stems.append(tag)
        stems.append(re.sub(r"[:/]+", "_", image_ref))
    if task_id:
        stems.append(task_id)
        stems.append(task_id.lower().replace("__", "_1776_"))
    seen: set[str] = set()
    names: list[str] = []
    for s in stems:
        if s and s not in seen:
            seen.add(s)
            names.append(f"{s}.tar")
            names.append(f"{s}.tar.gz")
    return names


def _load_docker_archive(tar_path: Path) -> tuple[str | None, str | None]:
    if tar_path.name.endswith(".tar.gz"):
        with gzip.open(tar_path, "rb") as gz_in:
            proc = subprocess.Popen(["docker", "load"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                shutil.copyfileobj(gz_in, proc.stdin)
            finally:
                proc.stdin.close()
                proc.stdin = None
            out_b, err_b = proc.communicate(timeout=900)
            if proc.returncode != 0:
                raise RuntimeError(f"docker load {tar_path} failed: {err_b.decode(errors='replace')[-300:]}")
            stdout = out_b.decode(errors="replace")
    else:
        res = subprocess.run(["docker", "load", "-i", str(tar_path)], capture_output=True, text=True, check=True, timeout=900)
        stdout = res.stdout
    loaded_ref = loaded_id = None
    for line in stdout.splitlines():
        if "Loaded image:" in line:
            loaded_ref = line.split("Loaded image:", 1)[1].strip()
        elif "Loaded image ID:" in line:
            loaded_id = line.split("Loaded image ID:", 1)[1].strip()
    return loaded_ref, loaded_id


def _locate_oci_blob(digest: str, roots: list[Path]) -> Path | None:
    if ":" not in digest:
        return None
    algo, hexd = digest.split(":", 1)
    if not algo or len(hexd) < 4:
        return None
    for root in roots:
        for cand in (
            root / "blobs" / algo / hexd[:2] / hexd / "data",
            root / algo / hexd[:2] / hexd / "data",
            root / "blobs" / algo / hexd,
            root / algo / hexd,
        ):
            if cand.is_file():
                return cand
    return None


def _get_oci_pins(pins_file: str) -> dict[str, dict[str, Any]]:
    p = Path(pins_file).expanduser().resolve()
    if not p.is_file():
        return {}
    key = (str(p), int(p.stat().st_mtime_ns))
    with _OCI_PINS_GUARD:
        cached = _OCI_PINS_CACHE.get(key)
        if cached is not None:
            return cached
        data = json.loads(p.read_text(encoding="utf-8"))
        _OCI_PINS_CACHE.clear()
        _OCI_PINS_CACHE[key] = data
        return data


def _load_oci_pinned_image(
    task_id: str,
    target_img: str,
    pins_file: str,
    blob_dirs: str,
) -> tuple[str | None, str | None] | None:
    """Assemble and `docker load` a digest-pinned image from standard OCI / Docker Registry v2 blob stores."""
    if not pins_file or not blob_dirs:
        return None
    roots = [Path(d.strip()).expanduser() for d in blob_dirs.split(":") if d.strip()]
    if not roots:
        return None
    pins = _get_oci_pins(pins_file)
    pin = pins.get(task_id) or (pins.get(target_img) if target_img else None)
    if not isinstance(pin, dict) or not pin.get("manifest") or not pin.get("config"):
        return None

    man_digest = str(pin["manifest"])
    cfg_digest = str(pin["config"])
    man_path = _locate_oci_blob(man_digest, roots)
    if man_path is None:
        return None
    man_bytes = man_path.read_bytes()
    man_algo, _ = man_digest.split(":", 1)
    if f"{man_algo}:{hashlib.new(man_algo, man_bytes).hexdigest()}" != man_digest:
        raise RuntimeError(f"OCI manifest digest mismatch at {man_path} for {task_id}")
    man = json.loads(man_bytes)
    if man.get("mediaType") in _OCI_INDEX_TYPES or "manifests" in man:
        return None
    if (man.get("config") or {}).get("digest") != cfg_digest:
        raise RuntimeError(f"OCI config digest mismatch in manifest for {task_id}")
    layers = man.get("layers") or []
    if _locate_oci_blob(cfg_digest, roots) is None or any(_locate_oci_blob(str(l["digest"]), roots) is None for l in layers):
        return None

    repo_tag = target_img or str(pin.get("ref") or f"mt2-task/{task_id}:local")
    chunk_sz = 1 << 20

    def _add_verified_blob(tf: tarfile.TarFile, arc_name: str, digest: str) -> None:
        src_path = _locate_oci_blob(digest, roots)
        if src_path is None:
            raise FileNotFoundError(digest)
        algo, _ = digest.split(":", 1)
        h = hashlib.new(algo)
        info = tarfile.TarInfo(arc_name)
        info.size = src_path.stat().st_size

        class _CheckedReader(io.RawIOBase):
            def __init__(self, fh):
                self._fh = fh

            def readable(self) -> bool:
                return True

            def readinto(self, b) -> int:
                n = self._fh.readinto(b)
                if n:
                    h.update(memoryview(b)[:n])
                return n

        with src_path.open("rb") as fh:
            tf.addfile(info, io.BufferedReader(_CheckedReader(fh), chunk_sz))
        if f"{algo}:{h.hexdigest()}" != digest:
            raise RuntimeError(f"OCI blob digest mismatch at {src_path}: expected {digest}")

    proc = subprocess.Popen(["docker", "load"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    stream_err: Exception | None = None
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            cfg_hex = cfg_digest.split(":", 1)[1]
            _add_verified_blob(tf, f"{cfg_hex}.json", cfg_digest)
            layer_names: list[str] = []
            for layer in layers:
                ldigest = str(layer["digest"])
                lhex = ldigest.split(":", 1)[1]
                mt = str(layer.get("mediaType") or "")
                ext = ".tar.zst" if "zstd" in mt else ".tar" if mt.endswith(".tar") else ".tar.gz"
                lname = f"{lhex}{ext}"
                layer_names.append(lname)
                _add_verified_blob(tf, lname, ldigest)
            manifest_payload = json.dumps(
                [{"Config": f"{cfg_hex}.json", "RepoTags": [repo_tag], "Layers": layer_names}]
            ).encode("utf-8")
            minfo = tarfile.TarInfo("manifest.json")
            minfo.size = len(manifest_payload)
            tf.addfile(minfo, io.BytesIO(manifest_payload))
    except Exception as exc:  # noqa: BLE001
        stream_err = exc
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.stdin = None
    out_b, err_b = proc.communicate(timeout=900)
    if stream_err is not None:
        raise RuntimeError(f"OCI blob stream for {task_id} failed: {stream_err}") from stream_err
    if proc.returncode != 0:
        raise RuntimeError(f"docker load (OCI pin {task_id}) failed: {err_b.decode(errors='replace')[-300:]}")
    stdout = out_b.decode(errors="replace")
    loaded_ref = loaded_id = None
    for line in stdout.splitlines():
        if "Loaded image:" in line:
            loaded_ref = line.split("Loaded image:", 1)[1].strip()
        elif "Loaded image ID:" in line:
            loaded_id = line.split("Loaded image ID:", 1)[1].strip()
    return loaded_ref or repo_tag, loaded_id


def ensure_task_image(
    task: EvalTask,
    image_archives: str = "",
    image_leases: TaskImageLeaseManager | None = None,
) -> str:
    """Resolve a task's Docker image across local cache, OCI blob store, `IMAGE_ARCHIVES`, local Dockerfile, or registry."""
    img = str(task.meta.get("docker_image") or "").strip()
    lock_key = img or task.task_id

    with _host_image_lock(lock_key):
        if img and subprocess.run(["docker", "image", "inspect", img], capture_output=True).returncode == 0:
            if image_leases is not None:
                image_leases.bind(task.task_id, img)
            return img

        oci_pins = os.environ.get("OCI_IMAGE_PINS", "").strip()
        oci_blobs = os.environ.get("OCI_BLOB_DIRS", "").strip()
        if oci_pins and oci_blobs:
            with _IMAGE_LOAD_SEM:
                oci_loaded = _load_oci_pinned_image(task.task_id, img, oci_pins, oci_blobs)
            if oci_loaded is not None:
                loaded_ref, loaded_id = oci_loaded
                if image_leases is not None and loaded_ref:
                    image_leases.bind(task.task_id, loaded_ref)
                target = img or loaded_ref or f"mt2-task/{task.task_id}:local"
                src = loaded_ref or loaded_id
                if src and src != target:
                    if subprocess.run(["docker", "image", "inspect", target], capture_output=True).returncode != 0:
                        subprocess.run(["docker", "tag", src, target], check=True, capture_output=True)
                if image_leases is not None:
                    image_leases.bind(task.task_id, target)
                return target

        candidates = archive_candidates_for_image(img, task.task_id)
        for raw_dir in (image_archives or "").split(":"):
            base_dir = raw_dir.strip()
            if not base_dir:
                continue
            for fname in candidates:
                tar_path = Path(base_dir) / fname
                if not tar_path.is_file():
                    continue
                with _IMAGE_LOAD_SEM:
                    loaded_ref, loaded_id = _load_docker_archive(tar_path)
                if image_leases is not None and loaded_ref:
                    image_leases.bind(task.task_id, loaded_ref)
                target = img or loaded_ref or f"mt2-task/{task.task_id}:local"
                src = loaded_ref or loaded_id
                if src and src != target:
                    if subprocess.run(["docker", "image", "inspect", target], capture_output=True).returncode != 0:
                        subprocess.run(["docker", "tag", src, target], check=True, capture_output=True)
                if image_leases is not None:
                    image_leases.bind(task.task_id, target)
                return target

        raw_tdir = task.meta.get("task_dir")
        dockerfile_dir = (Path(str(raw_tdir)) / "environment") if raw_tdir else None
        dockerfile = (dockerfile_dir / "Dockerfile") if dockerfile_dir else None
        has_custom_dockerfile = bool(dockerfile and _dockerfile_has_custom_steps(dockerfile, img))

        if img and not (has_custom_dockerfile and os.environ.get("MT2_PREFER_DOCKERFILE_BUILD") == "1"):
            mirror_spec = os.environ.get("DOCKER_REGISTRY_MIRROR", "").strip()
            pull_err: Exception | None = None
            try:
                with _IMAGE_PULL_SEM:
                    if subprocess.run(["docker", "image", "inspect", img], capture_output=True).returncode != 0:
                        pulled = False
                        for mirrored in _mirror_image_candidates(img, mirror_spec):
                            try:
                                _docker_pull_with_retries(mirrored, attempts=2, timeout=900.0)
                                subprocess.run(["docker", "tag", mirrored, img], check=True, capture_output=True)
                                if image_leases is not None:
                                    image_leases.bind(task.task_id, mirrored)
                                pulled = True
                                break
                            except (subprocess.SubprocessError, OSError, RuntimeError) as m_exc:
                                if os.environ.get("DOCKER_REGISTRY_MIRROR_STRICT") == "1":
                                    raise
                                pull_err = m_exc
                        if not pulled:
                            _docker_pull_with_retries(img, attempts=4, timeout=1200.0)
                if image_leases is not None:
                    image_leases.bind(task.task_id, img)
                return img
            except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
                pull_err = exc
                if not has_custom_dockerfile:
                    raise RuntimeError(str(pull_err)) from exc

        if dockerfile_dir and dockerfile and dockerfile.is_file() and (not img or has_custom_dockerfile):
            tag = img or f"mt2-task/{task.task_id}:local"
            with _IMAGE_PULL_SEM:
                _docker_build_with_retries(tag, dockerfile_dir, attempts=3, timeout=1800.0)
            if image_leases is not None:
                image_leases.bind(task.task_id, tag)
            return tag
    raise RuntimeError(f"Task {task.task_id} has neither a docker_image nor environment/Dockerfile")


def read_wire_summary(wire_dir: Path) -> dict[str, Any]:
    calls_file = wire_dir / "calls.jsonl"
    calls = []
    if calls_file.is_file():
        for line in calls_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    calls.append(json.loads(line))
                except ValueError:
                    continue
    first_tools = None
    gz = wire_dir / "first-tools.request.json.gz"
    if gz.is_file():
        try:
            first_tools = json.loads(gzip.open(gz, "rt", encoding="utf-8").read())
        except (OSError, EOFError, ValueError):
            first_tools = None
    offered = next((c.get("tools") for c in calls if c.get("tools")), None)
    return {"n_calls": len(calls), "offered_tools": offered, "calls": calls, "first_tools": first_tools}


def run_coding_task_local(
    *,
    benchmark: str,
    task: EvalTask,
    task_dir: Path,
    raven_root: Path,
    raven_python: Path,
    args: argparse.Namespace,
    api_key: str,
) -> dict[str, Any]:
    """Host-mode Raven-Code execution inside an isolated scratch workspace (`--execution-mode local`)."""
    control = task_dir / "control"
    ws = task_dir / "workspace_repo"
    deliverables = task_dir / "workspace" / "deliverable_files"
    for d in (control, deliverables):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    if not ws.exists():
        src_repo = task.meta.get("local_repo")
        if src_repo and Path(src_repo).is_dir():
            shutil.copytree(src_repo, ws, symlinks=True)
        else:
            ws.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q"], cwd=ws, check=False)
            (ws / "README.md").write_text("# Workspace\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=ws, check=False)
            subprocess.run(
                ["git", "-c", "user.name=eval", "-c", "user.email=eval@local", "commit", "-q", "-m", "init"],
                cwd=ws,
                check=False,
            )

    sock_dir = Path("/var/tmp") / f"mt2-code-local-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    sock_path = sock_dir / "model.sock"
    forwarder = HostUnixModelForwarder(sock_path, args.api_base, api_key)
    forwarder.start()
    bridge_proc = None
    t0 = time.monotonic()
    try:
        wire_dir = control / "wire"
        wire_dir.mkdir(parents=True, exist_ok=True)
        # Pick free loopback port for wire_bridge
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        bridge_proc = subprocess.Popen(
            [
                str(raven_python),
                str(HOOKS / "wire_bridge.py"),
                "--port",
                str(port),
                "--socket",
                str(sock_path),
                "--wire",
                str(wire_dir),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.3)
        ctx_win = 204800 if benchmark == "swe_verified" else 196608
        cfg = build_raven_code_config(
            raven_root,
            model=args.model,
            api_base=f"http://127.0.0.1:{port}/v1",
            context_window=ctx_win,
        )
        cfg_path = control / "code-config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        snap = parse_kv(
            subprocess.run(["bash", "-c", SNAPSHOT_SH.format(repo=shlex.quote(str(ws)))], capture_output=True, text=True).stdout
        )
        env = {
            **os.environ,
            **RAVEN_CODE_SWITCHES,
            "RAVEN_HOME": str(control / "raven_home"),
            "CODE_STATE_ROOT": str(control / "state"),
            "PYTHONPATH": raven_pythonpath(raven_root, os.environ.get("PYTHONPATH", "")),
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        wall_s = 14400 if benchmark == "terminal_bench_2_1" else 9000
        res = subprocess.run(
            [
                str(raven_python),
                str(raven_root / "agents" / "raven-code" / "run.py"),
                "--config",
                str(cfg_path),
                "--workspace",
                str(ws),
                "--session",
                "main",
                "--task",
                task.prompt,
            ],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            timeout=wall_s,
        )
        (control / "agent.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
        if snap.get("HEAD"):
            against = snap["TREE"] if benchmark == "swe_verified" else snap["HEAD"]
            subprocess.run(
                [
                    "bash",
                    "-c",
                    COLLECT_PATCH_SH.format(
                        repo=shlex.quote(str(ws)),
                        against=against,
                        head=snap["HEAD"],
                        out=shlex.quote(str(deliverables / "patch.diff")),
                    ),
                ],
                check=False,
            )
        wsum = read_wire_summary(wire_dir)
        return {
            "task_id": task.task_id,
            "exit_code": res.returncode,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "steps": wsum["n_calls"],
            "offered_tools": wsum["offered_tools"],
            "patch_bytes": (deliverables / "patch.diff").stat().st_size if (deliverables / "patch.diff").is_file() else 0,
            "error": None if res.returncode == 0 else f"raven-code exited {res.returncode}",
        }
    finally:
        if bridge_proc is not None:
            bridge_proc.kill()
        forwarder.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


def run_tb21_verifier(
    *,
    box: DockerBox,
    tests_dir: Path,
    verifier_out: Path,
    verifier_log_path: Path,
    venv_map: dict[str, str],
    v_timeout: float,
    workdir: str,
    retry_delay_s: float = 3.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Terminal-Bench 2.1's `tests/test.sh` in the finished container and parse its verdict.

    If the first verifier invocation finishes without writing a CTRF report (`verifier_no_report`,
    such as a transient proxy `502` or unpopulated apt lists during `curl` / `uv` bootstrap),
    retry `test.sh` once inside the same container before treating any remaining missing verdict
    as a retryable `environment` failure.
    """
    box.put(tests_dir, "/tests")
    env_with_retries = {"UV_HTTP_RETRIES": "5", **venv_map}
    v_env = (
        "export " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env_with_retries.items()) + "\n"
        'for _ca_var in SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE; do '
        'eval "_ca_val=\\${$_ca_var:-}"; '
        'if [ -n "$_ca_val" ] && [ ! -r "$_ca_val" ]; then unset "$_ca_var"; fi; '
        "done\n"
    )
    run_cmd = f"{v_env}if command -v bash >/dev/null 2>&1; then bash /tests/test.sh; else sh /tests/test.sh; fi\n"
    box.run("mkdir -p /logs/verifier /logs/agent /opt/uv-python-rw", timeout_s=30, user="0")
    v_rc, v_log = box.run(run_cmd, timeout_s=v_timeout, user="0", workdir=workdir)
    shutil.rmtree(verifier_out, ignore_errors=True)
    box.get("/logs/verifier", verifier_out)
    v_verdict = tb21_verdict(verifier_out)
    verifier_attempts = 1

    if v_verdict["status"] == "verifier_no_report" and v_rc not in (None, 124):
        if retry_delay_s > 0:
            time.sleep(retry_delay_s)
        verifier_attempts = 2
        repair_cmd = (
            f"{v_env}set +e\n"
            "rm -rf /logs/verifier && mkdir -p /logs/verifier\n"
            "if ! command -v curl >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then "
            "DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates; "
            "fi\n"
            "if command -v bash >/dev/null 2>&1; then bash /tests/test.sh; else sh /tests/test.sh; fi\n"
        )
        v_rc2, v_log2 = box.run(repair_cmd, timeout_s=v_timeout, user="0", workdir=workdir)
        v_rc = v_rc2
        v_log = f"{v_log}\n--- verifier retry (after verifier_no_report) ---\n{v_log2}"
        shutil.rmtree(verifier_out, ignore_errors=True)
        box.get("/logs/verifier", verifier_out)
        v_verdict = tb21_verdict(verifier_out)

    verifier_log_path.write_text(v_log, encoding="utf-8")
    reward_file = verifier_out / "reward.txt"
    has_reward = reward_file.is_file() and bool(reward_file.read_text(encoding="utf-8", errors="replace").strip())
    verifier_meta = {
        "verifier_rc": v_rc,
        "verifier_timed_out": v_rc in (None, 124),
        "has_reward": has_reward,
        "verifier_status": v_verdict["status"],
        "verifier_attempts": verifier_attempts,
    }
    return verifier_meta, v_verdict


def run_coding_task_docker(
    *,
    benchmark: str,
    task: EvalTask,
    task_dir: Path,
    raven_root: Path,
    raven_venv: Path,
    raven_python_dir: Path | None,
    args: argparse.Namespace,
    api_key: str,
    run_dir: Path,
    image_leases: TaskImageLeaseManager | None = None,
) -> dict[str, Any]:
    """Full isolated Docker execution matching the MiroThinker-2.0 Coding evaluation protocol."""
    control = task_dir / "control"
    deliverables = task_dir / "workspace" / "deliverable_files"
    verifier_out = task_dir / "verifier"
    for d in (control, deliverables, verifier_out):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    wire_dir = control / "wire"
    wire_dir.mkdir(parents=True, exist_ok=True)

    ctx_win = 204800 if benchmark == "swe_verified" else 196608
    cfg = build_raven_code_config(
        raven_root,
        model=args.model,
        api_base="http://127.0.0.1:18080/v1",
        context_window=ctx_win,
    )
    (control / "code-config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (control / "message.txt").write_text(task.prompt, encoding="utf-8")
    shutil.copyfile(HOOKS / "wire_bridge.py", control / "wire_bridge.py")
    shutil.copyfile(HOOKS / "oom_guard.py", control / "oom_guard.py")
    pyhooks = control / "pyhooks"
    pyhooks.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HOOKS / "sitecustomize.py", pyhooks / "sitecustomize.py")
    host_ca_candidates: list[Path] = sorted(raven_venv.glob("lib/python*/site-packages/certifi/cacert.pem"))
    try:
        import certifi  # type: ignore[import-not-found]

        host_ca_candidates.append(Path(certifi.where()))
    except Exception:  # noqa: BLE001
        pass
    host_ca_candidates.extend(
        Path(p)
        for p in (
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/ca-bundle.pem",
            "/etc/ssl/cert.pem",
        )
    )
    for ca_cand in host_ca_candidates:
        if ca_cand.is_file() and ca_cand.stat().st_size > 0:
            shutil.copyfile(ca_cand, control / "host-ca-bundle.pem")
            break
    for item in [control, *control.rglob("*")]:
        try:
            item.chmod(0o777 if item.is_dir() else 0o666)
        except OSError:
            pass

    image_archives = os.environ.get("IMAGE_ARCHIVES", "")
    try:
        image = ensure_task_image(task, image_archives, image_leases=image_leases)
    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        return {
            "task_id": task.task_id,
            "error": f"image setup failed: {exc}",
            "failure": {"category": "environment", "detail": "image_setup_failed"},
        }
    cpus = float(task.meta.get("cpus", 1.0))
    memory_mb = int(task.meta.get("memory_mb", 4096 if benchmark != "terminal_bench_2_1" else 2048))
    wall_s = float(14400 if benchmark == "terminal_bench_2_1" else 9000)

    egress = None
    attempt_tok = None
    container_env: dict[str, str] = {}
    network = "none"
    extra_Prep: list[str] = []
    egress_mode = os.environ.get("TB21_EGRESS_MODE", "enforce")
    egress_upstream = os.environ.get("HTTPS_PROXY", "")
    egress_identity = os.environ.get("TB21_IDENTITY_JSON", "")
    egress_tls = bool(egress_identity) or os.environ.get("TB21_EGRESS_TLS") == "1"
    if benchmark == "terminal_bench_2_1" and task.meta.get("allow_internet", True):
        # Configure apt retries & disable plain-HTTP pipelining across single-exchange proxy hops
        extra_Prep.append(
            'if [ -d /etc/apt/apt.conf.d ]; then '
            'printf \'Acquire::Retries "3";\\nAcquire::http::Pipeline-Depth "0";\\n\' >/etc/apt/apt.conf.d/99mt2-resilience; '
            'fi'
        )
        # Archived Debian releases (stretch/buster/bullseye) moved debian-security upstream to archive.debian.org
        extra_Prep.append(
            'if [ -f /etc/os-release ] && grep -qE \'^VERSION_CODENAME="?(stretch|buster|bullseye)"?$\' /etc/os-release; then '
            'for f in /etc/apt/sources.list /etc/apt/sources.list.d/*; do '
            '[ -f "$f" ] && sed -i -E \'s#https?://(deb|security)\\.debian\\.org/debian-security#http://archive.debian.org/debian-security#g\' "$f"; '
            'done; '
            'mkdir -p /etc/apt/apt.conf.d && echo \'Acquire::Check-Valid-Until "false";\' >/etc/apt/apt.conf.d/99archive-valid; '
            'fi'
        )
        if egress_mode != "off":
            if egress_tls and not egress_identity:
                egress_identity = ensure_tb21_identity(run_dir, Path(task.meta["task_dir"]).parent)
            egress = egress_ctl.acquire(
                run_dir,
                {
                    "mode": egress_mode,
                    "tls": egress_tls,
                    "upstream": egress_upstream,
                    "policy": str(DEFAULT_POLICY),
                    "identity": str(Path(egress_identity)) if egress_tls and egress_identity else None,
                    "routes": {},
                    "direct": [],
                },
            )
            attempt_tok = egress_ctl.attempt_id(egress.name, task.task_id)
            network = egress.network
            base_env = (
                {"SSL_CERT_FILE": egress_ctl.CA_BUNDLE, "REQUESTS_CA_BUNDLE": egress_ctl.CA_BUNDLE}
                if egress.ca_cert
                else {}
            )
            container_env = egress.env(base_env, f"{attempt_tok}.agent")
            extra_Prep.extend(egress.ca_prep())
        else:
            network = "bridge"
            if egress_upstream:
                for pvar in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                    container_env[pvar] = egress_upstream
                container_env["no_proxy"] = container_env["NO_PROXY"] = "127.0.0.1,localhost"

    if benchmark == "swe_verified" and task.meta.get("repo") in PACKAGES:
        extra_Prep.append(scrub_script(PACKAGES[task.meta["repo"]]))

    forwarder = UnixModelForwarder.create(
        prefix="mt2c", upstream_api_base=args.api_base, api_key=api_key, sock_filename="m.sock"
    )
    sock_dir = forwarder.sock_dir

    cname = f"mt2-code-{task.task_id[:36]}-{uuid.uuid4().hex[:6]}".lower().replace("_", "-")
    t0 = time.monotonic()
    try:
        mounts = [
            "-v",
            f"{control}:/control",
            "-v",
            f"{sock_dir}:/model_sock",
            "-v",
            f"{raven_root}:/opt/raven:ro",
            "-v",
            f"{raven_venv}:{raven_venv}:ro",
        ]
        # Also mount the base Python tree if the venv symlink points into an external uv/conda Python dir
        venv_py = raven_venv / "bin" / "python"
        py_dirs_to_mount: list[Path] = []
        if venv_py.is_symlink():
            link_target = Path(os.path.abspath(os.path.join(str(venv_py.parent), os.readlink(venv_py))))
            py_dirs_to_mount.append(link_target.parents[1])
        real_py = Path(os.path.realpath(venv_py)).parents[1]
        py_dirs_to_mount.append(real_py)
        mounted_py_roots: set[str] = set()
        for pdir in py_dirs_to_mount:
            cand = pdir.parent if pdir.parent.name == "python" else pdir
            if cand.is_dir() and not str(cand).startswith(("/usr", "/bin", "/lib")) and str(cand) not in mounted_py_roots:
                mounts += ["-v", f"{cand}:{cand}:ro"]
                mounted_py_roots.add(str(cand))
        if raven_python_dir and raven_python_dir.is_dir():
            mounts += ["-v", f"{raven_python_dir}:{raven_python_dir}:ro"]
        host_glibc_ld = Path("/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
        if host_glibc_ld.exists():
            host_glibc_dir = os.path.realpath(str(host_glibc_ld.parent))
            if os.path.isdir(host_glibc_dir):
                mounts += ["-v", f"{host_glibc_dir}:/opt/host-glibc:ro"]

        run_base = [
            "run",
            "-d",
            "--pull=never",
            "--name",
            cname,
            "--cpus",
            str(cpus),
            "--memory",
            f"{memory_mb}m",
            "--ulimit",
            "nofile=65536:65536",
            *(
                ["--ulimit", f"fsize={int(task.meta['storage_mb']) * 1024 * 1024}"]
                if task.meta.get("storage_mb")
                else []
            ),
            "--network",
            network,
            *(["--dns", "127.0.0.1"] if egress is not None else []),
            *mounts,
        ]
        if benchmark == "swe_pro_v2":
            for k, v in SYSCTLS.items():
                run_base += ["--sysctl", f"{k}={v}"]
        for k, v in container_env.items():
            run_base += ["-e", f"{k}={v}"]
        sleep_tail = ["sleep", str(int(wall_s + 3600))]
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        proc = subprocess.run(["docker", *run_base, image, *sleep_tail], capture_output=True, text=True, timeout=600)
        if proc.returncode != 0 and any(
            tok in (proc.stderr or "") for tok in ("Unable to find image", "No such image")
        ):
            image = ensure_task_image(task, image_archives, image_leases=image_leases)
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
            proc = subprocess.run(["docker", *run_base, image, *sleep_tail], capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            return {
                "task_id": task.task_id,
                "error": f"docker run failed: {proc.stderr.strip()[-500:]}",
                "failure": {"category": "environment", "detail": "docker_run_failed"},
            }

        box = DockerBox(cname)
        py_bin = f"{raven_venv}/bin/python"
        py_path_in_container = ":".join(
            [
                "/opt/raven",
                *(
                    f"/opt/raven/plugins-dist/{p.name}"
                    for p in sorted((raven_root / "plugins-dist").glob("*"))
                    if p.is_dir()
                ),
            ]
        )
        # 1. Probe native venv Python first; if the container uses musl (with or without gcompat/libc6-compat)
        #    or an older glibc incompatible with the host Python build, generate a zero-mutation `/tmp/.mt2-py`
        #    wrapper invoking `/opt/host-glibc/ld-linux-x86-64.so.2 --library-path /opt/host-glibc` without
        #    altering `/lib64` or `/lib` of the container's native toolchain.
        py_q = shlex.quote(py_bin)
        probe_cmd = (
            f"PYTHONPATH={shlex.quote(py_path_in_container)} \"$PY_EXEC\" "
            "-c 'import ssl, sqlite3, raven; print(\"RAVEN_RUNTIME_OK\")'"
        )
        _, bridge_out = box.run(
            f"PY_EXEC={py_q}\n"
            f"if ! {probe_cmd} 2>/dev/null; then\n"
            "  if [ -x /opt/host-glibc/ld-linux-x86-64.so.2 ]; then\n"
            f"    printf '#!/bin/sh\\nexec /opt/host-glibc/ld-linux-x86-64.so.2 --library-path /opt/host-glibc %s \"$@\"\\n' {py_q} >/tmp/.mt2-py\n"
            "    chmod 755 /tmp/.mt2-py\n"
            "    PY_EXEC=/tmp/.mt2-py\n"
            "  fi\n"
            f"  {probe_cmd}\n"
            "fi\n"
            "printf '%s' \"$PY_EXEC\" >/control/py_exec.txt\n"
            f"CODE_MODEL_API_KEY={shlex.quote(api_key)} nohup \"$PY_EXEC\" /control/wire_bridge.py "
            "--port 18080 --socket /model_sock/m.sock --wire /control/wire >/control/bridge.log 2>&1 &\n"
            "\"$PY_EXEC\" -c 'import socket,time\n"
            "for _ in range(40):\n"
            "  try: socket.create_connection((\"127.0.0.1\",18080),2).close(); print(\"BRIDGE_UP\"); break\n"
            "  except OSError: time.sleep(0.25)'",
            timeout_s=60,
            user="0",
        )
        if "RAVEN_RUNTIME_OK" not in bridge_out or "BRIDGE_UP" not in bridge_out:
            return {
                "task_id": task.task_id,
                "error": f"container runtime/bridge probe failed: {bridge_out[-400:]}",
                "failure": {"category": "environment", "detail": "runtime_or_bridge_probe_failed"},
            }
        raw_py_bin = py_bin
        py_exec = (
            (control / "py_exec.txt").read_text(encoding="utf-8").strip()
            if (control / "py_exec.txt").is_file()
            else ""
        ) or raw_py_bin
        py_bin = shlex.quote(py_exec)
        # 2. Prep CA / scrub if configured
        if extra_Prep:
            prep_rc, prep_out = box.run("\n".join(["set +e", *extra_Prep, "exit 0"]), timeout_s=600, user="0")
            (control / "prep.log").write_text(prep_out, encoding="utf-8")

        # 3. Determine workdir & git snapshot for patch benchmarks
        _, who_out = box.run('echo "PWD=$(pwd)"; echo "UID=$(id -u)"; echo "GID=$(id -g)"', timeout_s=30)
        who = parse_kv(who_out)
        workdir = str(task.meta.get("workdir") or who.get("PWD") or "/")
        snap: dict[str, str] = {}
        if benchmark in ("swe_pro_v2", "swe_verified"):
            _, snap_out = box.run(SNAPSHOT_SH.format(repo=shlex.quote(workdir)), timeout_s=300, user="0")
            snap = parse_kv(snap_out)

        # 4. Stage RAVEN_HOME outside workdir, start container-wide OOM guard as root, & launch Raven-Code
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in RAVEN_CODE_SWITCHES.items())
        wrapper_export = f" MT2_PYTHON_WRAPPER={py_bin}" if py_exec != raw_py_bin else ""
        cond_line = ACTIVATE_TESTBED if benchmark == "swe_verified" else ""
        uid_gid = f"{who.get('UID', '0')}:{who.get('GID', '0')}"
        box.run(
            f"mkdir -p /var/lib/raven-home/.raven && cp /control/code-config.json /var/lib/raven-home/code-config.json "
            f"&& cp /control/message.txt /var/lib/raven-home/.raven/message-1.txt "
            f"&& chown -R {uid_gid} /var/lib/raven-home && chmod a+x /root 2>/dev/null || true\n"
            f"nohup {py_bin} /control/oom_guard.py >/dev/null 2>&1 &",
            timeout_s=60,
            user="0",
        )
        py_hook_path = f"/control/pyhooks:{py_path_in_container}"
        agent_sh = (
            f"cd {shlex.quote(workdir)}\n"
            f"{cond_line}"
            f"{py_bin} -c 'import json, os; open(\"/var/lib/raven-home/image-env.json\", \"w\").write("
            "json.dumps({\"env\": {k: v for k, v in os.environ.items() if k not in (\"SHLVL\", \"_\", \"PWD\", \"OLDPWD\")}}))'\n"
            f"export {exports}{wrapper_export} RAVEN_HOME=/var/lib/raven-home/.raven CODE_STATE_ROOT=/var/lib/raven-home/state "
            f"RC_IMAGE_ENV_FILE=/var/lib/raven-home/image-env.json PYTHONPATH={shlex.quote(py_hook_path)}\n"
            'MSG="$(cat /var/lib/raven-home/.raven/message-1.txt)"; rm -f /var/lib/raven-home/.raven/message-1.txt\n'
            f'{py_bin} /opt/raven/agents/raven-code/run.py --config /var/lib/raven-home/code-config.json '
            f'--workspace {shlex.quote(workdir)} --session main --task "$MSG"\n'
            'echo "RAVEN_EXIT=$?"\n'
        )
        rc, agent_log = box.run(agent_sh, timeout_s=wall_s)
        (control / "agent.log").write_text(agent_log, encoding="utf-8")

        # 5. Reap OOM guard & Raven agent processes (preserving background services started via run_in_background!)
        box.run(
            "cp /tmp/.rc-oom-guard.json /control/oom_guard.json 2>/dev/null; "
            "pkill -9 -f '/control/oom_guard.py'; "
            "pkill -9 -f '/opt/raven/agents/raven-code/run.py'; "
            "pkill -9 -f ' -m raven agent'; "
            "cp -r /var/lib/raven-home/.raven /control/raven_home 2>/dev/null; "
            "cp -r /var/lib/raven-home/state /control/raven_state 2>/dev/null; "
            "chmod -R a+rwX /control 2>/dev/null; true",
            timeout_s=120,
            user="0",
        )

        # 6. Collect submission: container-state verifier (TB2.1) or git diff patch (SWE-Pro v2 / Verified)
        verifier_meta: dict[str, Any] = {}
        tb21_v_status: str | None = None
        if benchmark == "terminal_bench_2_1":
            tdir = Path(task.meta["task_dir"])
            venv_map: dict[str, str] = {"UV_PYTHON_INSTALL_DIR": "/opt/uv-python-rw"}
            if egress is not None and attempt_tok is not None:
                venv_map = egress.env(venv_map, f"{attempt_tok}.verifier")
            elif egress_upstream:
                for pvar in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                    venv_map[pvar] = egress_upstream
                venv_map["no_proxy"] = venv_map["NO_PROXY"] = "127.0.0.1,localhost"
            v_timeout = float(task.meta.get("verifier_timeout_s", 900))
            verifier_meta, v_verdict = run_tb21_verifier(
                box=box,
                tests_dir=tdir / "tests",
                verifier_out=verifier_out,
                verifier_log_path=control / "verifier.log",
                venv_map=venv_map,
                v_timeout=v_timeout,
                workdir=workdir,
            )
            tb21_v_status = v_verdict["status"]
        elif snap.get("HEAD"):
            against = snap["TREE"] if benchmark == "swe_verified" and snap.get("TREE") else snap["HEAD"]
            box.run(
                COLLECT_PATCH_SH.format(
                    repo=shlex.quote(workdir), against=against, head=snap["HEAD"], out="/tmp/.mt2.patch"
                ),
                timeout_s=300,
                user="0",
            )
            box.get("/tmp/.mt2.patch", deliverables / "patch.diff")

        wsum = read_wire_summary(wire_dir)
        calls = wsum["calls"]
        chat = [c for c in calls if "messages" in c]
        if chat and not any(int(c.get("status") or 0) == 200 for c in chat):
            return {
                "task_id": task.task_id,
                "error": "no model request succeeded",
                "failure": {"category": "model_service", "detail": "all_chat_failed"},
            }
        if benchmark == "terminal_bench_2_1" and tb21_v_status != "ok":
            detail = f"verifier: {tb21_v_status}"
            return {
                "task_id": task.task_id,
                "exec_rc": rc,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "steps": wsum["n_calls"],
                "offered_tools": wsum["offered_tools"],
                "patch_bytes": 0,
                "egress_attempt": attempt_tok,
                **verifier_meta,
                "error": detail,
                "failure": {"category": "environment", "detail": detail},
            }
        return {
            "task_id": task.task_id,
            "exec_rc": rc,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "steps": wsum["n_calls"],
            "offered_tools": wsum["offered_tools"],
            "patch_bytes": (deliverables / "patch.diff").stat().st_size if (deliverables / "patch.diff").is_file() else 0,
            "egress_attempt": attempt_tok,
            **verifier_meta,
            "error": None,
            "failure": None,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        forwarder.close()


def grade_swe_verified_task(
    *,
    task_id: str,
    instance_row: dict[str, Any],
    patch_path: Path,
    grade_dir: Path,
    grader_python: Path,
    timeout_s: float = 1800.0,
    pip_proxy: str = "",
    allow_pull: bool = True,
) -> dict[str, Any]:
    grade_dir.mkdir(parents=True, exist_ok=True)
    inst_file = grade_dir / "instance.json"
    inst_file.write_text(json.dumps(instance_row, ensure_ascii=False), encoding="utf-8")
    work = grade_dir / f"work-{uuid.uuid4().hex[:8]}"
    cmd = [
        str(grader_python),
        str(HERE / "graders" / "swe_verified_grade.py"),
        "--instance",
        str(inst_file),
        "--patch",
        str(patch_path.resolve()),
        "--work",
        str(work),
        "--out",
        str(grade_dir / "harness"),
        "--timeout",
        str(int(timeout_s)),
        "--run-id",
        f"mt2-{uuid.uuid4().hex[:8]}",
        *(["--pip-proxy", pip_proxy] if pip_proxy else []),
        *(["--allow-pull"] if allow_pull else []),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout_s + 900)
    (grade_dir / "grader.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    lines = [x for x in proc.stdout.splitlines() if x.startswith("{")]
    row = json.loads(lines[-1]) if lines else {"status": "error", "reward": None, "error": f"rc={proc.returncode}"}
    ok = row.get("status") == "ok" and row.get("reward") is not None
    return {
        "task_id": task_id,
        "graded_ok": ok,
        "score": float(row["reward"]) if ok else None,
        "resolved": bool(row.get("reward")) if ok else None,
        "grader": row,
        "grade_sec": round(time.time() - t0, 1),
    }


def aggregate_swe_verified(grades: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    valid = [g for g in grades if g.get("graded_ok") and g.get("score") is not None]
    scores = [float(g["score"]) for g in valid]
    return {
        "planned_tasks": planned,
        "graded_tasks": len(valid),
        "resolved": int(sum(scores)),
        "mean_score": (sum(scores) / len(scores) * 100.0) if scores else None,
        "bootstrap_95ci": bootstrap_ci(scores) if scores and len(scores) == planned else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", required=True, choices=["terminal_bench_2_1", "swe_pro_v2", "swe_verified"])
    ap.add_argument(
        "--data",
        "--dataset-path",
        dest="data",
        required=True,
        help="Dataset directory or file (TB2.1 tasks dir, SWE-Pro v2 dir, or SWE-Verified parquet/jsonl)",
    )
    ap.add_argument(
        "--raven-root",
        default=os.environ.get("RAVEN_ROOT", ""),
        required=not bool(os.environ.get("RAVEN_ROOT")),
        help="Path to Raven checkout (or set RAVEN_ROOT)",
    )
    ap.add_argument("--output-dir", required=True, help="Run output directory (resumable)")
    ap.add_argument("--execution-mode", choices=["docker", "local"], default="docker")
    ap.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default="miromind-ai/MiroThinker-2.0-preview")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--task-ids",
        default="",
        help="Optional comma-separated task IDs or @/path/to/tasks.txt (preserves explicit order)",
    )
    ap.add_argument("--only-generate", action="store_true")
    ap.add_argument("--only-grade", action="store_true")
    ap.add_argument("--regrade", action="store_true")
    args = ap.parse_args(argv)

    raven_root = Path(args.raven_root).expanduser().resolve()
    raven_venv_env = os.environ.get("RAVEN_VENV")
    raven_venv = Path(raven_venv_env).expanduser().resolve() if raven_venv_env else (raven_root / ".venv").resolve()
    raven_python = raven_venv / "bin" / "python" if (raven_venv / "bin" / "python").is_file() else Path(sys.executable)
    api_key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    dataset_path = Path(args.data).expanduser().resolve()
    if args.benchmark == "terminal_bench_2_1" and (dataset_path / "tasks").is_dir():
        dataset_path = dataset_path / "tasks"
    selected_ids = parse_task_ids_spec(args.task_ids)
    grader_proxy = os.environ.get("GRADER_PROXY") or os.environ.get("HTTPS_PROXY", "")
    grader_python = Path(os.environ.get("SWEBENCH_PYTHON", sys.executable))

    verified_rows: dict[str, dict[str, Any]] = {}
    if args.benchmark == "terminal_bench_2_1":
        tasks = load_terminal_bench_tasks(dataset_path, limit=args.limit, task_ids=selected_ids)
        grade_fn = (
            None
            if args.only_generate
            else lambda task, tdir, _gdir: grade_terminal_bench_task(task.task_id, tdir / "verifier")
        )
        agg_fn = aggregate_terminal_bench
    elif args.benchmark == "swe_pro_v2":
        tasks = load_swe_pro_v2_tasks(dataset_path, limit=args.limit, task_ids=selected_ids)
        agg_fn = aggregate_swe_pro_v2
    else:
        tasks, verified_rows = load_swe_verified_tasks(dataset_path, limit=args.limit, task_ids=selected_ids)
        agg_fn = aggregate_swe_verified

    out_dir = Path(args.output_dir).resolve()
    image_leases = TaskImageLeaseManager(
        tasks,
        enabled=TaskImageLeaseManager.should_enable(
            execution_mode=args.execution_mode,
            benchmark=args.benchmark,
            only_generate=args.only_generate,
        ),
        protected_images={
            egress_ctl.DEFAULT_IMAGE,
            os.environ.get(egress_ctl.IMAGE_ENV, ""),
            "mirothinker2-raven-work:latest",
        },
    )
    image_archives = os.environ.get("IMAGE_ARCHIVES", "")
    if args.benchmark == "swe_pro_v2":
        grade_fn = (
            None
            if args.only_generate
            else lambda task, tdir, gdir: grade_swe_pro_v2_task(
                task_id=task.task_id,
                task_dir_in_release=Path(task.meta["task_dir"]),
                patch_path=tdir / "workspace" / "deliverable_files" / "patch.diff",
                grade_dir=gdir,
                image=ensure_task_image(task, image_archives, image_leases=image_leases),
                grader_proxy=grader_proxy,
            )
        )
    elif args.benchmark == "swe_verified":
        grade_fn = (
            None
            if args.only_generate
            else lambda task, tdir, gdir: (
                ensure_task_image(task, image_archives, image_leases=image_leases),
                grade_swe_verified_task(
                    task_id=task.task_id,
                    instance_row=verified_rows[task.task_id],
                    patch_path=tdir / "workspace" / "deliverable_files" / "patch.diff",
                    grade_dir=gdir,
                    grader_python=grader_python,
                    pip_proxy=grader_proxy,
                ),
            )[1]
        )
    gen_fn = None
    if not args.only_grade:
        preflight_coding(
            benchmark=args.benchmark,
            execution_mode=args.execution_mode,
            raven_root=raven_root,
            dataset_path=dataset_path,
            run_dir=out_dir,
            tasks=tasks,
        )
        if args.execution_mode == "local":
            gen_fn = lambda task, tdir: run_coding_task_local(
                benchmark=args.benchmark,
                task=task,
                task_dir=tdir,
                raven_root=raven_root,
                raven_python=raven_python,
                args=args,
                api_key=api_key,
            )
        else:
            gen_fn = lambda task, tdir: run_coding_task_docker(
                benchmark=args.benchmark,
                task=task,
                task_dir=tdir,
                raven_root=raven_root,
                raven_venv=raven_venv,
                raven_python_dir=None,
                args=args,
                api_key=api_key,
                run_dir=out_dir,
                image_leases=image_leases,
            )

    default_max_attempts = 2 if args.benchmark == "terminal_bench_2_1" else 3
    max_attempts = max(1, int(os.environ.get("MT2_MAX_ATTEMPTS", str(default_max_attempts))))
    summary = run_batch(
        run_dir=out_dir,
        tasks=tasks,
        generate_fn=gen_fn,
        grade_fn=grade_fn,
        aggregate_fn=agg_fn,
        manifest_info={
            "domain": "coding",
            "benchmark": args.benchmark,
            "execution_mode": args.execution_mode,
            "raven_root": str(raven_root),
            "model": {"name": args.model, "api_base": args.api_base},
        },
        concurrency=args.concurrency,
        grade_concurrency=args.concurrency,
        max_attempts=max_attempts,
        only_generate=args.only_generate,
        only_grade=args.only_grade,
        regrade=args.regrade,
        pipeline_grade=True,
        on_task_complete=image_leases.release_task,
    )
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
