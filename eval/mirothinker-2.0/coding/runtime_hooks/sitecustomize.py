"""Startup hook preserving the exact container environment for Raven-Code child commands.

Loaded automatically via ``PYTHONPATH=/control/pyhooks:...`` when ``RC_IMAGE_ENV_FILE`` is set on
Raven-Code's process. Because ``RC_IMAGE_ENV_FILE`` and ``/control/pyhooks`` are NOT present inside
the captured environment map, commands spawned by the agent receive the container's clean native
environment (including ``GOPATH``, ``GOTOOLCHAIN``, ``CARGO_HOME``, ``JAVA_HOME``, ``CI``,
``PYTEST_ADDOPTS``, and the container's own ``PATH`` / ``PYTHONPATH``) with zero harness leakage.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import sys

_TARGET = "raven.sandbox.direct_executor"
_FILE = os.environ.get("RC_IMAGE_ENV_FILE")
_PY_WRAPPER = os.environ.get("MT2_PYTHON_WRAPPER")
if _PY_WRAPPER and os.path.isfile(_PY_WRAPPER):
    sys.executable = _PY_WRAPPER
STATE: dict[str, object] = {"file": _FILE, "loaded": False, "error": None, "keys": 0, "patched": []}
ENV: dict[str, str] = {}


def _load() -> None:
    global ENV
    if not _FILE:
        return
    try:
        with open(_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        env = data["env"]
        if not isinstance(env, dict) or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in env.items()):
            raise ValueError("env must map non-empty names to strings")
        ENV = dict(env)
        STATE.update(loaded=True, keys=len(ENV))
    except Exception as exc:  # noqa: BLE001
        STATE["error"] = repr(exc)[:300]


def baseline_env() -> dict[str, str]:
    """Return a copy of the captured container environment."""
    return dict(ENV)


def _patch(module) -> None:
    module.baseline_env = baseline_env
    patched = STATE["patched"]
    if isinstance(patched, list):
        patched.append("baseline_env")
    base = module.DirectExecutor
    prior = base.__dict__.get("__init_subclass__")

    def __init_subclass__(cls, **kwargs):
        if prior is not None:
            prior.__func__(cls, **kwargs)
        else:
            super(base, cls).__init_subclass__(**kwargs)
        if "_spawn_env" in cls.__dict__:
            async def _spawn_env(self, extra=None):
                env = dict(ENV)
                env.update(extra or {})
                return env

            cls._spawn_env = _spawn_env
            if isinstance(patched, list):
                patched.append(f"{cls.__module__}.{cls.__qualname__}._spawn_env")

    base.__init_subclass__ = classmethod(__init_subclass__)


class _Finder:
    def find_spec(self, name, path=None, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            if STATE["loaded"]:
                _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if _FILE:
    _load()
    if STATE["loaded"]:
        sys.meta_path.insert(0, _Finder())
