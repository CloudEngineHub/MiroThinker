"""Host-side Unix-domain HTTP forwarder shared across containerized runners (`coding` and `work`).

Enforces two system invariants across all container evaluations:
1. Per-attempt isolation: every container attempt receives a fresh random socket directory
   (`<root>/<prefix>-<pid>-<rand8>/`), independent of `task_id` prefixes or concurrency.
2. POSIX `AF_UNIX` `sun_path` bound: `len(os.fsencode(socket_path)) <= SUN_PATH_LIMIT` (100 bytes,
   within both Linux 108B and BSD/macOS 104B limits), falling back to `/var/tmp` with a warning
   when `MT2_DOCKER_SHARED_TMP` is too long.
"""

from __future__ import annotations

import http.server
import json
import os
import secrets
import shutil
import socketserver
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SUN_PATH_LIMIT = 100
SHARED_TMP_ENV = "MT2_DOCKER_SHARED_TMP"
DEFAULT_SHARED_TMP = "/var/tmp"
_WARNED_ROOTS: set[str] = set()
_WARN_LOCK = threading.Lock()


def resolve_shared_tmp_root(
    prefix: str = "mt2",
    sock_filename: str = "m.sock",
    max_sun_bytes: int = SUN_PATH_LIMIT,
) -> Path:
    """Resolve the host directory for per-attempt Unix sockets while enforcing `SUN_PATH_LIMIT`."""
    raw = os.environ.get(SHARED_TMP_ENV, DEFAULT_SHARED_TMP)
    cand_root = Path(raw).expanduser().resolve()
    probe = cand_root / f"{prefix}-{os.getpid()}-{'0' * 8}" / sock_filename
    if len(os.fsencode(probe)) > max_sun_bytes:
        fallback = Path(DEFAULT_SHARED_TMP)
        fallback_probe = fallback / f"{prefix}-{os.getpid()}-{'0' * 8}" / sock_filename
        if len(os.fsencode(fallback_probe)) > max_sun_bytes:
            raise ValueError(f"AF_UNIX socket path exceeds {max_sun_bytes}B even under {fallback}: {fallback_probe}")
        with _WARN_LOCK:
            if str(cand_root) not in _WARNED_ROOTS:
                _WARNED_ROOTS.add(str(cand_root))
                print(
                    f"[warn] {SHARED_TMP_ENV}={raw!r} produces AF_UNIX socket paths > {max_sun_bytes}B "
                    f"({probe}); falling back to {fallback}",
                    file=sys.stderr,
                )
        return fallback
    return cand_root


def allocate_socket_path(
    prefix: str = "mt2",
    sock_filename: str = "m.sock",
    max_sun_bytes: int = SUN_PATH_LIMIT,
) -> Path:
    """Allocate a fresh, unique per-attempt `<sock_dir>/<sock_filename>` path within `SUN_PATH_LIMIT`."""
    root = resolve_shared_tmp_root(prefix=prefix, sock_filename=sock_filename, max_sun_bytes=max_sun_bytes)
    sock_path = root / f"{prefix}-{os.getpid()}-{secrets.token_hex(4)}" / sock_filename
    if len(os.fsencode(sock_path)) > max_sun_bytes:
        raise ValueError(f"AF_UNIX socket path exceeds {max_sun_bytes}B: {sock_path}")
    return sock_path


class UnixModelForwarder:
    """Host Unix-domain HTTP server forwarding isolated container requests to `--api-base`."""

    def __init__(self, socket_path: Path, upstream_api_base: str, api_key: str):
        if len(os.fsencode(socket_path)) > SUN_PATH_LIMIT:
            raise ValueError(
                f"AF_UNIX socket path exceeds {SUN_PATH_LIMIT}B ({len(os.fsencode(socket_path))}B): {socket_path}"
            )
        self.socket_path = socket_path
        self.sock_dir = socket_path.parent
        self.upstream = upstream_api_base.rstrip("/")
        self.api_key = api_key
        self.sock_dir.mkdir(parents=True, exist_ok=True)
        socket_path.unlink(missing_ok=True)
        owner = self

        class ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                self._forward()

            def do_POST(self) -> None:
                self._forward()

            def _forward(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length) if length else None
                rel = self.path[3:] if self.path.startswith("/v1") else self.path
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "content-length", "authorization", "connection", "accept-encoding")
                }
                if owner.api_key:
                    headers["Authorization"] = "Bearer " + owner.api_key
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                req = urllib.request.Request(owner.upstream + rel, data=body, headers=headers, method=self.command)
                try:
                    resp = opener.open(req, timeout=3600)
                except urllib.error.HTTPError as exc:
                    resp = exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    payload = json.dumps(
                        {"error": {"message": str(exc), "type": "upstream_connection_error"}}
                    ).encode("utf-8")
                    try:
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except OSError:
                        pass
                    self.close_connection = True
                    return

                try:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    with resp:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True

        self.server = ThreadingUnixServer(str(socket_path), Handler)
        os.chmod(socket_path, 0o666)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @classmethod
    def create(
        cls,
        *,
        prefix: str,
        upstream_api_base: str,
        api_key: str,
        sock_filename: str = "m.sock",
    ) -> "UnixModelForwarder":
        sock_path = allocate_socket_path(prefix=prefix, sock_filename=sock_filename)
        fwd = cls(sock_path, upstream_api_base, api_key)
        fwd.start()
        return fwd

    def start(self) -> None:
        self.thread.start()

    def close(self, remove_dir: bool = True) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.socket_path.unlink(missing_ok=True)
        if remove_dir:
            shutil.rmtree(self.sock_dir, ignore_errors=True)
