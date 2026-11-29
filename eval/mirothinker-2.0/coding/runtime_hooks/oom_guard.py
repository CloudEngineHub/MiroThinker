"""Container OOM score helper keeping the agent process protected relative to spawned child commands."""

from __future__ import annotations

import json
import os
import time

KEEP = (
    "/opt/raven",
    "/opt/raven-code",
    "/var/lib/raven-home/",
    "/control/",
    "/tmp/.wrapper-",
    "/tmp/.harness-",
    "/tmp/.mt2-",
)
STATE = "/tmp/.rc-oom-guard.json"
SELF = os.getpid()


def cmd_argv(pid: int) -> list[str]:
    with open(f"/proc/{pid}/cmdline", "rb") as fh:
        parts = [p.decode(errors="replace") for p in fh.read().split(b"\0")]
    while parts and not parts[-1]:
        parts.pop()
    return parts


def is_protected_argv(argv: list[str]) -> bool:
    """Return True iff `argv` belongs to the Raven harness/launcher/agent or DockerBox wrapper."""
    if not argv:
        return False
    # Strip trailing prompt payload (`--task <msg>` on run.py or `-m <msg>` after `raven agent`)
    # so prompt text mentioning `/opt/raven` never shields a user-spawned child process, while
    # supporting both direct venv Python and explicit `ld-linux-x86-64.so.2 --library-path ...` launch.
    head: list[str] = []
    saw_raven_agent = False
    for idx, tok in enumerate(argv):
        if tok == "--task":
            break
        if tok == "-m":
            if argv[idx : idx + 3] == ["-m", "raven", "agent"]:
                saw_raven_agent = True
            elif saw_raven_agent or idx >= 2:
                break
        head.append(tok)
    if saw_raven_agent:
        return True
    return any(any(k in tok for k in KEEP) for tok in head)


def oom_kills() -> int | None:
    for path in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory/memory.oom_control"):
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    key, _, value = line.partition(" ")
                    if key == "oom_kill":
                        return int(value)
        except (OSError, ValueError):
            continue
    return None


def main() -> None:
    raised, started, last = set(), time.time(), 0.0
    seen_max: dict[int, int] = {}
    while True:
        protected: dict[int, int] = {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            if pid in (1, SELF):
                continue
            try:
                argv = cmd_argv(pid)
                if not argv:
                    continue
                path = f"/proc/{pid}/oom_score_adj"
                if is_protected_argv(argv):
                    with open(path, encoding="utf-8") as fh:
                        cur_adj = int(fh.read())
                    if cur_adj > 0:
                        with open(path, "w", encoding="utf-8") as fh:
                            fh.write("0")
                        cur_adj = 0
                    protected[pid] = cur_adj
                    seen_max[pid] = max(seen_max.get(pid, cur_adj), cur_adj)
                    continue
                with open(path, encoding="utf-8") as fh:
                    cur = int(fh.read())
                if cur < 1000:
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write("1000")
                    raised.add(pid)
            except (OSError, ValueError):
                continue
        now = time.time()
        if now - last >= 10:
            last = now
            row = {
                "started": started,
                "updated": now,
                "raised_total": len(raised),
                "oom_kill": oom_kills(),
                "raven_code_adj": {str(p): a for p, a in protected.items()},
                "raven_code_adj_max": {str(p): a for p, a in seen_max.items()},
            }
            tmp = STATE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(row, fh)
            os.replace(tmp, STATE)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
