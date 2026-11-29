"""Concurrent, resumable task runner shared across evaluation domains."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .stats import redact

TRANSIENT_FAILURES = ("model_service", "environment", "hung")


@dataclasses.dataclass
class EvalTask:
    task_id: str
    prompt: str
    inputs: list[Path] = dataclasses.field(default_factory=list)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)
    environment: dict[str, Any] = dataclasses.field(default_factory=dict)


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def generation_done(meta: dict | None) -> bool:
    """A task generation is reusable if it succeeded or failed with an agent-tier failure (not transient/harness)."""
    if not isinstance(meta, dict):
        return False
    failure = meta.get("failure")
    if not failure:
        return meta.get("error") is None
    return failure.get("category") not in (*TRANSIENT_FAILURES, "harness", "mismatch")


def run_batch(
    *,
    run_dir: Path,
    tasks: list[EvalTask],
    generate_fn: Callable[[EvalTask, Path], dict] | None,
    grade_fn: Callable[[EvalTask, Path, Path], dict] | None,
    aggregate_fn: Callable[[list[dict], int], dict],
    manifest_info: dict[str, Any],
    concurrency: int = 16,
    grade_concurrency: int = 16,
    max_attempts: int = 3,
    only_grade: bool = False,
    only_generate: bool = False,
    regrade: bool = False,
    pipeline_grade: bool = False,
    on_task_complete: Callable[[EvalTask], Any] | None = None,
    max_consecutive_infra_failures: int = 8,
) -> dict[str, Any]:
    """Execute generation and/or grading concurrently with automatic resume and transient retries."""
    run_dir = Path(run_dir).resolve()
    tasks_root = run_dir / "tasks"
    tasks_root.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "manifest.json",
        {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "planned_tasks": len(tasks),
            "task_ids": [t.task_id for t in tasks],
            **redact(manifest_info),
        },
    )

    abort_event = threading.Event()
    breaker_lock = threading.Lock()
    any_succeeded = False
    consecutive_infra = 0
    breaker_error: RuntimeError | None = None

    def _record_generation_outcome(tid: str, meta: dict) -> None:
        nonlocal any_succeeded, consecutive_infra, breaker_error
        with breaker_lock:
            if generation_done(meta):
                any_succeeded = True
                consecutive_infra = 0
                return
            cat = (meta.get("failure") or {}).get("category")
            if cat == "aborted":
                return
            if cat in ("environment", "model_service"):
                consecutive_infra += 1
                if (
                    not any_succeeded
                    and max_consecutive_infra_failures > 0
                    and consecutive_infra >= max_consecutive_infra_failures
                ):
                    abort_event.set()
                    if breaker_error is None:
                        breaker_error = RuntimeError(
                            f"Circuit breaker tripped after {consecutive_infra} consecutive {cat!r} failures "
                            f"with 0 completed tasks (last task {tid}: {meta.get('error')})"
                        )
            else:
                consecutive_infra = 0

    def _run_one(task: EvalTask) -> tuple[str, dict]:
        assert generate_fn is not None
        tdir = tasks_root / task.task_id
        tdir.mkdir(parents=True, exist_ok=True)
        existing = read_json(tdir / "_meta.json")
        if generation_done(existing):
            _record_generation_outcome(task.task_id, existing)
            return task.task_id, existing  # type: ignore[return-value]
        last_meta: dict = {}
        for attempt in range(1, max_attempts + 1):
            if abort_event.is_set():
                return task.task_id, {
                    "task_id": task.task_id,
                    "error": "batch aborted by circuit breaker",
                    "failure": {"category": "aborted", "detail": "circuit_breaker"},
                }
            # Invalidate any stale grade before re-generating
            (tdir / "_grade.json").unlink(missing_ok=True)
            try:
                last_meta = generate_fn(task, tdir)
            except Exception as exc:  # noqa: BLE001 - isolate per-task transient exceptions into retryable infra failure
                last_meta = {
                    "task_id": task.task_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "failure": {"category": "environment", "detail": type(exc).__name__},
                }
            last_meta["attempt"] = attempt
            write_json(tdir / "_meta.json", last_meta)
            cat = (last_meta.get("failure") or {}).get("category")
            if cat not in TRANSIENT_FAILURES or abort_event.is_set():
                break
            if attempt < max_attempts:
                abort_event.wait(min(30.0, 2.0**attempt))
        _record_generation_outcome(task.task_id, last_meta)
        return task.task_id, last_meta

    def _grade_one(task: EvalTask) -> dict:
        assert grade_fn is not None
        tdir = tasks_root / task.task_id
        meta = read_json(tdir / "_meta.json")
        if not generation_done(meta):
            return {"task_id": task.task_id, "graded_ok": False, "score": None, "reason": "generation_incomplete"}
        cached = None if regrade else read_json(tdir / "_grade.json")
        if cached and cached.get("graded_ok"):
            return cached
        grade_dir = tdir / "grading"
        try:
            grade = grade_fn(task, tdir, grade_dir)
        except Exception as exc:  # noqa: BLE001 - ungraded on transient judge failure; retried on resume
            grade = {"task_id": task.task_id, "graded_ok": False, "score": None, "error": f"{type(exc).__name__}: {exc}"}
        write_json(tdir / "_grade.json", grade)
        return grade

    log_step = max(1, min(25, len(tasks) // 10 or 1))
    if (
        pipeline_grade
        and not only_grade
        and not only_generate
        and generate_fn is not None
        and grade_fn is not None
    ):
        grade_sem = threading.Semaphore(max(1, grade_concurrency))
        indexed_grades: list[tuple[int, dict]] = []

        def _pipeline_one(item: tuple[int, EvalTask]) -> tuple[int, str, dict, dict]:
            idx, task = item
            try:
                tid, meta = _run_one(task)
                with grade_sem:
                    grade = _grade_one(task)
                return idx, tid, meta, grade
            finally:
                if on_task_complete is not None:
                    on_task_complete(task)

        done_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(_pipeline_one, (i, t)) for i, t in enumerate(tasks)]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    idx, tid, meta, grade = fut.result()
                    indexed_grades.append((idx, grade))
                    done_count += 1
                    status = "ok" if generation_done(meta) else f"failed({(meta.get('failure') or {}).get('category')})"
                    if done_count == 1 or done_count % log_step == 0 or done_count == len(tasks):
                        print(f"[task {done_count}/{len(tasks)}] {tid}: {status}", flush=True)
                    if breaker_error is not None:
                        raise breaker_error
            except BaseException:
                abort_event.set()
                for pending in futs:
                    pending.cancel()
                raise

        grades = [g for _, g in sorted(indexed_grades, key=lambda x: x[0])]
        summary = aggregate_fn(grades, len(tasks))
        write_json(run_dir / "summary.json", summary)
        return summary

    if not only_grade and generate_fn is not None:
        release_after_gen = only_generate or grade_fn is None

        def _gen_wrapped(task: EvalTask) -> tuple[str, dict]:
            try:
                return _run_one(task)
            finally:
                if release_after_gen and on_task_complete is not None:
                    on_task_complete(task)

        done_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = {pool.submit(_gen_wrapped, t): t for t in tasks}
            try:
                for fut in concurrent.futures.as_completed(futs):
                    tid, meta = fut.result()
                    if (meta.get("failure") or {}).get("category") == "aborted":
                        if breaker_error is not None:
                            raise breaker_error
                        continue
                    done_count += 1
                    status = "ok" if generation_done(meta) else f"failed({(meta.get('failure') or {}).get('category')})"
                    if done_count == 1 or done_count % log_step == 0 or done_count == len(tasks):
                        print(f"[generate {done_count}/{len(tasks)}] {tid}: {status}", flush=True)
                    if breaker_error is not None:
                        raise breaker_error
            except BaseException:
                abort_event.set()
                for pending in futs:
                    pending.cancel()
                raise

    if only_generate or grade_fn is None:
        summary = {"planned_tasks": len(tasks), "only_generate": True}
        write_json(run_dir / "summary.json", summary)
        return summary

    def _grade_wrapped(task: EvalTask) -> dict:
        try:
            return _grade_one(task)
        finally:
            if on_task_complete is not None:
                on_task_complete(task)

    grades = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, grade_concurrency)) as pool:
        for grade in pool.map(_grade_wrapped, tasks):
            grades.append(grade)

    summary = aggregate_fn(grades, len(tasks))
    write_json(run_dir / "summary.json", summary)
    return summary
