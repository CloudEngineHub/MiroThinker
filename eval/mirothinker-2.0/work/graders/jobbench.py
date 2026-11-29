"""JobBench strict block-level rubric scoring and official judge wrapper (Grok 4.3).

Follows the official Job-Bench/job-bench-eval (`eval/judge.py`) CLI and scoring rule:
- An empty ``deliverable_files`` directory scores ``0.0`` without calling the judge;
- Each rubric block earns its ``weight`` if and only if EVERY criterion in that block passes;
- Transient judge API/parse failures (``Failed after ...`` / ``Judge raised an exception``) are
  pruned and retried rubric-by-rubric across ``repair_rounds`` rather than silently scored as ``0``;
- Per-task score is ``round(earned / max_score, 4)``;
- Headline benchmark score is ``100 * mean(task_score)`` across all 65 Main tasks.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from coding.graders.swe_pro_v2 import DockerBox
from common.stats import bootstrap_ci

FAILED_MARKERS = ("Failed after", "Judge raised an exception")
_VERIFIED_PYTHONS: set[str] = set()
_CALC_RUNTIME_LOCK = threading.Lock()
_CALC_RUNTIME_READY = False


def _normalize_criteria(block: dict[str, Any]) -> list[str]:
    raw = block.get("criterion") if "criterion" in block else block.get("criteria", [])
    if isinstance(raw, str):
        return [raw]
    return list(raw or [])


def _is_failed_rubric_entry(jb: dict[str, Any]) -> bool:
    res = jb.get("result") if isinstance(jb.get("result"), dict) else jb
    reasoning = str(res.get("overall_reasoning") or "")
    return reasoning.startswith(FAILED_MARKERS)


def score_jobbench_blocks(rubric_blocks: list[dict[str, Any]], judged_blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute strict all-or-nothing block score from official `details.json` or flat block dicts."""
    max_score = sum(int(b.get("weight") or 0) for b in rubric_blocks)
    if max_score <= 0:
        raise ValueError("JobBench rubric max_score must be positive")
    if not isinstance(judged_blocks, list) or len(judged_blocks) != len(rubric_blocks):
        got = len(judged_blocks) if isinstance(judged_blocks, list) else type(judged_blocks).__name__
        raise ValueError(f"expected {len(rubric_blocks)} judged rubric blocks, got {got}")

    by_idx: dict[int, dict[str, Any]] = {}
    for pos, jb in enumerate(judged_blocks):
        if not isinstance(jb, dict):
            raise ValueError(f"rubric entry at position {pos} is not an object")
        idx = jb["index"] if type(jb.get("index")) is int else pos
        if not 0 <= idx < len(rubric_blocks) or idx in by_idx:
            raise ValueError(f"invalid or duplicate rubric index {idx}")
        by_idx[idx] = jb

    earned = 0
    details = []
    for idx, block in enumerate(rubric_blocks):
        weight = int(block.get("weight") or 0)
        jb = by_idx[idx]
        if _is_failed_rubric_entry(jb):
            res_obj = jb.get("result") if isinstance(jb.get("result"), dict) else jb
            raise ValueError(f"block {idx}: judge call failed ({str(res_obj.get('overall_reasoning'))[:160]})")

        # Official `eval/judge.py` nests verdicts under `jb["result"]`; flat dicts are also accepted.
        inner = jb["result"] if isinstance(jb.get("result"), dict) else jb
        crit_results = inner.get("criteria_results") or inner.get("criterion_results") or []
        expected_criteria = _normalize_criteria(block)

        if isinstance(inner.get("all_passed"), bool) and not crit_results:
            all_passed = inner["all_passed"]
        elif isinstance(inner.get("passed"), bool) and not crit_results and not expected_criteria:
            all_passed = inner["passed"]
        else:
            if not isinstance(crit_results, list) or len(crit_results) != len(expected_criteria) or not crit_results:
                raise ValueError(f"block {idx}: incomplete criteria verdicts ({len(crit_results)}/{len(expected_criteria)})")
            verdicts: list[bool] = []
            for c in crit_results:
                if not isinstance(c, dict):
                    raise ValueError(f"block {idx}: non-object criterion verdict")
                flag = c.get("passed") if "passed" in c else c.get("met")
                if type(flag) is not bool:
                    raise ValueError(f"block {idx}: non-boolean criterion verdict")
                verdicts.append(flag)
            all_passed = all(verdicts)
            if "passed" in inner and type(inner["passed"]) is bool and inner["passed"] != all_passed:
                raise ValueError(f"block {idx}: rubric passed={inner['passed']} conflicts with criteria={all_passed}")

        if all_passed:
            earned += weight
        details.append({"index": idx, "weight": weight, "all_passed": all_passed, "awarded": weight if all_passed else 0})

    task_score = round(earned / max_score, 4)
    return {
        "graded_ok": True,
        "score": task_score,
        "earned": earned,
        "max_score": max_score,
        "passed_rubrics": sum(1 for d in details if d["all_passed"]),
        "total_rubrics": len(details),
        "blocks": details,
    }


def _prune_failed_rubrics(details_file: Path, expected_blocks: list[dict[str, Any]]) -> bool:
    """Remove failed/malformed rubric entries from `details_file` so `judge.py` re-runs only those rubrics.

    Returns True if another `judge.py` pass is needed, or False if `details_file` already holds valid verdicts
    for every rubric block.
    """
    if not details_file.is_file():
        return True
    try:
        report = json.loads(details_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        details_file.unlink(missing_ok=True)
        return True
    if not isinstance(report, dict) or not isinstance(report.get("rubrics"), list):
        details_file.unlink(missing_ok=True)
        return True
    try:
        score_jobbench_blocks(expected_blocks, report["rubrics"])
        return False
    except ValueError:
        pass

    rubrics = report["rubrics"]
    counts = Counter(r.get("index") for r in rubrics if isinstance(r, dict) and type(r.get("index")) is int)
    kept: list[dict[str, Any]] = []
    for r in rubrics:
        if not isinstance(r, dict) or type(r.get("index")) is not int:
            continue
        idx = r["index"]
        if counts[idx] != 1 or not 0 <= idx < len(expected_blocks):
            continue
        try:
            score_jobbench_blocks([expected_blocks[idx]], [{**r, "index": 0}])
            kept.append(r)
        except ValueError:
            continue
    backup = details_file.with_name(f"{details_file.name}.retry.{time.time_ns()}")
    try:
        backup.write_text(details_file.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError:
        pass
    if kept:
        report["rubrics"] = kept
        details_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        details_file.unlink(missing_ok=True)
    return True


def _verify_host_judge_python(python_bin: str) -> None:
    if python_bin in _VERIFIED_PYTHONS:
        return
    probe = "import openai, openpyxl, mammoth, pdfplumber, pptx, nbformat"
    proc = subprocess.run([python_bin, "-c", probe], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(
            f"JobBench judge Python ({python_bin}) is missing required extractor/API packages "
            f"({proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else 'import failed'}).\n"
            "Install Work extras into your venv (`pip install -e '.[work]'`), set `JOBBENCH_JUDGE_PYTHON` to "
            "job-bench-eval's `.venv/bin/python`, or set `JOBBENCH_JUDGE_IMAGE` to a prebuilt judge image."
        )
    _VERIFIED_PYTHONS.add(python_bin)


def _ensure_calc_runtime_if_needed(python_bin: str, judge_script: Path, files: list[Path]) -> None:
    global _CALC_RUNTIME_READY
    if _CALC_RUNTIME_READY or os.environ.get("JOBBENCH_CALC_NATIVE") == "1":
        return
    if not any(f.suffix.lower() in (".xlsx", ".xls") for f in files):
        return
    eval_dir = judge_script.resolve().parent
    if not (eval_dir / "calc-runtime" / "Dockerfile").is_file():
        return
    with _CALC_RUNTIME_LOCK:
        if _CALC_RUNTIME_READY:
            return
        code = (
            f"import subprocess, sys; sys.path.insert(0, {str(eval_dir)!r}); "
            "from jobbench_eval.calc import image_name, setup_runtime; "
            "img = image_name(); "
            "rc = subprocess.run(['docker', 'image', 'inspect', img], capture_output=True).returncode; "
            "setup_runtime() if rc != 0 else None"
        )
        proc = subprocess.run([python_bin, "-c", code], capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to prepare JobBench LibreOffice calculation runtime via {eval_dir / 'setup_judge.sh'}: "
                f"{(proc.stderr or proc.stdout).strip()[-400:]}"
            )
        _CALC_RUNTIME_READY = True


def _open_permissions(root: Path) -> None:
    for p in [root, *root.rglob("*")]:
        try:
            p.chmod(0o777 if p.is_dir() else 0o666)
        except OSError:
            pass


def grade_jobbench_task(
    *,
    task_id: str,
    task_root: Path,
    deliverable_dir: Path,
    grade_dir: Path,
    judge_script: Path | None = None,
    judge_model: str = "x-ai/grok-4.3",
    judge_api_base: str = "https://openrouter.ai/api/v1",
    judge_api_key: str = "",
    judge_python: str | None = None,
    judge_image: str | None = None,
    max_workers: int = 8,
    repair_rounds: int = 2,
) -> dict[str, Any]:
    files = (
        [p for p in deliverable_dir.rglob("*") if p.is_file() and not p.is_symlink()]
        if deliverable_dir.is_dir()
        else []
    )
    if not files:
        return {"task_id": task_id, "graded_ok": True, "score": 0.0, "empty_output": True, "output_files": 0}

    rubrics_file = (task_root / "RUBRICS.json").resolve()
    rubric_doc = json.loads(rubrics_file.read_text(encoding="utf-8"))
    blocks = rubric_doc.get("rubrics") or rubric_doc.get("evaluation_rubrics") or []
    if not blocks:
        raise ValueError(f"JobBench task {task_id}: empty rubrics in {rubrics_file}")

    eval_dir = grade_dir / "eval_result"
    (eval_dir / "detail").mkdir(parents=True, exist_ok=True)
    details_file = eval_dir / "details.json"
    legacy_cached = eval_dir / "judge.json"
    if not details_file.is_file() and legacy_cached.is_file():
        details_file = legacy_cached

    effective_image = (judge_image or os.environ.get("JOBBENCH_JUDGE_IMAGE") or "").strip()
    effective_py = (judge_python or os.environ.get("JOBBENCH_JUDGE_PYTHON") or sys.executable).strip()
    runs_rc: list[int | None] = []

    try:
        for attempt in range(1 + max(0, int(repair_rounds))):
            if not _prune_failed_rubrics(details_file, blocks):
                break
            if not judge_script or not judge_script.is_file():
                raise RuntimeError(
                    "JobBench grading requires JOBBENCH_JUDGE_SCRIPT / --jobbench-judge-script pointing to "
                    "job-bench-eval/eval/judge.py"
                )
            if not judge_api_key:
                raise RuntimeError(
                    "JobBench grading requires JUDGE_API_KEY or OPENROUTER_API_KEY to be set in the environment"
                )
            if effective_image:
                scratch = grade_dir / "tmp"
                scratch.mkdir(parents=True, exist_ok=True)
                _open_permissions(grade_dir)
                repo_root = judge_script.resolve().parents[1]
                cname = f"mt2-jbjudge-{hashlib.sha256(f'{grade_dir.resolve()}-{attempt}'.encode()).hexdigest()[:12]}"
                proxy_url = os.environ.get("JUDGE_PROXY") or os.environ.get("HTTPS_PROXY") or ""
                c_env = {
                    "JOBBENCH_CALC_NATIVE": "1",
                    "JUDGE_API_KEY": judge_api_key,
                    "OPENROUTER_API_KEY": judge_api_key,
                    "OPENAI_API_KEY": judge_api_key,
                    "JUDGE_API_BASE": judge_api_base,
                    "OPENAI_BASE_URL": judge_api_base,
                }
                if proxy_url:
                    for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                        c_env[pk] = proxy_url
                    c_env["NO_PROXY"] = c_env["no_proxy"] = "localhost,127.0.0.1,::1"
                run_args = [
                    "run",
                    "-d",
                    "--name",
                    cname,
                    "--cpus",
                    "2",
                    "--memory",
                    "4g",
                    "-v",
                    f"{repo_root}:/opt/job-bench-eval:ro",
                    "-v",
                    f"{deliverable_dir.resolve()}:/jb/output:ro",
                    "-v",
                    f"{rubrics_file}:/jb/RUBRICS.json:ro",
                    "-v",
                    f"{eval_dir.resolve()}:/jb/eval_result",
                    "-v",
                    f"{scratch.resolve()}:/tmp",
                    *(sum((["-e", f"{k}={v}"] for k, v in c_env.items()), [])),
                    "--entrypoint",
                    "/bin/sleep",
                    effective_image,
                    "3600",
                ]
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
                subprocess.run(["docker", *run_args], check=True, capture_output=True, text=True, timeout=120)
                box = DockerBox(cname)
                try:
                    in_cmd = [
                        "--output-dir",
                        "/jb/output",
                        "--rubrics-file",
                        "/jb/RUBRICS.json",
                        "--details-file",
                        f"/jb/eval_result/{details_file.name}",
                        "--judge-model",
                        judge_model,
                        "--api-base",
                        judge_api_base,
                        "--max-workers",
                        str(max_workers),
                        "--max-retries",
                        "3",
                        "--timeout-per-rubric",
                        "300",
                        "--detail-log-dir",
                        "/jb/eval_result/detail",
                        "--detail-log-prefix",
                        task_id,
                    ]
                    script = (
                        "PY=$( [ -x /opt/jobbench-venv/bin/python ] && echo /opt/jobbench-venv/bin/python || command -v python3 )\n"
                        f'exec "$PY" /opt/job-bench-eval/eval/judge.py {shlex.join(in_cmd)}\n'
                    )
                    rc, log_out = box.run(script, timeout_s=1800, user="0")
                    (eval_dir / "judge.log").write_text(log_out, encoding="utf-8")
                    runs_rc.append(rc)
                finally:
                    box.remove()
            else:
                _verify_host_judge_python(effective_py)
                _ensure_calc_runtime_if_needed(effective_py, judge_script, files)
                env = {
                    **os.environ,
                    "JUDGE_API_KEY": judge_api_key,
                    "OPENROUTER_API_KEY": judge_api_key,
                    "OPENAI_API_KEY": judge_api_key,
                    "JUDGE_API_BASE": judge_api_base,
                    "OPENAI_BASE_URL": judge_api_base,
                }
                proxy_url = os.environ.get("JUDGE_PROXY") or os.environ.get("HTTPS_PROXY")
                if proxy_url:
                    for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                        env[pk] = proxy_url
                cmd = [
                    effective_py,
                    str(judge_script),
                    "--output-dir",
                    str(deliverable_dir),
                    "--rubrics-file",
                    str(rubrics_file),
                    "--details-file",
                    str(details_file),
                    "--judge-model",
                    judge_model,
                    "--api-base",
                    judge_api_base,
                    "--max-workers",
                    str(max_workers),
                    "--max-retries",
                    "3",
                    "--timeout-per-rubric",
                    "300",
                    "--detail-log-dir",
                    str(eval_dir / "detail"),
                    "--detail-log-prefix",
                    task_id,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
                (eval_dir / "judge.log").write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
                runs_rc.append(proc.returncode)
                if proc.returncode != 0 and not details_file.is_file():
                    raise RuntimeError(
                        f"judge.py exited {proc.returncode}: {((proc.stderr or proc.stdout).strip())[-500:]}"
                    )

        if not details_file.is_file():
            return {
                "task_id": task_id,
                "graded_ok": False,
                "score": None,
                "output_files": len(files),
                "judge_runs": runs_rc,
                "error": f"judge exited {runs_rc} without writing {details_file.name}",
            }
        raw = json.loads(details_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "score" in raw and isinstance(raw.get("earned"), (int, float)):
            task_score = round(float(raw["earned"]) / float(raw["max_score"]), 4)
            return {"task_id": task_id, "graded_ok": True, "score": task_score, "output_files": len(files), **raw}
        if isinstance(raw, dict) and raw.get("error") and not raw.get("rubrics"):
            return {
                "task_id": task_id,
                "graded_ok": False,
                "score": None,
                "output_files": len(files),
                "judge_runs": runs_rc,
                "error": f"{raw.get('error_type', 'judge_error')}: {raw['error']}",
            }
        judged_blocks = raw.get("rubrics") if isinstance(raw, dict) else raw
        scored = score_jobbench_blocks(blocks, judged_blocks)
        (eval_dir / "reward.json").write_text(json.dumps({"reward": scored["score"]}, indent=2) + "\n", encoding="utf-8")
        return {"task_id": task_id, "output_files": len(files), "judge_runs": runs_rc, **scored}
    except Exception as exc:  # noqa: BLE001
        return {
            "task_id": task_id,
            "graded_ok": False,
            "score": None,
            "output_files": len(files),
            "judge_runs": runs_rc,
            "error": f"{type(exc).__name__}: {str(exc)[:600]}",
        }


def aggregate_jobbench(grades: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    valid = [g for g in grades if g.get("graded_ok") and g.get("score") is not None]
    scores = [float(g["score"]) for g in valid]
    complete = len(valid) == planned
    mean_val = sum(scores) / len(scores) if scores else None
    out: dict[str, Any] = {
        "benchmark": "jobbench",
        "planned_tasks": planned,
        "graded_tasks": len(valid),
        "complete": complete,
        "grading_failures": [g["task_id"] for g in grades if not g.get("graded_ok")],
        "mean_score": mean_val if complete else None,
        "score_x100": round(100.0 * mean_val, 2) if complete and mean_val is not None else None,
        "score_x100_exact": round(100.0 * mean_val, 4) if complete and mean_val is not None else None,
        "partial_score_x100": round(100.0 * mean_val, 2) if mean_val is not None else None,
        "empty_outputs": sum(1 for g in valid if g.get("empty_output")),
    }
    if complete and len(scores) > 1:
        ci = bootstrap_ci(scores)
        out["bootstrap_95ci_x100"] = [round(100.0 * ci[0], 2), round(100.0 * ci[1], 2)]
    return out
