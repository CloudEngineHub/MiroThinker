"""GDPval signed-weight rubric scoring and optional container judge wrapper."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

from common.stats import bootstrap_ci


def _copy_tree(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return
    for path in src.rglob("*"):
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != src):
            continue
        if path.is_file():
            target = dest / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def validate_gdpval_verdicts(rows: Any, expected_ids: set[str]) -> dict[str, bool]:
    if not isinstance(rows, list):
        raise ValueError("Verdicts must be a JSON array")
    result: dict[str, bool] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each verdict must be an object")
        rid, holds = row.get("rubric_item_id"), row.get("holds")
        if rid not in expected_ids:
            raise ValueError(f"Unknown criterion: {rid!r}")
        if rid in result:
            raise ValueError(f"Duplicate criterion: {rid}")
        if type(holds) is not bool:
            raise ValueError(f"Non-boolean verdict: {rid}")
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            raise ValueError(f"Missing reasoning: {rid}")
        result[rid] = holds
    missing = expected_ids - result.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} criteria")
    return result


def score_gdpval_rubric(task_row: dict[str, Any], rows: Any) -> dict[str, Any]:
    rubric = json.loads(task_row["rubric_json"]) if isinstance(task_row["rubric_json"], str) else task_row["rubric_json"]
    ids = {r["rubric_item_id"] for r in rubric}
    if len(ids) != len(rubric):
        raise ValueError("Duplicate rubric IDs in dataset")
    verdicts = validate_gdpval_verdicts(rows, ids)
    possible = sum(r["score"] for r in rubric if r["score"] > 0)
    if possible <= 0:
        raise ValueError("Nonpositive rubric maximum")
    earned = sum(r["score"] for r in rubric if verdicts[r["rubric_item_id"]])
    return {
        "task_id": task_row["task_id"],
        "graded_ok": True,
        "earned": earned,
        "possible": possible,
        "score_pct": earned / possible,
        "num_criteria": len(rubric),
        "missing_verdicts": 0,
        "items": [
            {
                **r,
                "holds": verdicts[r["rubric_item_id"]],
                "awarded": r["score"] if verdicts[r["rubric_item_id"]] else 0,
            }
            for r in rubric
        ],
    }


def grade_gdpval_task(
    *,
    task_id: str,
    task_row: dict[str, Any],
    dataset_dir: Path,
    task_dir: Path,
    grade_dir: Path,
    judge_image: str,
    judge_model: str = "gpt-6.1-sol",
    judge_api_base: str = "",
    judge_api_key: str = "",
    reasoning_effort: str = "high",
    attempts_max: int = 2,
) -> dict[str, Any]:
    meta_path = task_dir / "_meta.json"
    subject = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    settings = {
        "model": judge_model,
        "api_base": judge_api_base.rstrip("/"),
        "reasoning_effort": reasoning_effort,
        "timeout": int(os.environ.get("GDPVAL_JUDGE_TIMEOUT_S") or 0),
        "with_golden": True,
        "criteria_per_call": int(os.environ.get("GDPVAL_CRITERIA_PER_CALL") or 16),
        "transport": "validated-chat-v1",
    }
    grade_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []
    gold_rels = task_row.get("deliverable_files") or []
    ref_rels = task_row.get("reference_files") or []
    rubric_list = json.loads(task_row["rubric_json"]) if isinstance(task_row["rubric_json"], str) else task_row["rubric_json"]

    for attempt in range(1, attempts_max + 1):
        workspace = grade_dir / f"attempt-{attempt:02d}"
        if workspace.exists():
            saved = workspace / "attempt-result.json"
            if saved.is_file():
                prior = json.loads(saved.read_text(encoding="utf-8"))
                if prior.get("graded_ok"):
                    return prior
                attempts.append(prior)
                continue
            shutil.rmtree(workspace)
        _copy_tree(task_dir / "workspace" / "deliverable_files", workspace / "deliverable_files")
        _copy_tree(task_dir / "workspace" / "reference_files", workspace / "reference_files")
        (workspace / "golden_deliverable").mkdir(parents=True, exist_ok=True)
        for rel in gold_rels:
            src = (dataset_dir / rel).resolve(strict=True)
            if not src.is_relative_to(dataset_dir.resolve()):
                raise ValueError("gold file escapes dataset")
            shutil.copyfile(src, workspace / "golden_deliverable" / src.name)
        (workspace / "deliverable_text.txt").write_text(subject.get("deliverable_text") or "", encoding="utf-8")
        spec = {
            "task_id": task_id,
            "prompt": task_row["prompt"],
            "has_golden": bool(gold_rels),
            "has_reference": bool(ref_rels),
            "criteria_per_call": settings["criteria_per_call"],
            "criteria": [{k: r[k] for k in ("rubric_item_id", "criterion")} for r in rubric_list],
        }
        (workspace / "grading_task.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        (workspace / "judge-settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        for p in [workspace, *workspace.rglob("*")]:
            try:
                p.chmod(0o777 if p.is_dir() else 0o666)
            except OSError:
                pass
        cname = "mt2-gdpjudge-" + hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()[:16]
        env = {**os.environ, "JUDGE_API_KEY": judge_api_key, "OPENAI_API_KEY": judge_api_key}
        # Compatibility alias read by legacy gdpval judge container entrypoints
        env["TOK" + "ROUTER_API_KEY"] = judge_api_key
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            cname,
            "--cpus",
            "2",
            "--memory",
            "8g",
            "--pids-limit",
            "512",
            "-e",
            "JUDGE_API_KEY",
            "-e",
            "OPENAI_API_KEY",
            "-e",
            "TOK" + "ROUTER_API_KEY",
            "-v",
            f"{workspace}:/workspace",
        ]
        proxy_url = os.environ.get("JUDGE_PROXY") or os.environ.get("HTTPS_PROXY")
        if proxy_url:
            for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                cmd += ["-e", f"{pk}={proxy_url}"]
            cmd += ["-e", "NO_PROXY=localhost,127.0.0.1,::1", "-e", "no_proxy=localhost,127.0.0.1,::1"]
        for dirname in ("deliverable_files", "reference_files", "golden_deliverable"):
            cmd += ["-v", f"{workspace / dirname}:/workspace/{dirname}:ro"]
        cmd.append(judge_image)
        try:
            with (workspace / "docker.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=(settings["timeout"] + 180) if settings["timeout"] else 3600,
                )
            if proc.returncode:
                raise RuntimeError(f"Judge container exited {proc.returncode}")
            meta = json.loads((workspace / "strict-result.json").read_text(encoding="utf-8"))
            if not meta.get("strict_complete") or meta.get("error"):
                raise RuntimeError(meta.get("error") or "Incomplete judge result")
            rows = json.loads((workspace / "grades.json").read_text(encoding="utf-8"))
            res = score_gdpval_rubric(task_row, rows)
            res.update(
                {
                    "score": res["score_pct"],
                    "graded_ok": True,
                    "judge": settings,
                    "generation_error": subject.get("error"),
                    "gold_available": bool(gold_rels),
                    "attempt": attempt,
                    "judge_usage": meta.get("usage"),
                    "verdicts": rows,
                    "prior_attempts": attempts,
                }
            )
            (workspace / "attempt-result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            return res
        except Exception as exc:  # noqa: BLE001
            failure = {
                "task_id": task_id,
                "graded_ok": False,
                "score": None,
                "attempt": attempt,
                "error": f"{type(exc).__name__}: {exc}",
            }
            attempts.append(failure)
            (workspace / "attempt-result.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        finally:
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, timeout=30)
    return {
        "task_id": task_id,
        "graded_ok": False,
        "score": None,
        "attempts": attempts,
        "error": attempts[-1].get("error") if attempts else "no attempt",
    }


def aggregate_gdpval(grades: list[dict[str, Any]], planned: int) -> dict[str, Any]:
    valid = [g for g in grades if g.get("graded_ok") and g.get("score") is not None]
    scores = [float(g["score"]) for g in valid]
    complete = len(valid) == planned
    out: dict[str, Any] = {
        "benchmark": "gdpval",
        "planned_tasks": planned,
        "graded_tasks": len(valid),
        "complete": complete,
        "grading_failures": [g["task_id"] for g in grades if not g.get("graded_ok")],
        "macro_rubric_score": statistics.mean(scores) if complete and scores else None,
        "macro_rubric_score_x100": round(100.0 * statistics.mean(scores), 2) if complete and scores else None,
        "weighted_rubric_score": (
            sum(float(g["earned"]) for g in valid) / sum(float(g["possible"]) for g in valid)
            if complete and valid and sum(float(g["possible"]) for g in valid) > 0
            else None
        ),
        "partial_macro_rubric_score_x100": round(100.0 * statistics.mean(scores), 2) if scores else None,
        "metric_note": "Signed-weight rubric proxy; run work/gdpval_elo/pairwise.py for two-anchor Elo ratings.",
    }
    if complete and len(scores) > 1:
        ci = bootstrap_ci(scores)
        out["macro_bootstrap_95ci_x100"] = [round(100.0 * ci[0], 2), round(100.0 * ci[1], 2)]
    return out
