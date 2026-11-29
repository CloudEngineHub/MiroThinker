#!/usr/bin/env python3
"""Run and grade Knowledge-Work benchmarks (GDPval, JobBench, Workspace-Bench Lite)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runner import EvalTask, run_batch, write_json  # noqa: E402
from common.unix_forwarder import UnixModelForwarder, resolve_shared_tmp_root  # noqa: E402
from work.graders.gdpval import aggregate_gdpval, grade_gdpval_task  # noqa: E402
from work.graders.jobbench import aggregate_jobbench, grade_jobbench_task  # noqa: E402

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"

WORKSPACE_ROLES = {
    "Product Manager": "chanpin",
    "AI Product Manager": "chanpin",
    "Backend Developer": "kaifa",
    "Researcher": "research",
    "Operations Manager": "yunying",
    "Logistics Manager": "houqin",
    "产品人员": "chanpin",
    "开发人员": "kaifa",
    "研究人员": "research",
    "运营人员": "yunying",
    "行政/后勤人员": "houqin",
}


def as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None or value == "":
        return []
    text = str(value)
    try:
        return list(json.loads(text))
    except ValueError:
        return list(ast.literal_eval(text))


def render_gdpval_prompt(task_text: str, ref_paths_in_container: list[str], max_steps: int = 250) -> str:
    tmpl = (PROMPTS / "gdpval_task_template.md").read_text(encoding="utf-8")
    if ref_paths_in_container:
        refs_block = "\n".join(f"- `{p}`" for p in ref_paths_in_container)
        tmpl = tmpl.replace("{if reference_files}\n", "").replace("\n{end}\n", "\n")
        tmpl = tmpl.replace("{reference_files}", refs_block)
    else:
        start = tmpl.index("{if reference_files}")
        end = tmpl.index("{end}") + len("{end}\n")
        tmpl = tmpl[:start] + tmpl[end:]
    return tmpl.replace("{max_steps}", str(max_steps)).replace("{task}", task_text)


def render_jobbench_prompt(
    workspace: str = "/workspace",
    reference_dir: str = "/workspace/task_folder",
    output_dir: str = "/workspace/deliverable_files",
) -> str:
    tmpl = (PROMPTS / "jobbench_task_template.md").read_text(encoding="utf-8")
    return (
        tmpl.replace("{reference_dir}", reference_dir)
        .replace("{output_dir}", output_dir)
        .replace("{workspace}", workspace)
    )


def render_workspace_bench_prompt(task_text: str) -> str:
    tmpl = (PROMPTS / "workspace_bench_task_template.md").read_text(encoding="utf-8")
    return tmpl.replace("{task}", task_text)


def preflight_work(*, execution_mode: str, docker_image: str, raven_root: str | None) -> None:
    if raven_root:
        cfg = Path(raven_root).expanduser().resolve() / "harnesses" / "mirothinker2" / "raven-work" / "config.eval.json"
        if not cfg.is_file():
            raise RuntimeError(
                f"Raven-Work harness config not found at {cfg}. "
                "Ensure RAVEN_ROOT points to EverMind-AI/Raven on branch feat/mirothinker2_harness."
            )
    if execution_mode != "docker":
        return
    resolve_shared_tmp_root(prefix="mt2w", sock_filename="model.sock")
    chk = subprocess.run(["docker", "image", "inspect", docker_image], capture_output=True, text=True, timeout=30)
    if chk.returncode != 0:
        raise RuntimeError(
            f"Work Docker image {docker_image!r} not found locally. Build it from eval/mirothinker-2.0/:\n"
            f"  docker build -f work/Dockerfile.raven-work -t {docker_image} ."
        )


def load_gdpval_tasks(
    dataset_dir: Path, max_steps: int = 250, limit: int | None = None
) -> tuple[list[EvalTask], dict[str, dict[str, Any]]]:
    import pyarrow.parquet as pq

    files = sorted((dataset_dir / "data").glob("*.parquet"))
    rows = [r for f in files for r in pq.read_table(f).to_pylist()]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    tasks: list[EvalTask] = []
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        refs = as_list(row.get("reference_files"))
        golds = as_list(row.get("deliverable_files"))
        norm_row = {**row, "reference_files": refs, "deliverable_files": golds}
        tid = str(row["task_id"])
        by_id[tid] = norm_row
        inputs = [(dataset_dir / rel).resolve() for rel in refs]
        container_refs = [f"/workspace/reference_files/{Path(rel).name}" for rel in refs]
        prompt = render_gdpval_prompt(row["prompt"], container_refs, max_steps=max_steps)
        tasks.append(
            EvalTask(
                task_id=tid,
                prompt=prompt,
                inputs=inputs,
                meta={"sector": row.get("sector", ""), "occupation": row.get("occupation", ""), "raw_prompt": row["prompt"]},
            )
        )
    return tasks, by_id


def load_jobbench_tasks(dataset_dir: Path, split: str = "main", limit: int | None = None) -> tuple[list[EvalTask], dict[str, Path]]:
    root = dataset_dir / split
    rels = sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in root.glob("*/task*/task_folder") if p.is_dir())
    if limit is not None and limit > 0:
        rels = rels[:limit]
    tasks: list[EvalTask] = []
    roots: dict[str, Path] = {}
    for rel in rels:
        troot = root / rel
        folder = troot / "task_folder"
        files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
        tid = f"{split}__{rel.replace('/', '__')}"
        roots[tid] = troot
        tasks.append(
            EvalTask(
                task_id=tid,
                prompt=render_jobbench_prompt(),
                inputs=files,
                meta={"split": split, "task": rel, "folder": str(folder)},
            )
        )
    return tasks, roots


def load_workspace_bench_tasks(
    dataset_dir: Path, workspaces_dir: Path | None = None, limit: int | None = None
) -> list[EvalTask]:
    meta_files = sorted(dataset_dir.glob("*/metadata.json"))
    if meta_files:
        if limit is not None and limit > 0:
            meta_files = meta_files[:limit]
        tasks: list[EvalTask] = []
        for mp in meta_files:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            tid = str(meta.get("id") or meta.get("absolute_id") or mp.parent.name)
            role = WORKSPACE_ROLES.get(meta.get("persona")) or WORKSPACE_ROLES.get(meta.get("file_system"))
            raw_ws: Path | None = None
            if role and workspaces_dir is not None:
                cand = workspaces_dir / f"{role}_raw"
                if not cand.is_dir():
                    raise FileNotFoundError(
                        f"Workspace-Bench persona directory {cand} not found; pass --workspaces-dir / "
                        "WORKSPACE_BENCH_WORKSPACES pointing to extracted *_raw directories"
                    )
                raw_ws = cand.resolve()
            overlays = [
                {
                    "src": str((mp.parent / str(item["stored_relpath"]).lstrip("/")).resolve()),
                    "dst": str(item["target_path"]).lstrip("/"),
                }
                for item in (meta.get("data_manifest") or [])
                if isinstance(item, dict) and isinstance(item.get("target_path"), str) and item.get("stored_relpath")
            ]
            tasks.append(
                EvalTask(
                    task_id=tid,
                    prompt=render_workspace_bench_prompt(str(meta["task"])),
                    meta={
                        "persona": meta.get("persona"),
                        "language": meta.get("language"),
                        "raw_workspace": str(raw_ws) if raw_ws else None,
                        "overlays": overlays,
                    },
                )
            )
        return tasks

    rows = json.loads((dataset_dir / "tasks.json").read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return [EvalTask(task_id=str(r["id"]), prompt=render_workspace_bench_prompt(r["prompt"])) for r in rows]


def stage_work_task(benchmark: str, task: EvalTask, task_dir: Path) -> Path:
    ws = task_dir / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "deliverable_files").mkdir(parents=True, exist_ok=True)
    if benchmark == "gdpval":
        refs = ws / "reference_files"
        refs.mkdir(parents=True, exist_ok=True)
        for src in task.inputs:
            shutil.copyfile(src, refs / src.name)
    elif benchmark == "jobbench":
        folder_root = Path(task.meta["folder"])
        refs = ws / "task_folder"
        refs.mkdir(parents=True, exist_ok=True)
        for src in task.inputs:
            rel = src.relative_to(folder_root)
            dst = refs / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    else:
        workdir = ws / "workdir"
        raw_ws = task.meta.get("raw_workspace") if task.meta else None
        if raw_ws and Path(raw_ws).is_dir():
            shutil.copytree(Path(raw_ws), workdir, symlinks=False, dirs_exist_ok=True)
        else:
            workdir.mkdir(parents=True, exist_ok=True)
        for ov in (task.meta or {}).get("overlays") or []:
            dst = workdir / ov["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ov["src"], dst)
        out_dir = workdir / "model_output"
        if out_dir.is_dir():
            shutil.rmtree(out_dir)
        elif out_dir.exists():
            out_dir.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in task.inputs:
            shutil.copyfile(src, workdir / src.name)
    return ws


def run_work_task(
    *,
    benchmark: str,
    task: EvalTask,
    task_dir: Path,
    args: argparse.Namespace,
    api_key: str,
) -> dict[str, Any]:
    ws = stage_work_task(benchmark, task, task_dir)
    control = task_dir / "control"
    if control.exists():
        shutil.rmtree(control)
    control.mkdir(parents=True, exist_ok=True)
    web_proxy = os.environ.get("WORK_WEB_PROXY") or os.environ.get("HTTPS_PROXY")

    if benchmark == "gdpval":
        offline = False
        sampling = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "max_tokens": 65536,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        spec = {
            "task_id": task.task_id,
            "prompt": (
                render_gdpval_prompt(
                    task.meta.get("raw_prompt") or task.prompt,
                    [f"{ws}/reference_files/{p.name}" for p in task.inputs],
                    max_steps=250,
                )
                if args.execution_mode == "local" and task.meta.get("raw_prompt")
                else task.prompt
            ),
            "model": args.model,
            "api_base": args.api_base,
            "sampling": sampling,
            "context_window": 262144,
            "max_steps": 250,
            "wall_timeout_s": 7200,
            "tools_enable": ["deliver_files"],
            "tools_disable": [],
            "use_deliver_files": True,
            "turn_notices": True,
            "turn_notice_from": 20,
            "turn_notice": (PROMPTS / "gdpval_turn_notice.md").read_text(encoding="utf-8"),
            "turn_notice_last": (PROMPTS / "gdpval_turn_notice_last.md").read_text(encoding="utf-8"),
            "persist_notices": True,
            "continue_message": "Please continue the task",
            "web_proxy": web_proxy,
        }
    elif benchmark == "jobbench":
        offline = False
        prompt_text = (
            render_jobbench_prompt(str(ws), str(ws / "task_folder"), str(ws / "deliverable_files"))
            if args.execution_mode == "local"
            else task.prompt
        )
        sampling = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 65536,
            "chat_template_kwargs": {"preserve_thinking": True},
        }
        spec = {
            "task_id": task.task_id,
            "prompt": prompt_text,
            "model": args.model,
            "api_base": args.api_base,
            "sampling": sampling,
            "context_window": 262144,
            "max_steps": 500,
            "wall_timeout_s": 7200,
            "tools_enable": [],
            "tools_disable": ["deliver_files"],
            "use_deliver_files": False,
            "turn_notices": True,
            "turn_notice_from": 20,
            "turn_notice": "You have {remaining} turns remaining to complete the task. Please continue.",
            "turn_notice_last": "This is the last turn. Please save all final deliverables in the output directory.",
            "persist_notices": False,
            "continue_message": None,
            "web_proxy": web_proxy,
        }
    else:
        offline = True
        sampling = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "max_tokens": 32768,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        spec = {
            "task_id": task.task_id,
            "prompt": task.prompt,
            "workdir": str(ws / "workdir") if args.execution_mode == "local" else "/workspace/workdir",
            "model": args.model,
            "api_base": args.api_base,
            "sampling": sampling,
            "context_window": 262144,
            "max_steps": 500,
            "wall_timeout_s": 14400,
            "tools_enable": [],
            "tools_disable": ["web_search", "web_fetch", "deliver_files"],
            "use_deliver_files": False,
            "turn_notices": False,
            "persist_notices": False,
            "continue_message": None,
            "web_proxy": None,
        }

    (control / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(HERE / "container_entry.py", control / "container_entry.py")

    if args.execution_mode == "local":
        raven_root = Path(args.raven_root).expanduser().resolve()
        raven_py = (
            os.environ.get("RAVEN_PYTHON")
            or (
                str(raven_root / ".venv" / "bin" / "python")
                if (raven_root / ".venv" / "bin" / "python").is_file()
                else sys.executable
            )
        )
        env = {
            **os.environ,
            "WORK_CONTROL_DIR": str(control),
            "WORK_WORKSPACE_DIR": str(ws),
            "RAVEN_ROOT": str(raven_root),
            "RAVEN_PYTHON": raven_py,
            "MODEL_API_KEY": api_key,
        }
        subprocess.run([raven_py, str(control / "container_entry.py")], check=False, env=env)
        return json.loads((control / "_entry_meta.json").read_text(encoding="utf-8"))

    for p in (ws, control):
        for item in [p, *p.rglob("*")]:
            try:
                item.chmod(0o777 if item.is_dir() else 0o666)
            except OSError:
                pass

    bridge = UnixModelForwarder.create(
        prefix="mt2w", upstream_api_base=args.api_base, api_key=api_key, sock_filename="model.sock"
    )
    try:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--cpus",
            "2",
            *([] if offline else ["--memory", "8g"]),
            "--pids-limit",
            "512",
            "-v",
            f"{ws}:/workspace",
            "-v",
            f"{control}:/control",
            "-v",
            f"{bridge.sock_dir}:/model_sock",
            "-e",
            "MODEL_UNIX_SOCKET=/model_sock/model.sock",
        ]
        if args.raven_root:
            cmd += ["-v", f"{Path(args.raven_root).resolve()}:/opt/raven:ro"]
        if offline:
            cmd += ["--network", "none"]
        else:
            for key in ("SERPER_API_KEY", "JINA_API_KEY"):
                if os.environ.get(key):
                    cmd += ["-e", f"{key}={os.environ[key]}"]
            if web_proxy:
                for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                    cmd += ["-e", f"{pvar}={web_proxy}"]
        cmd += [args.docker_image, "/opt/raven-venv/bin/python", "/control/container_entry.py"]
        wall_s = float(spec["wall_timeout_s"] or 7200)
        subprocess.run(cmd, check=False, timeout=wall_s + 180.0)
    finally:
        bridge.close()
    entry_meta = control / "_entry_meta.json"
    if entry_meta.is_file():
        return json.loads(entry_meta.read_text(encoding="utf-8"))
    return {"task_id": task.task_id, "error": "container exited before writing _entry_meta.json",
            "failure": {"category": "environment", "detail": "missing _entry_meta.json"}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", required=True, choices=["gdpval", "jobbench", "workspace_bench_lite"])
    ap.add_argument("--data", "--dataset-dir", dest="data", required=True, help="Root directory of the benchmark dataset")
    ap.add_argument("--output-dir", required=True, help="Run output directory (resumable)")
    ap.add_argument("--execution-mode", choices=["docker", "local"], default=os.environ.get("WORK_EXECUTION_MODE", "docker"))
    ap.add_argument("--docker-image", default=os.environ.get("WORK_DOCKER_IMAGE", "mirothinker2-raven-work:latest"))
    ap.add_argument("--raven-root", default=os.environ.get("RAVEN_ROOT"))
    ap.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default="miromind-ai/MiroThinker-2.0-preview")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only-generate", action="store_true")
    ap.add_argument("--only-grade", action="store_true")
    ap.add_argument("--regrade", action="store_true")
    ap.add_argument("--jobbench-judge-script", default=os.environ.get("JOBBENCH_JUDGE_SCRIPT"))
    ap.add_argument("--workspaces-dir", default=os.environ.get("WORKSPACE_BENCH_WORKSPACES"))
    args = ap.parse_args(argv)

    dataset_dir = Path(args.data).expanduser().resolve()
    api_key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
    judge_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
    judge_api_base = os.environ.get("JUDGE_API_BASE", "https://openrouter.ai/api/v1")
    judge_model = os.environ.get("JUDGE_MODEL", "x-ai/grok-4.3")

    jobbench_roots: dict[str, Path] = {}
    if args.benchmark == "gdpval":
        tasks, gdpval_rows = load_gdpval_tasks(dataset_dir, max_steps=250, limit=args.limit)
        gdpval_judge_image = os.environ.get("GDPVAL_JUDGE_IMAGE", "").strip()
        if gdpval_judge_image and not args.only_generate:
            only_gen = False
            gdp_judge_model = os.environ.get("JUDGE_MODEL", "gpt-6.1-sol")
            gdp_effort = os.environ.get("JUDGE_REASONING_EFFORT", "high")
            grade_fn = lambda task, tdir, gdir: grade_gdpval_task(
                task_id=task.task_id,
                task_row=gdpval_rows[task.task_id],
                dataset_dir=dataset_dir,
                task_dir=tdir,
                grade_dir=gdir,
                judge_image=gdpval_judge_image,
                judge_model=gdp_judge_model,
                judge_api_base=judge_api_base,
                judge_api_key=judge_key,
                reasoning_effort=gdp_effort,
            )
            agg_fn = aggregate_gdpval
        else:
            only_gen = True  # GDPval headline Elo is computed across a model pool via work/gdpval_elo/pairwise.py
            grade_fn = None
            agg_fn = lambda grades, planned: {"planned_tasks": planned, "note": "Run work/gdpval_elo/pairwise.py fit for Elo ratings"}
    elif args.benchmark == "jobbench":
        jb_data_dir = dataset_dir / "data" if (dataset_dir / "data" / "main").is_dir() else dataset_dir
        cand_scripts = [
            Path(args.jobbench_judge_script).expanduser() if args.jobbench_judge_script else None,
            jb_data_dir.parent / "eval" / "judge.py",
            jb_data_dir.parent / "code" / "job-bench-eval" / "eval" / "judge.py",
        ]
        judge_script = next((p for p in cand_scripts if p is not None and p.is_file()), None)
        tasks, jobbench_roots = load_jobbench_tasks(jb_data_dir, split="main", limit=args.limit)
        only_gen = args.only_generate or (judge_script is None and not args.only_grade)
        grade_fn = (
            None
            if only_gen
            else lambda task, tdir, gdir: grade_jobbench_task(
                task_id=task.task_id,
                task_root=jobbench_roots[task.task_id],
                deliverable_dir=tdir / "workspace" / "deliverable_files",
                grade_dir=gdir,
                judge_script=judge_script,
                judge_model=judge_model,
                judge_api_base=judge_api_base,
                judge_api_key=judge_key,
            )
        )
        agg_fn = aggregate_jobbench
    else:
        ws_dir = Path(args.workspaces_dir).expanduser().resolve() if args.workspaces_dir else None
        tasks = load_workspace_bench_tasks(dataset_dir, workspaces_dir=ws_dir, limit=args.limit)
        only_gen = True
        grade_fn = None
        agg_fn = lambda grades, planned: {"planned_tasks": planned}

    if not args.only_grade:
        preflight_work(
            execution_mode=args.execution_mode,
            docker_image=args.docker_image,
            raven_root=args.raven_root,
        )

    summary = run_batch(
        run_dir=Path(args.output_dir),
        tasks=tasks,
        generate_fn=(
            None
            if args.only_grade
            else lambda task, tdir: run_work_task(
                benchmark=args.benchmark, task=task, task_dir=tdir, args=args, api_key=api_key
            )
        ),
        grade_fn=grade_fn,
        aggregate_fn=agg_fn,
        manifest_info={
            "domain": "work",
            "benchmark": args.benchmark,
            "execution_mode": args.execution_mode,
            "model": {"name": args.model, "api_base": args.api_base},
        },
        concurrency=args.concurrency,
        only_generate=only_gen,
        only_grade=args.only_grade,
        regrade=args.regrade,
    )
    write_json(Path(args.output_dir) / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
