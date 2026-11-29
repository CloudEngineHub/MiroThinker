#!/usr/bin/env python3
"""Unified evaluation entry point for MiroThinker-2.0 preview across all 16 benchmarks."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (domain, summary)
BENCHMARK_REGISTRY: dict[str, tuple[str, str]] = {
    # Coding
    "terminal_bench_2_1": ("coding", "Terminal-Bench 2.1 (89 tasks, avg@5)"),
    "swe_pro_v2": ("coding", "SWE-bench Pro v2.0.0 (642 tasks, avg@3)"),
    "swe_verified": ("coding", "SWE-bench Verified (500 tasks, avg@3)"),
    # Work
    "gdpval": ("work", "GDPval gold subset (220 tasks, avg@1)"),
    "jobbench": ("work", "JobBench main split (65 tasks, avg@1)"),
    "workspace_bench_lite": ("work", "Workspace-Bench Lite (100 tasks, avg@1)"),
    # Deep Research
    "browsecomp": ("deep_research", "BrowseComp full (1,266 tasks, avg@1)"),
    "browsecomp_zh": ("deep_research", "BrowseComp-ZH full (289 tasks, avg@3)"),
    "xbench_deepsearch": ("deep_research", "xBench-DeepSearch 2510 (100 tasks, avg@3)"),
    "hle": ("deep_research", "HLE text-only (2,158 tasks, avg@1)"),
    # General
    "aime2026": ("general", "AIME 2026 (30 tasks, avg@8)"),
    "hmmt_feb2026": ("general", "HMMT February 2026 (33 tasks, avg@8)"),
    "gpqa_diamond": ("general", "GPQA Diamond (198 tasks, avg@4)"),
    "ifbench": ("general", "IFBench full (294 tasks, avg@4)"),
    "aa_lcr": ("general", "AA-LCR v1.1 (100 tasks, avg@4)"),
    "mmlu_pro": ("general", "MMLU-Pro full (12,032 tasks, avg@1)"),
}

PROTOCOL_RUNS: dict[str, int] = {
    "terminal_bench_2_1": 5,
    "swe_pro_v2": 3,
    "swe_verified": 3,
    "gdpval": 1,
    "jobbench": 1,
    "workspace_bench_lite": 1,
    "browsecomp": 1,
    "browsecomp_zh": 3,
    "xbench_deepsearch": 3,
    "hle": 1,
    "aime2026": 8,
    "hmmt_feb2026": 8,
    "gpqa_diamond": 4,
    "ifbench": 4,
    "aa_lcr": 4,
    "mmlu_pro": 1,
}

ALIASES: dict[str, str] = {
    "terminal_bench": "terminal_bench_2_1",
    "tb21": "terminal_bench_2_1",
    "swebench_pro": "swe_pro_v2",
    "swe_bench_pro": "swe_pro_v2",
    "swebench_verified": "swe_verified",
    "swe_bench_verified": "swe_verified",
    "workspace_bench": "workspace_bench_lite",
    "xbench": "xbench_deepsearch",
    "aime": "aime2026",
    "hmmt": "hmmt_feb2026",
    "gpqa": "gpqa_diamond",
}


def resolve_benchmark(name: str) -> tuple[str, str]:
    key = name.strip().lower().replace("-", "_")
    if "/" in key:
        key = key.split("/", 1)[1]
    key = ALIASES.get(key, key)
    if key not in BENCHMARK_REGISTRY:
        valid = ", ".join(BENCHMARK_REGISTRY)
        raise SystemExit(f"Unknown benchmark {name!r}. Supported benchmarks: {valid}")
    return key, BENCHMARK_REGISTRY[key][0]


def resolve_num_runs(raw: str | None, benchmark: str) -> int | None:
    if raw is None:
        return None
    token = raw.strip().lower()
    if token in ("auto", "default", "protocol"):
        return PROTOCOL_RUNS[benchmark]
    try:
        n = int(token)
    except ValueError as exc:
        raise SystemExit(f"--num-runs must be a positive integer or 'auto', got {raw!r}") from exc
    if n < 1:
        raise SystemExit(f"--num-runs must be >= 1, got {n}")
    return n


def extract_run_score_pct(domain: str, summary: dict[str, Any]) -> tuple[float | None, bool]:
    complete_flag = summary.get("complete")
    if complete_flag is None:
        planned = summary.get("planned_tasks")
        graded = summary.get("graded_tasks")
        complete_flag = bool(planned and graded == planned)
    complete = bool(complete_flag)

    for key in ("mean_score_pct", "accuracy_pct", "score_x100"):
        val = summary.get(key)
        if isinstance(val, (int, float)):
            return round(float(val), 4), complete
    val = summary.get("mean_score")
    if isinstance(val, (int, float)):
        fval = float(val)
        pct = fval if domain == "coding" or fval > 1.0 else fval * 100.0
        return round(pct, 4), complete
    return None, complete


def aggregate_multi_run_summaries(
    benchmark: str, domain: str, out_root: Path, num_runs: int
) -> dict[str, Any]:
    per_run: list[dict[str, Any]] = []
    scores: list[float] = []
    for idx in range(1, num_runs + 1):
        rdir = out_root / f"run_{idx}"
        sfile = rdir / "summary.json"
        if not sfile.is_file():
            per_run.append({"run": idx, "output_dir": str(rdir), "complete": False, "score_pct": None})
            continue
        sub = json.loads(sfile.read_text(encoding="utf-8"))
        score_pct, comp = extract_run_score_pct(domain, sub)
        if comp and score_pct is not None:
            scores.append(score_pct)
        per_run.append(
            {
                "run": idx,
                "output_dir": str(rdir),
                "complete": comp,
                "score_pct": score_pct,
                "planned_tasks": sub.get("planned_tasks"),
                "graded_tasks": sub.get("graded_tasks"),
            }
        )
    all_complete = len(scores) == num_runs
    mean_pct = round(sum(scores) / len(scores), 4) if scores else None
    std_pct = None
    if len(scores) > 1 and mean_pct is not None:
        var = sum((x - mean_pct) ** 2 for x in scores) / (len(scores) - 1)
        std_pct = round(math.sqrt(var), 4)
    agg = {
        "benchmark": benchmark,
        "domain": domain,
        "metric": f"avg@{num_runs} (0-100 scale)",
        "num_runs": num_runs,
        "completed_runs": len(scores),
        "complete": all_complete,
        "mean_score_pct": mean_pct if all_complete else None,
        "partial_mean_score_pct": mean_pct,
        "std_score_pct": std_pct,
        "min_score_pct": min(scores) if scores else None,
        "max_score_pct": max(scores) if scores else None,
        "runs": per_run,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f".summary.{os.getpid()}.{uuid.uuid4().hex[:8]}.json.tmp"
    tmp.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_root / "summary.json")
    return agg


def parse_run_indices(raw: str | None, num_runs: int) -> list[int]:
    """Parse `--run-indices` (e.g. `1,3` or `2-5`) within `1..num_runs`."""
    if not raw or not raw.strip():
        return list(range(1, num_runs + 1))
    selected: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError as exc:
                raise SystemExit(f"Invalid --run-indices range {tok!r}") from exc
            if lo < 1 or hi < lo or hi > num_runs:
                raise SystemExit(f"--run-indices range {tok!r} out of bounds 1..{num_runs}")
            selected.extend(range(lo, hi + 1))
        else:
            try:
                idx = int(tok)
            except ValueError as exc:
                raise SystemExit(f"Invalid --run-indices entry {tok!r}") from exc
            if idx < 1 or idx > num_runs:
                raise SystemExit(f"--run-indices {idx} out of bounds 1..{num_runs}")
            selected.append(idx)
    deduped = list(dict.fromkeys(selected))
    if not deduped:
        raise SystemExit("--run-indices resolved to an empty run list")
    return deduped


def resolve_parallel_runs(raw: str | None, count: int) -> int:
    if raw is None or not str(raw).strip():
        return 1
    tok = str(raw).strip().lower()
    if tok in ("auto", "all", "max"):
        return max(1, count)
    try:
        n = int(tok)
    except ValueError as exc:
        raise SystemExit(f"--parallel-runs must be a positive integer or 'auto', got {raw!r}") from exc
    if n < 1:
        raise SystemExit(f"--parallel-runs must be >= 1, got {n}")
    return n


def print_benchmarks() -> None:
    current_domain = None
    for bench, (domain, desc) in BENCHMARK_REGISTRY.items():
        if domain != current_domain:
            if current_domain is not None:
                print()
            print(f"[{domain}]")
            current_domain = domain
        print(f"  {bench:<22} {desc}")


def _domain_script(domain: str) -> Path:
    if domain == "general":
        return ROOT / "general" / "run_general.py"
    if domain == "deep_research":
        return ROOT / "deep_research" / "run_research.py"
    if domain == "work":
        return ROOT / "work" / "run_work.py"
    return ROOT / "coding" / "run_coding.py"


def _domain_entrypoint(domain: str):
    if domain == "general":
        from general.run_general import main as domain_main
    elif domain == "deep_research":
        from deep_research.run_research import main as domain_main
    elif domain == "work":
        from work.run_work import main as domain_main
    else:
        from coding.run_coding import main as domain_main
    return domain_main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run MiroThinker-2.0 preview evaluation with official per-benchmark presets."
    )
    ap.add_argument("-b", "--benchmark", help="Benchmark name (run with --list to see all 16 benchmarks)")
    ap.add_argument("--list", action="store_true", help="List all supported benchmarks and exit")
    ap.add_argument(
        "-d",
        "--data",
        default=None,
        help="Dataset file or directory (optional on General benchmarks, which download from Hugging Face)",
    )
    ap.add_argument("-m", "--model", default="miromind-ai/MiroThinker-2.0-preview", help="Served model ID")
    ap.add_argument(
        "--api-base",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible model endpoint URL",
    )
    ap.add_argument("-o", "--output-dir", default=None, help="Output directory (default: runs/<benchmark>)")
    ap.add_argument(
        "--raven-root",
        default=os.environ.get("RAVEN_ROOT"),
        help="Path to Raven checkout for agentic domains (or set RAVEN_ROOT)",
    )
    ap.add_argument("-c", "--concurrency", type=int, default=None, help="Concurrent evaluation workers")
    ap.add_argument(
        "-n",
        "--num-runs",
        "--runs",
        dest="num_runs",
        default=None,
        help="Number of independent runs k for avg@k (positive integer or 'auto' for protocol default)",
    )
    ap.add_argument(
        "--parallel-runs",
        default=None,
        help="Execute up to P independent run_<i> rounds concurrently via isolated worker processes ('auto' = all)",
    )
    ap.add_argument(
        "--run-indices",
        default=None,
        help="Optional subset of 1..num_runs to execute on this worker (e.g. '1,2' or '2-5' for multi-host sharding)",
    )
    ap.add_argument(
        "--task-ids",
        default=None,
        help="Optional comma-separated task IDs or @/path/to/tasks.txt (forwarded to Coding runner)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N tasks")
    ap.add_argument("--only-generate", action="store_true", help="Run generation only without grading")
    ap.add_argument("--only-grade", action="store_true", help="Grade an existing output directory")
    ap.add_argument("--regrade", action="store_true", help="Re-evaluate existing _grade.json results during grading")
    args = ap.parse_args(argv)

    if args.list:
        print_benchmarks()
        return 0
    if not args.benchmark:
        ap.error("--benchmark is required (or pass --list to view supported benchmarks)")

    benchmark, domain = resolve_benchmark(args.benchmark)
    output_dir = args.output_dir or f"runs/{benchmark}"
    num_runs = resolve_num_runs(args.num_runs, benchmark)

    if domain != "general" and not args.data:
        ap.error(f"--data is required for {benchmark} ({domain} domain)")

    def _build_forwarded(target_out: str) -> list[str]:
        fwd = [
            "--benchmark",
            benchmark,
            "--model",
            args.model,
            "--api-base",
            args.api_base,
            "--output-dir",
            target_out,
        ]
        if args.data:
            fwd += ["--data", args.data]
        if domain in ("coding", "deep_research", "work") and args.raven_root:
            fwd += ["--raven-root", args.raven_root]
        if args.concurrency is not None:
            fwd += ["--concurrency", str(args.concurrency)]
        if args.limit is not None:
            fwd += ["--limit", str(args.limit)]
        if args.task_ids and domain == "coding":
            fwd += ["--task-ids", args.task_ids]
        if domain == "general" and num_runs is not None:
            fwd += ["--samples", str(num_runs)]
        if args.only_generate:
            fwd.append("--only-generate")
        if args.only_grade:
            fwd.append("--only-grade")
        if args.regrade:
            fwd.append("--regrade")
        return fwd

    domain_main = _domain_entrypoint(domain)
    out_path = Path(output_dir)

    # Detect existing multi-run layout when --only-grade is invoked without explicit --num-runs
    if domain != "general" and num_runs is None and args.only_grade and (out_path / "run_1").is_dir():
        existing_runs = sorted(
            int(p.name.split("_", 1)[1])
            for p in out_path.glob("run_*")
            if p.is_dir() and p.name.split("_", 1)[1].isdigit()
        )
        if existing_runs:
            num_runs = max(existing_runs)

    if domain != "general" and num_runs is not None and num_runs > 1:
        indices = parse_run_indices(args.run_indices, num_runs)
        par_runs = resolve_parallel_runs(args.parallel_runs, len(indices))
        if par_runs > 1 and len(indices) > 1:
            script = _domain_script(domain)

            def _exec_run_subproc(idx: int) -> tuple[int, int]:
                rdir = out_path / f"run_{idx}"
                rdir.mkdir(parents=True, exist_ok=True)
                dlog = rdir / "driver.log"
                print(f"=== [{benchmark}] Launching parallel Run {idx}/{num_runs} -> {rdir} (log: {dlog}) ===", flush=True)
                child_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
                with dlog.open("ab") as lf:
                    proc = subprocess.run(
                        [sys.executable, str(script), *_build_forwarded(str(rdir))],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=child_env,
                    )
                print(f"=== [{benchmark}] Finished Run {idx}/{num_runs} (rc={proc.returncode}) ===", flush=True)
                return idx, proc.returncode

            rcs: dict[int, int] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=par_runs) as ex:
                futs = [ex.submit(_exec_run_subproc, idx) for idx in indices]
                for fut in concurrent.futures.as_completed(futs):
                    idx, rc = fut.result()
                    rcs[idx] = rc
            agg = aggregate_multi_run_summaries(benchmark, domain, out_path, num_runs)
            print(json.dumps(agg, ensure_ascii=False, indent=2))
            for idx in indices:
                if rcs.get(idx, 1) != 0:
                    return rcs[idx]
            return 0

        for idx in indices:
            rdir = out_path / f"run_{idx}"
            print(f"=== [{benchmark}] Run {idx}/{num_runs} -> {rdir} ===", flush=True)
            rc = domain_main(_build_forwarded(str(rdir)))
            if rc != 0:
                return rc
        agg = aggregate_multi_run_summaries(benchmark, domain, out_path, num_runs)
        print(json.dumps(agg, ensure_ascii=False, indent=2))
        return 0

    return domain_main(_build_forwarded(output_dir))


if __name__ == "__main__":
    raise SystemExit(main())
