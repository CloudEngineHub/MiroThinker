# Knowledge-Work Evaluation (`work/`)

Containerized office runner, pairwise Elo fitter, and rubric graders for the three Knowledge-Work benchmarks:

- **GDPval** (`gdpval`, 220 gold tasks, `avg@1`) — Pairwise deliverable comparisons fitted to Artificial Analysis GDPval-AA v2.1 Elo anchors.
- **JobBench** (`jobbench`, 65 main-split tasks, `avg@1`) — Block-strict weighted rubric scored with the official JobBench judge script.
- **Workspace-Bench Lite** (`workspace_bench_lite`, 100 tasks, `avg@1`) — Offline rubric pass rate (note: the main-table report score used Workspace-Bench's official Claude Code runner; this runner provides the offline Raven-Work profile).

## Directory Layout

- `Dockerfile.raven-work` — Isolated Linux office image (LibreOffice, Pandoc, Poppler, FFmpeg, CJK fonts, Python document/spreadsheet/PDF packages, and Raven-Work).
- `run_work.py` / `container_entry.py` — Host dispatcher and in-container task runner.
- `gdpval_elo/` — Pairwise judge helper (`pairwise.py`) and Bradley–Terry anchor calibration (`fit.py`).
- `graders/` — Rubric graders for JobBench, Workspace-Bench Lite, and single-model GDPval checks.

## Running

Build the office image once, then run through `run.py`:

```bash
cd eval/mirothinker-2.0
docker build -f work/Dockerfile.raven-work -t mirothinker2-raven-work:latest .

# GDPval (set SERPER_API_KEY and JINA_API_KEY for web search and fetch)
export SERPER_API_KEY=... JINA_API_KEY=...
python run.py \
  --benchmark gdpval \
  --data /path/to/gdpval \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/gdpval

# JobBench (automatically runs job-bench-eval/eval/judge.py when JUDGE_API_KEY / OPENROUTER_API_KEY is set;
# optionally set JOBBENCH_JUDGE_SCRIPT, JOBBENCH_JUDGE_PYTHON, or JOBBENCH_JUDGE_IMAGE)
export SERPER_API_KEY=... JINA_API_KEY=... JUDGE_API_KEY=...
python run.py \
  --benchmark jobbench \
  --data /path/to/job-bench-eval \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/jobbench

# Workspace-Bench Lite (point --data at task_lite_clean_en and WORKSPACE_BENCH_WORKSPACES at extracted *_raw dirs)
export WORKSPACE_BENCH_WORKSPACES=/path/to/workspaces-en
python run.py \
  --benchmark workspace_bench_lite \
  --data /path/to/task_lite_clean_en \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/workspace_bench_lite
```

To fit GDPval Elo ratings from a JSONL file of pairwise judge verdicts (default anchors: `qwen3.6-35b-a3b` and `qwen3.8-27b-medium`, customizable via `--pool`):

```bash
python work/gdpval_elo/pairwise.py fit \
  --verdicts /path/to/pairwise_verdicts.jsonl \
  --out runs/gdpval/elo_summary.json
```
