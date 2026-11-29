# Coding Evaluation (`coding/`)

Containerized evaluation runner, anti-leakage egress proxy, and graders for the three Coding benchmarks:

- **Terminal-Bench 2.1** (`terminal_bench_2_1`, 89 tasks, `avg@5`)
- **SWE-bench Pro v2.0.0** (`swe_pro_v2`, 642 tasks, `avg@3`)
- **SWE-bench Verified** (`swe_verified`, 500 tasks, `avg@3`)

## Directory Layout

- `run_coding.py` — Per-task Docker runner mounting Raven-Code (`harnesses/mirothinker2/raven-code/`).
- `egress_proxy/` — Outbound network proxy for Terminal-Bench 2.1 blocking benchmark hosts, mirrors, and canary leaks while keeping package registries accessible.
- `graders/` — Task verifiers for Terminal-Bench (`terminal_bench.py`), SWE-bench Pro fresh-container patch replay (`swe_pro_v2.py`), and SWE-bench Verified (`swe_verified_grade.py`).

## Running

Prerequisites: Docker and a local checkout of [Raven](https://github.com/EverMind-AI/Raven/tree/feat/mirothinker2_harness) (`RAVEN_ROOT`). For SWE-bench Verified grading, ensure `swebench` is installed (`uv pip install -e ".[coding]"`).

```bash
export RAVEN_ROOT=/path/to/Raven
cd eval/mirothinker-2.0

# Terminal-Bench 2.1 (pass --num-runs auto --parallel-runs auto to run and aggregate all 5 runs in parallel)
python run.py \
  --benchmark terminal_bench_2_1 \
  --data /path/to/terminal-bench-2.1 \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --num-runs auto \
  --output-dir runs/terminal_bench_2_1

# SWE-bench Pro v2.0.0
python run.py \
  --benchmark swe_pro_v2 \
  --data /path/to/SWE-bench_Pro-os/v2 \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/swe_pro_v2

# SWE-bench Verified
python run.py \
  --benchmark swe_verified \
  --data /path/to/swe_bench_verified.parquet \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/swe_verified
```

## Terminal-Bench 2.1 Egress Policy & TLS Inspection

By default (`TB21_EGRESS_MODE=enforce`), Terminal-Bench 2.1 runs each task on an isolated internal Docker subnet routed through `egress_proxy/proxy.py` (`policy.json`) to block benchmark sites and archives while allowing package installs.

To additionally enable Layer-2/3 HTTPS path, canary, and task-fingerprint inspection via `mitmdump` (`TB21_EGRESS_TLS=1`):

```bash
# 1. Build a python:3.12-slim compatible mitmproxy venv once on the host
docker run --rm -v /var/tmp/mt2-mitm-venv:/venv python:3.12-slim \
  sh -c 'python3 -m venv /venv && /venv/bin/pip install "mitmproxy>=11.0.0"'

# 2. Run with TLS inspection (task identity JSON is auto-built from --data if TB21_IDENTITY_JSON is unset)
export HTTPS_PROXY=http://your-outbound-proxy:port
export CODE_EGRESS_MITM_VENV=/var/tmp/mt2-mitm-venv
export TB21_EGRESS_TLS=1
```

You can also pre-build or inspect a benchmark identity file directly:

```bash
python -m coding.egress_proxy.leakrules build-identity /path/to/terminal-bench-2.1 tb21_identity.json
```

## Offline Image Archives & Disk Lifecycle

Full Coding benchmarks span hundreds of gigabytes of task images (89 in Terminal-Bench 2.1, 500 in SWE-bench Verified, 642 in SWE-bench Pro). Set `IMAGE_ARCHIVES=/path/to/tars` (colon-separated directories) to load pre-saved `.tar` / `.tar.gz` task images offline across any of the three Coding benchmarks before falling back to `docker pull`, or set `OCI_IMAGE_PINS=/path/to/pins.json` together with `OCI_BLOB_DIRS=/path/to/registry/v2:/path/to/blobs` to stream digest-verified images directly from an OCI / Docker Registry v2 blob store. When pulling from remote registries (Docker Hub or `ghcr.io`), you can optionally configure `DOCKER_REGISTRY_MIRROR` (either a universal prefix mirror such as `m.daocloud.io`, a registry subdomain mirror such as `ghcr.m.daocloud.io`, or per-registry mappings such as `ghcr.io=ghcr.m.daocloud.io,docker.io=docker.m.daocloud.io`) and `MT2_IMAGE_PULL_CONCURRENCY` (default `2`). Tasks are dispatched Longest-Processing-Time-First (`MT2_TASK_ORDER=lpt`, or pass `--task-ids @tasks.txt` to enforce an explicit order), and multi-run evaluations support `--parallel-runs <P|auto>` as well as multi-host sharding via `--run-indices <1..k>` on a shared `--output-dir`. `run_coding.py` pipelines per-task generation and grading and automatically removes each task image once no unfinished task or container references it, bounding local Docker disk usage to `O(concurrency)` (set `MT2_CLEANUP_TASK_IMAGES=0` to retain images across runs).
