# General Evaluation (`general/`)

Single-turn evaluations without tools or system prompts, following [OpenCompass](https://github.com/open-compass/opencompass) prompt templates and graders. Only the final answer after the thinking block is graded; responses truncated before closing thinking count as incorrect.

## Benchmarks

| `--benchmark` | Dataset | Tasks | Runs (`avg@k`) | Grader |
|:--|:--|--:|--:|:--|
| `aime2026` | [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) | 30 | 8 | `math-verify` + `\boxed{}` equivalence |
| `hmmt_feb2026` | [`MathArena/hmmt_feb_2026`](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) | 33 | 8 | `math-verify` + `\boxed{}` equivalence |
| `gpqa_diamond` | [`Idavidrein/gpqa`](https://huggingface.co/datasets/Idavidrein/gpqa) (`gpqa_diamond.csv`) | 198 | 4 | Exact option match (`A`–`D`) |
| `ifbench` | [`allenai/IFBench`](https://github.com/allenai/IFBench) | 294 | 4 | Official instruction checkers |
| `aa_lcr` | [`ArtificialAnalysis/AA-LCR`](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR) | 100 | 4 | Official v1.1 equality LLM judge (`gpt-5.6-luna`, `reasoning_effort=medium`, `temperature=1.0`) |
| `mmlu_pro` | [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | 12,032 | 1 | Exact option match (`A`–`J`) |

## Running

When `--data` is omitted, `run.py` automatically downloads the dataset from Hugging Face (for gated `Idavidrein/gpqa`, set `HF_TOKEN` or pass `--data /path/to/gpqa_diamond.csv`):

```bash
cd eval/mirothinker-2.0

python run.py \
  --benchmark aime2026 \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/aime2026

# AA-LCR uses the official v1.1 equality LLM judge (defaults: JUDGE_MODEL=gpt-5.6-luna,
# JUDGE_TEMPERATURE=1.0, JUDGE_REASONING_EFFORT=medium; set JUDGE_REASONING_EFFORT="" for non-reasoning judges):
export JUDGE_API_BASE=https://api.openai.com/v1
export JUDGE_API_KEY=...
python run.py \
  --benchmark aa_lcr \
  --model miromind-ai/MiroThinker-2.0-preview \
  --api-base http://localhost:8000/v1 \
  --output-dir runs/aa_lcr

# To re-grade an existing output directory after changing judge settings without re-generating:
python run.py --benchmark aa_lcr --output-dir runs/aa_lcr --only-grade --regrade
```
