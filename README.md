# LLM-as-Judge Evaluation Framework

A framework for building and measuring "LLM-as-Judge" evaluations: using a model to score AI-generated responses against a rubric, then measuring how well those automated scores agree with human-labeled "golden dataset" judgments — the same loop behind iterating on evaluation prompts until an automated metric can actually be trusted.

## What it does
- **`GoldenDataset` / `GoldenExample`** — a curated benchmark set of conversations, candidate responses, and human-assigned reference scores (1-5), loadable from JSON
- **`LLMJudge`** — constructs a judging prompt from a rubric, calls a judge model, and parses the raw response into a structured score + reasoning
- **Agreement metrics** — exact match rate, within-one accuracy, and mean absolute error between automated judge scores and human golden labels
- **`compare_rubrics`** — runs multiple candidate rubrics/prompts against the same golden dataset and reports agreement for each, making prompt iteration measurable instead of a guess

## Why I built it
"LLM-as-Judge" is a specific technique, using a model to grade another model's output, distinct from fixed-answer test scoring. I wanted to build the actual engineering surface of that pattern: reliable prompt construction, robust parsing of free-text model output into a structured score (including handling malformed responses without silently corrupting downstream metrics), and rigorous agreement measurement against ground truth.

## Honest scope note
This project uses a **mock LLM judge** (`mock_llm.py`), not a real LLM API call, since no live LLM API access is available in this environment. The mock's "judgment" is a transparent lexical-overlap heuristic, clearly disclosed as such in the code, not a claim of real judgment quality. What is genuinely tested and verified is the **framework**: prompt construction, response parsing (including error handling for malformed responses), and the agreement-metric math, which is hand-verified in the tests with manually computed expected values. Swapping the mock for a real LLM API call requires only replacing `judge_call`, the same function signature — the harness itself doesn't change.

## Tech stack
Python, pytest (20 tests, all passing, including hand-verified metric calculations)

## Project structure
```
src/
  golden_dataset.py     # GoldenExample, GoldenDataset
  mock_llm.py             # Mock judge backend (heuristic, disclosed)
  judge.py                  # Prompt construction, response parsing, LLMJudge
  agreement.py                # Agreement metrics, rubric comparison
tests/
  test_golden_dataset.py        # 5 tests
  test_judge.py                   # 7 tests
  test_agreement.py                 # 5 tests, hand-verified expected values
  test_end_to_end.py                  # 2 end-to-end pipeline tests
sample_golden_dataset.json            # Example golden dataset
```

## Running it
```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Example usage
```python
from src.golden_dataset import GoldenDataset
from src.judge import LLMJudge
from src.agreement import compute_agreement
from src.mock_llm import mock_llm_judge_call

with open("sample_golden_dataset.json") as f:
    dataset = GoldenDataset.from_json(f.read())

judge = LLMJudge(judge_call=mock_llm_judge_call)
results = judge.evaluate_dataset(dataset)
report = compute_agreement(list(dataset), results)

print(f"Exact match rate: {report.exact_match_rate:.2%}")
print(f"Mean absolute error: {report.mean_absolute_error:.2f}")
```
